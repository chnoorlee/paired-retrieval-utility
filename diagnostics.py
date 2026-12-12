"""Post hoc diagnostics for exact match in the archive study at 50% retrieval."""

import argparse
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")

import numpy as np

import replay

SEED = replay.SEEDS["adaptive"]
EM = replay.METRICS["adaptive"].index("em")
COMPARATORS = ("three", "error", "marginals", "question_only", "tangent")
THREE_COMPARATORS = ("question_only", "marginals")
NAMES = ("versus_random_pp", "extra_benefits_pp", "avoided_harms_pp",
         *("versus_" + name + "_pp" for name in COMPARATORS),
         *("three_versus_" + name + "_pp" for name in THREE_COMPARATORS))


def contrast_counts(cell, weights):
    """Return contrasts in hits. Each row of weights is one question multiset."""
    n = cell.n
    k, remainder = divmod(n, 2)
    if (remainder or weights.ndim != 2 or weights.shape[1] != n
            or not np.issubdtype(weights.dtype, np.integer)
            or np.any(weights < 0) or np.any(weights.sum(axis=1) != n)):
        raise ValueError("Expected even-sized cells and complete question counts")
    utility = cell.rag[:, EM] - cell.base[:, EM]
    benefits, harms = (utility == 1), (utility == -1)

    def selected(policy):
        order = cell.orders[policy]
        copies = weights[:, order]
        remaining = k - copies.cumsum(axis=1, dtype=np.int32) + copies
        take = np.clip(remaining, 0, copies)
        if np.any(take.sum(axis=1) != k):
            raise ValueError("Reranked quota mismatch")
        return take, order

    take, order = selected("four")
    up = take @ benefits[order]
    down = take @ harms[order]
    four = up - down
    extra = up - 0.5 * (weights @ benefits)
    avoided = 0.5 * (weights @ harms) - down
    random_difference = four - 0.5 * (weights @ utility)
    if not np.array_equal(extra + avoided, random_difference):
        raise ValueError("Uniform decomposition failed")
    contrasts = [random_difference, extra, avoided]
    nets = {}
    for competitor in COMPARATORS:
        take, order = selected(competitor)
        nets[competitor] = take @ utility[order]
        contrasts.append(four - nets[competitor])
    contrasts.extend(nets["three"] - nets[other] for other in THREE_COMPARATORS)
    return np.column_stack(contrasts)


def resample(cells, iterations):
    """Use one draw matrix per dataset, shared across all models and contrasts."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    samples = {}
    for ds in dict.fromkeys(d for d, _ in cells):
        group = {key: cell for key, cell in cells.items() if key[0] == ds}
        n = next(iter(group.values())).n
        draws = rng.integers(n, size=(iterations, n), dtype=np.int64)
        for key in group:
            samples[key] = np.empty((iterations, len(NAMES)))
        for start in range(0, iterations, 128):
            part = draws[start:start + 128]
            offsets = np.arange(len(part))[:, None] * n
            flat = np.bincount((part + offsets).ravel(), minlength=part.size)
            weights = flat.reshape(part.shape).astype(np.int32)
            for key, cell in group.items():
                samples[key][start:start + len(part)] = contrast_counts(cell, weights)
    return samples


def report(cells, samples, keys):
    """Add counts over equal-size cells within each replicate before dividing."""
    n = sum(cells[key].n for key in keys)
    point = sum(contrast_counts(cells[key], np.ones((1, cells[key].n), dtype=np.int32))[0]
                for key in keys)
    draws = sum(samples[key] for key in keys)
    observed = 100 * point / n
    lower, upper = np.quantile(100 * draws / n, [.025, .975], axis=0, method="linear")
    contrasts = {
        name: dict(delta_pp=float(observed[i]), interval=[float(lower[i]), float(upper[i])])
        for i, name in enumerate(NAMES)
    }

    counts = dict(benefits=0, harms=0, selected_benefits=0, selected_harms=0)
    for key in keys:
        cell = cells[key]
        utility = cell.rag[:, EM] - cell.base[:, EM]
        chosen = utility[cell.orders["four"][:cell.n // 2]]
        for name, sign in (("benefits", 1), ("harms", -1)):
            counts[name] += int(np.count_nonzero(utility == sign))
            counts["selected_" + name] += int(np.count_nonzero(chosen == sign))
    return dict(n=n, selected=n // 2, opportunities=counts, contrasts=contrasts)


def analyze(cells, iterations=10_000):
    if not cells or len({c.n for c in cells.values()}) != 1:
        raise ValueError("Expected equal-size archive cells")
    samples = resample(cells, iterations)
    # The public replay uses capped cumulative counts and differences instead
    # of the remaining-quota formula above. Compare all paired replicates.
    reference = replay.bootstrap(cells, SEED, iterations)
    col = NAMES.index("versus_three_pp")
    for key, values in samples.items():
        if not np.array_equal(values[:, col], reference[key][:, EM, 0]):
            raise ValueError("The four-minus-three draws differ from replay")
    models = sorted({m for _, m in cells})
    return dict(
        analysis="post hoc exploratory",
        metric="em",
        quota_pct=50,
        seed=SEED,
        iterations=iterations,
        reranked=True,
        adjusted_for_multiplicity=False,
        refitted=False,
        four_minus_three_cell_replicates_verified=len(cells) * iterations,
        models={m: report(cells, samples, [key for key in cells if key[1] == m]) for m in models},
        macro=report(cells, samples, list(cells)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new JSON file")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json" or args.output.exists():
        parser.error("Choose a new .json output path")
    source = Path(__file__).resolve().parent / "data" / "adaptive.csv"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    cells = replay.read_study(source, "adaptive")
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError("Source changed during loading")
    result = analyze(cells)
    result["source_sha256"] = digest
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    print(content, end="")


if __name__ == "__main__":
    main()
