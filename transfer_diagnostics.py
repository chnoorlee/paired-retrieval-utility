"""Exploratory paired contrasts for PopQA token hits at half retrieval."""

import argparse
import json
from pathlib import Path

import numpy as np

import replay


def contrasts(cell, token, weights):
    """Return hit-count contrasts, one value per resampled question multiset."""
    n = cell.n
    if (n % 2 or weights.ndim != 2 or weights.shape[1] != n
            or not np.issubdtype(weights.dtype, np.integer)
            or np.any(weights < 0) or np.any(weights > n) or np.any(weights.sum(axis=1) != n)):
        raise ValueError("Expected even-sized cells and complete question counts")
    weights = weights.astype(np.int64, copy=False)
    utility = cell.rag[:, token] - cell.base[:, token]
    benefits, harms = utility == 1, utility == -1
    expected_up = (weights @ benefits) / 2
    expected_down = (weights @ harms) / 2
    always = weights @ utility
    net = {}
    result = {}
    for name, order in cell.orders.items():
        copies = weights[:, order]
        remaining = n // 2 - copies.cumsum(axis=1) + copies
        take = np.clip(remaining, 0, copies)
        if np.any(take.sum(axis=1) != n // 2):
            raise ValueError("Reranked quota mismatch")
        net[name] = take @ utility[order]
        if name in ("four", "three"):
            extra = take @ benefits[order] - expected_up
            avoided = expected_down - take @ harms[order]
            gain = net[name] - always / 2
            if not np.array_equal(extra + avoided, gain):
                raise ValueError("Uniform decomposition failed")
            result[f"{name}_versus_uniform"] = gain
            result[f"{name}_extra_benefits"] = extra
            result[f"{name}_avoided_harms"] = avoided
    result["four_versus_direct"] = net["four"]
    result["four_versus_always"] = net["four"] - always
    for name in sorted(set(net) - {"four"}):
        result[f"four_versus_{name}"] = net["four"] - net[name]
    return result


def analyze(cells, study, iterations=10_000):
    (key, cell), = cells.items()
    seed = replay.SEEDS[study]
    token = replay.METRICS[study].index("token")
    n = cell.n
    point = contrasts(cell, token, np.ones((1, n), dtype=np.int64))
    samples = {name: np.empty(iterations) for name in point}
    rng = np.random.Generator(np.random.PCG64(seed))
    for start in range(0, iterations, 64):
        size = min(64, iterations - start)
        draws = rng.integers(n, size=(size, n), dtype=np.int64)
        indices = draws + np.arange(size)[:, None] * n
        weights = np.bincount(indices.ravel(), minlength=indices.size).reshape(draws.shape)
        for name, values in contrasts(cell, token, weights).items():
            samples[name][start:start + size] = values

    reference = replay.bootstrap(cells, seed, iterations)[key][:, token, 0]
    if not np.array_equal(samples["four_versus_three"], reference):
        raise ValueError("Paired reranked draws differ from replay")
    estimates = {
        name: dict(delta_pp=float(100 * point[name][0] / n),
                   interval=np.quantile(100 * vals / n, [.025, .975], method="linear").tolist())
        for name, vals in samples.items()
    }
    return dict(model=key[1], n=n, quota_pct=50, metric="token", seed=seed,
                analysis="post hoc exploratory", reranked=True, refitted=False,
                adjusted_for_multiplicity=False, iterations=iterations,
                four_minus_three_replicates_verified=iterations, contrasts=estimates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--output", type=Path, required=True, help="A new JSON file")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json" or args.output.exists():
        parser.error("Choose a new .json output file")
    replay.check_shared_order(args.data_dir)
    results = {}
    for study in ("popqa", "replication"):
        cells = replay.read_study(args.data_dir / f"{study}.csv", study)
        results[study] = analyze(cells, study)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        print(json.dumps(results, indent=2, allow_nan=False), file=stream)


if __name__ == "__main__":
    main()
