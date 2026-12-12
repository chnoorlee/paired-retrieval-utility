"""Replay ranked retrieval from paired binary outcomes and policy scores.

Run `python replay.py --study adaptive --output results.json` (Python 3.10+, NumPy 1.22+).
The CSV row order defines the mapping from bootstrap draws to question IDs.
A larger score gets priority, with increasing tie digest as the second key.
All *_pct and *_pp fields use a 0--100 scale. In summaries, counts are
totals and rates are unweighted cell means. The paired comparison always
subtracts the comparator's result from the four-class result.
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ADAPTIVE = ("nq", "squad", "trivia", "2wikimultihopqa", "hotpotqa", "musique")
SIZES = {
    "development": {"truthfulqa": 100, "halueval": 400},
    "popqa": {"popqa": 3200},
    "adaptive": dict.fromkeys(ADAPTIVE, 500),
    "replication": {"popqa": 3200},
}
METRICS = {
    "development": ("proxy",),
    "popqa": ("token", "verbatim", "exact"),
    "adaptive": ("em", "token"),
    "replication": ("token", "verbatim", "exact"),
}
SEEDS = {"popqa": 20261212, "adaptive": 20261213, "replication": 20261212}
BUDGETS = (25, 50, 75)
DIGEST = re.compile(r"[0-9a-f]{64}")
SHARED = {"four", "three", "tangent", "marginals", "ridge", "error", "benefit",
          "avoid_harm", "uncalibrated_four", "uncalibrated_three"}
POLICIES = {"development": SHARED,
            "popqa": SHARED | {"low_popularity", "surprisal"},
            "adaptive": SHARED | {"length", "question_only"},
            "replication": {"four", "three"}}


@dataclass
class Cell:
    """Arrays for one dataset and generator, with aligned rows across metrics."""

    orders: dict[str, np.ndarray]
    base: np.ndarray  # questions by metrics
    rag: np.ndarray
    transport: np.ndarray | None = None

    @property
    def n(self):
        return len(self.base)

    def masks(self):
        masks = {"direct": np.zeros(self.n, bool), "always": np.ones(self.n, bool)}
        if self.transport is not None:
            masks["transport"] = self.transport
        for policy, order in self.orders.items():
            for pct in BUDGETS:
                mask = np.zeros(self.n, bool)
                mask[order[: self.n * pct // 100]] = True
                masks[f"{policy}_{pct}"] = mask
        return masks


def parse_cell(rows, policies, metrics):
    def binary(name):
        values = [row[name] for row in rows]
        if any(v not in ("0", "1") for v in values):
            raise ValueError(f"Expected binary values in {name}")
        return np.asarray(values, dtype=np.int64)

    def outcomes(branch):
        return np.column_stack([binary(f"{branch}_{metric}") for metric in metrics])

    ties = [r["tie"] for r in rows]
    orders = {}
    for policy in policies:
        values = np.asarray([r["score_" + policy] for r in rows], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite score for {policy}")
        orders[policy] = np.lexsort((ties, -values))
    transport = binary("transport").astype(bool) if "transport" in rows[0] else None
    return Cell(orders, outcomes("base"), outcomes("rag"), transport)


def read_study(path, study):
    """Fail on incomplete cohorts or misaligned bootstrap units."""
    groups = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        required = {"dataset", "model", "id", "tie"}
        required.update("score_" + key for key in POLICIES[study])
        if study in {"development", "popqa"}:
            required.add("transport")
        for metric in METRICS[study]:
            required.update((f"base_{metric}", f"rag_{metric}"))
        if len(fields) != len(set(fields)) or required != set(fields):
            raise ValueError(f"{path.name} has duplicate, unexpected or missing columns")
        policies = [k[6:] for k in fields if k.startswith("score_")]
        for row in reader:
            if None in row or None in row.values() or not row["model"].strip():
                raise ValueError(f"Malformed row at line {reader.line_num}")
            if not all(DIGEST.fullmatch(row[k]) for k in ("id", "tie")):
                raise ValueError(f"Invalid digest at line {reader.line_num}")
            groups[row["dataset"], row["model"]].append(row)

    models = sorted({m for _, m in groups})
    sizes = SIZES[study]
    if study == "adaptive":
        if models != ["flan_t5_xl", "flan_t5_xxl", "gpt"]:
            raise ValueError("Expected the three archive generators")
    elif study == "replication":
        if models != ["smollm2-1.7b"]:
            raise ValueError("Expected the SmolLM2 generator")
    elif models != ["qwen2.5-3b"]:
        raise ValueError("Expected the Qwen generator")
    if set(groups) != {(ds, model) for ds in sizes for model in models}:
        raise ValueError(f"Unexpected or missing dataset and model combination in {path.name}")

    cells = {}
    for ds, n in sizes.items():
        reference = None
        for model in models:
            rows = groups[ds, model]
            pairs = [(r["id"], r["tie"]) for r in rows]
            if len(rows) != n or any(len({r[k] for r in rows}) != n for k in ("id", "tie")):
                raise ValueError(f"Wrong row count or duplicate digest for {ds}, {model}")
            if reference is not None and pairs != reference:
                raise ValueError(f"Question IDs or ties out of alignment for {ds}, {model}")
            reference = pairs
            cells[ds, model] = parse_cell(rows, policies, METRICS[study])
    return cells


def summarize(base, rag, masks):
    """Report observed decisions and analytic uniform and oracle benchmarks."""
    n = len(base)
    u = rag - base
    b, h = int((u == 1).sum()), int((u == -1).sum())
    start = int(base.sum())
    policies = {}
    for name, selected in masks.items():
        k = int(selected.sum())
        q = k / n
        up, down = int((u[selected] == 1).sum()), int((u[selected] == -1).sum())
        hits = start + up - down
        random = start + q * (b - h)
        oracle = start + min(b, k) - max(0, k - (n - h))
        policies[name] = dict(
            k=k,
            hits=hits,
            up=up,
            down=down,
            hit_pct=100 * hits / n,
            net_pp=100 * (up - down) / n,
            random_pct=100 * random / n,
            oracle_pct=100 * oracle / n,
            extra_benefits_pp=100 * (up - q * b) / n,
            avoided_harms_pp=100 * (q * h - down) / n,
            versus_random_pp=100 * (hits - random) / n,
        )

    def paired(other):
        result = {}
        for pct in BUDGETS:
            x, y = masks[f"four_{pct}"], masks[f"{other}_{pct}"]
            diff = (x.astype(int) - y.astype(int)) * u
            result[str(pct)] = {
                "joint": int((x & y).sum()),
                "disagree": int((x != y).sum()),
                "four_wins": int((diff > 0).sum()),
                f"{other}_wins": int((diff < 0).sum()),
                "delta_pp": 100 * int(diff.sum()) / n,
            }
        return result

    report = dict(
        n=n,
        base_hits=start,
        possible_up=b,
        possible_down=h,
        policies=policies,
        comparison=paired("three"),
    )
    if "tangent_50" in masks:
        report["tangent"] = paired("tangent")
    return report


def aggregate(reports):
    """Aggregate point estimates before adding any bootstrap intervals."""
    result = {}
    for key, value in reports[0].items():
        values = [report[key] for report in reports]
        if isinstance(value, dict):
            result[key] = aggregate(values)
        elif key.endswith(("_pct", "_pp")):
            result[key] = float(np.mean(values))
        else:
            result[key] = sum(values)
    return result


def resampled_counts(cell, weights):
    """Paired differences in hit counts for reranked and fixed decisions.

    weights[r, i] counts copies of question i in sample r. For each ranking,
    the first k copies across questions take the retrieval path. Capping
    cumulative counts at k and differencing gives selected multiplicities,
    including the case of a repeated question astride the cutoff.
    """
    k = cell.n // 2
    selected = np.zeros_like(weights)
    fixed = np.zeros(cell.n, dtype=np.int64)
    for policy, sign in (("four", 1), ("three", -1)):
        order = cell.orders[policy]
        cumulative = weights[:, order].cumsum(axis=1)
        np.minimum(cumulative, k, out=cumulative)
        selected[:, order] += sign * np.diff(cumulative, axis=1, prepend=0)
        fixed[order[:k]] += sign
    utility = cell.rag - cell.base
    return np.stack((selected @ utility, weights @ (fixed[:, None] * utility)), axis=2)


def bootstrap(cells, seed, iterations=10_000):
    """Share each dataset's draws across all generators, policies and metrics."""
    rng = np.random.Generator(np.random.PCG64(seed))
    samples = {}
    # Cells follow the dataset order in SIZES. Each draw is an int64 index.
    for ds in dict.fromkeys(d for d, _ in cells):
        group = {key: c for key, c in cells.items() if key[0] == ds}
        n = next(iter(group.values())).n
        for key, cell in group.items():
            samples[key] = np.empty((iterations, cell.base.shape[1], 2), dtype=np.int64)
        # At archive size this is one call per dataset. Batch PopQA draws
        # to avoid a full 10,000 by 3,200 allocation.
        batch = iterations if n == 500 else 64
        for first in range(0, iterations, batch):
            draws = rng.integers(n, size=(min(batch, iterations - first), n), dtype=np.int64)
            for offset in range(0, len(draws), 64):
                part = draws[offset : offset + 64]
                indices = part + np.arange(len(part))[:, None] * n
                weights = np.bincount(indices.ravel(), minlength=part.size).reshape(part.shape)
                i = first + offset
                for key, cell in group.items():
                    samples[key][i : i + len(part)] = resampled_counts(cell, weights)
    return samples


def intervals(counts, n, seed, delta):
    result = dict(iterations=len(counts), seed=seed, delta_pp=delta)
    for name, values in zip(("rerank", "fixed"), counts.T, strict=True):
        pp = 100.0 * values / n
        result[name] = dict(
            interval=np.quantile(pp, [0.025, 0.975], method="linear").tolist(),
            mean=float(pp.mean()),
            nonzero=int(np.count_nonzero(pp)),
        )
    return result


def analyze(cells, study, iterations=10_000):
    masks = {key: cell.masks() for key, cell in cells.items()}
    samples = bootstrap(cells, SEEDS[study], iterations) if study in SEEDS else None
    measures = {}
    for i, metric in enumerate(METRICS[study]):
        points = {
            key: summarize(cell.base[:, i], cell.rag[:, i], masks[key])
            for key, cell in cells.items()
        }

        def report(keys):
            result = aggregate([points[key] for key in keys])
            if samples is not None:
                # All cells within each bootstrap study have the same size.
                counts = sum(samples[key][:, i, :] for key in keys)
                delta = result["comparison"]["50"]["delta_pp"]
                result["paired"] = intervals(counts, result["n"], SEEDS[study], delta)
            return result

        models = sorted({m for _, m in cells})
        measures[metric] = dict(
            cells={ds: {m: report([(ds, m)]) for m in models} for ds in SIZES[study]},
            models={m: report([k for k in cells if k[1] == m]) for m in models},
            macro=report(list(cells)),
        )
    return {"measures": measures}


def check_shared_order(directory):
    def keys(study):
        with (directory / f"{study}.csv").open(encoding="utf-8-sig", newline="") as stream:
            return [(row["id"], row["tie"]) for row in csv.DictReader(stream)]

    if keys("popqa") != keys("replication"):
        raise ValueError("PopQA files must use identical question and tie order")


def main():
    parser = argparse.ArgumentParser(description="Replay paired retrieval decisions and intervals.")
    parser.add_argument("--study", choices=tuple(SIZES),
                        help="Default is all recognized study CSVs present in the data directory.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path.")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json":
        parser.error("--output must be a .json file")
    if args.output.exists():
        raise FileExistsError(args.output)
    studies = [args.study] if args.study else [
        name for name in SIZES if (args.data_dir / f"{name}.csv").is_file()
    ]
    if not studies:
        parser.error("No recognized study CSVs in the data directory")
    if {"popqa", "replication"}.issubset(studies):
        check_shared_order(args.data_dir)
    results = {}
    for study in studies:
        cells = read_study(args.data_dir / f"{study}.csv", study)
        results[study] = analyze(cells, study)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(results, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
