"""Recompute the Qwen development threshold and its fixed-decision intervals."""

import argparse
import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parent / "data" / "development.csv"
SHA256_LF = "739fd840ef8943b2ba3332d66dc62a6552b7b052b3919b2295b3e17c6cfb7461"
SIZES = {"TruthfulQA": 100, "HaluEval": 400}
REPLICATES = 10_000
COMPARISONS = ("gate_minus_direct", "gate_minus_always")


@dataclass(frozen=True)
class Stratum:
    """Four-class scores and paired outcomes in original within-dataset order."""

    scores: np.ndarray
    utility: np.ndarray
    transport: np.ndarray


def read_development(path: Path) -> dict[str, Stratum]:
    """Pin both values and row order before mapping digest indices to rows."""
    content = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != SHA256_LF:
        raise ValueError("Expected the published development.csv in its original order")
    rows = list(csv.DictReader(io.StringIO(content.decode("utf-8"))))
    groups = {}
    for name, n in SIZES.items():
        subset = [row for row in rows if row["dataset"] == name.lower()]
        if len(subset) != n:
            raise ValueError(f"Expected {n} rows for {name}")
        groups[name] = Stratum(
            scores=np.array([float(r["score_four"]) for r in subset]),
            utility=np.array(
                [int(r["rag_proxy"]) - int(r["base_proxy"]) for r in subset]
            ),
            transport=np.array([int(r["transport"]) for r in subset], dtype=bool),
        )
    return groups


def select_threshold(groups: dict[str, Stratum]) -> dict:
    """Maximize equal-weight gain, then prefer fewer calls and larger thresholds."""
    scores = np.unique(np.concatenate([s.scores for s in groups.values()]))
    candidates = np.append(scores, np.nextafter(scores[-1], np.inf))
    objectives = []
    for threshold in candidates:
        count = 0
        gains = []
        for group in groups.values():
            selected = group.scores >= threshold
            count += int(selected.sum())
            gains.append(float(group.utility[selected].sum()) / len(selected))
        objectives.append((sum(gains) / len(gains), -count, float(threshold)))
    gain, neg_count, cutoff = max(objectives)
    return {
        "threshold": cutoff,
        "candidates": len(candidates),
        "maximizing_counts": sorted(-c for value, c, _ in objectives if value == gain),
        "retrieved": -neg_count,
    }


def draw_indices(name: str, n: int, replicate: int) -> np.ndarray:
    """Map each zero-based draw position to a zero-based question index."""
    prefix = f"retrieval-utility-bootstrap-v1|{name}|{replicate}|"
    return np.array(
        [
            int.from_bytes(
                hashlib.sha256(f"{prefix}{j}".encode("utf-8")).digest(), "big"
            )
            % n
            for j in range(n)
        ],
        dtype=np.int64,
    )


def summarize(points: np.ndarray, samples: np.ndarray) -> dict:
    """Return point estimates, bootstrap means and linear percentiles in points."""
    intervals = np.quantile(samples, [0.025, 0.975], axis=0, method="linear")
    means = samples.mean(axis=0)
    return {
        key: {
            "delta_pp": float(100 * points[i]),
            "bootstrap_mean_pp": float(100 * means[i]),
            "interval_pp": (100 * intervals[:, i]).tolist(),
        }
        for i, key in enumerate(COMPARISONS)
    }


def analyze(groups: dict[str, Stratum], replicates: int = REPLICATES) -> dict:
    """Check the published decisions and resample questions within each dataset."""
    selection = select_threshold(groups)
    threshold = selection["threshold"]
    points, samples, reports = [], [], {}
    for name, group in groups.items():
        fixed = group.scores >= threshold
        if not np.array_equal(fixed, group.transport):
            raise ValueError(
                f"Published transport mask disagrees with selection in {name}"
            )
        # Select both contrasts with the same sampled rows, preserving pairing.
        gate = fixed * group.utility
        differences = np.column_stack((gate, gate - group.utility))
        n = len(fixed)
        point = differences.mean(axis=0)
        draws = np.empty((replicates, len(COMPARISONS)))
        for i in range(replicates):
            draws[i] = differences[draw_indices(name, n, i)].mean(axis=0)
        points.append(point)
        samples.append(draws)
        reports[name] = {
            "n": n,
            "retrieved": int(fixed.sum()),
            **summarize(point, draws),
        }
    return {
        "selection": selection,
        "replicates": replicates,
        "fixed_decisions": True,
        "per_dataset": reports,
        "macro": summarize(np.mean(points, axis=0), np.mean(samples, axis=0)),
    }


def main() -> None:
    """Read only the published development file and optionally save a new report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="New JSON file. Defaults to stdout."
    )
    args = parser.parse_args()
    if args.output and (args.output.exists() or args.output.suffix.lower() != ".json"):
        parser.error("Choose a new .json output file")
    result = analyze(read_development(SOURCE))
    result["source_sha256_lf"] = SHA256_LF
    content = json.dumps(result, allow_nan=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content + "\n")
    else:
        print(content)


if __name__ == "__main__":
    main()
