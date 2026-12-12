"""Post hoc accounting of three binary actions on archived exact match."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

import replay

POLICIES = ("four", "tangent", "three")
EM = replay.METRICS["adaptive"].index("em")


def count(mask):
    return int(np.count_nonzero(mask))


def summarize(cell, policies=POLICIES):
    """Count agreements and each uniquely different policy within one cell."""
    if len(policies) != 3 or len(set(policies)) != 3 or "agree" in policies:
        raise ValueError("Expected three distinct policy names")
    base, rag = cell.base[:, EM], cell.rag[:, EM]
    masks = cell.masks()
    action = {p: masks[f"{p}_50"] for p in policies}
    if any(2 * count(a) != cell.n for a in action.values()):
        raise ValueError("Each policy must select half the cell")
    votes = np.sum(list(action.values()), axis=0)
    majority = votes >= 2
    unanimous = (votes == 0) | (votes == 3)
    changed = base != rag
    hits = {p: np.where(a, rag, base) for p, a in action.items()}
    categories = {"agree": dict(n=count(unanimous), nonzero=count(unanimous & changed))}
    common = np.where(majority, rag, base)
    for p, a in action.items():
        odd = a != majority
        wins = count(odd & (hits[p] > common))
        losses = count(odd & (hits[p] < common))
        if wins + losses != count(odd & changed):
            raise ValueError("Odd-policy outcomes do not match nonzero utilities")
        categories[p] = dict(n=count(odd), nonzero=wins + losses, wins=wins,
                             losses=losses, net=wins - losses)
    if (sum(row["n"] for row in categories.values()) != cell.n
            or sum(row["nonzero"] for row in categories.values()) != count(changed)):
        raise ValueError("Incomplete action partition")

    pairs = {}
    for left, right in combinations(policies, 2):
        a, b = categories[left], categories[right]
        wins = a["wins"] + b["losses"]
        losses = a["losses"] + b["wins"]
        pair = dict(disagree=a["n"] + b["n"], nonzero=a["nonzero"] + b["nonzero"],
                    wins=wins, losses=losses, net=a["net"] - b["net"])
        # Check the reconstructed counts directly from the two answer choices.
        x, y = hits[left], hits[right]
        if pair != dict(disagree=count(action[left] != action[right]), nonzero=count(x != y),
                        wins=count(x > y), losses=count(x < y), net=int(x.sum()) - int(y.sum())):
            raise ValueError("Pairwise reconstruction failed")
        pairs[f"{left}_minus_{right}"] = pair
    return dict(n=cell.n, nonzero=count(changed), categories=categories,
                hits={p: int(h.sum()) for p, h in hits.items()}, pairs=pairs)


def analyze(cells, policies=POLICIES):
    """Sum integer counts without pooling rankings across tasks or generators."""
    reports = {key: summarize(cell, policies) for key, cell in cells.items()}
    datasets = list(dict.fromkeys(ds for ds, _ in cells))
    models = sorted({m for _, m in cells})
    return dict(
        analysis="post hoc descriptive", metric="em", quota_pct=50,
        cells={ds: {m: reports[ds, m] for m in models} for ds in datasets},
        models={m: replay.aggregate([reports[ds, m] for ds in datasets]) for m in models},
        total=replay.aggregate(list(reports.values())),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSON file. Defaults to standard output.")
    args = parser.parse_args()
    path = Path(__file__).resolve().parent / "data" / "adaptive.csv"
    result = analyze(replay.read_study(path, "adaptive"))
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(content, end="")
    else:
        if args.output.suffix.lower() != ".json":
            parser.error("Choose a new .json output path")
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)


if __name__ == "__main__":
    main()
