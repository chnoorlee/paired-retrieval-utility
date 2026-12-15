"""Sensitivity of fixed half-quota contrasts to masked AI reference judgments."""

import csv
import json
from caps import DATA, order, read_cells


def bounds(a, b):
    if any(k not in {"?", "0", "1"} for k in (a, b)):
        raise ValueError("Unknown assessment")
    return (int(a), int(a)) if a == b and a != "?" else (0, 1)


def analyze():
    with (DATA / "assessments.csv").open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    ratings = {(r["dataset"], r["model"], r["id"]): r for r in rows}
    if len(ratings) != 480 or len(rows) != 480:
        raise ValueError("Incomplete or repeated judgments")
    output = {}
    for name in ("popqa", "replication", "adaptive"):
        metric = "em" if name == "adaptive" else "token"
        pairs = shared = same = unknown = revised = changed = total = delta = low = (
            high
        ) = 0
        identical = constrained_low = constrained_high = 0
        for (ds, model), cell in read_cells(name).items():
            masks = [
                set(order(cell, k)[1][: len(cell) // 2]) for k in ("four", "three")
            ]
            for i in masks[0] ^ masks[1]:
                pairs += 1
                row = cell[i]
                labels = ratings.pop((ds, model, row["id"]))
                sign = 1 if i in masks[0] else -1
                scored = []
                for path, prefix in (("direct", "base"), ("retrieved", "rag")):
                    a, b = labels[path + "1"], labels[path + "2"]
                    same += int(a == b)
                    unknown += int("?" in (a, b))
                    lo, hi = bounds(a, b)
                    shared += int(lo == hi)
                    old = int(row[prefix + "_" + metric])
                    revised += int(lo == hi and lo != old)
                    scored.append((lo, hi, old))
                d, r = scored if sign > 0 else scored[::-1]
                low += r[0] - d[1]
                high += r[1] - d[0]
                if labels["same_text"] == "1":
                    if max(r[0], d[0]) > min(r[1], d[1]) or r[2] != d[2]:
                        raise ValueError("Conflicting scores on identical texts")
                    identical += 1
                elif labels["same_text"] == "0":
                    constrained_low += r[0] - d[1]
                    constrained_high += r[1] - d[0]
                else:
                    raise ValueError("Invalid equality flag")
                delta += r[2] - d[2]
                if r[0] == r[1] and d[0] == d[1]:
                    total += 1
                    changed += r[0] - d[0]
        output[name] = dict(
            pairs=pairs,
            original_delta=delta,
            identical_categories=same,
            any_unknown=unknown,
            agreed_binary=shared,
            changed_binary=revised,
            complete_pairs=total,
            complete_pairs_delta=changed,
            all_pairs_bounds=[low, high],
            identical_text_pairs=identical,
            equal_text_bounds=[constrained_low, constrained_high],
        )
    if ratings:
        raise ValueError("Unmatched judgments")
    return output


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
