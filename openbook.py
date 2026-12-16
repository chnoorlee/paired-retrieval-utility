"""Replay the fixed-score OpenBookQA contrasts in plans/openbook.md."""

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np


DATA = Path(__file__).resolve().parent / "data" / "openbook.csv"
N, QUOTA, FACTS = 500, 250, 417
SEED, DRAWS = 20261216, 10_000
RETRIEVERS = ("bm25", "dense", "hybrid")
OUTCOMES = ("direct", "random", *RETRIEVERS)
FITS = tuple(f"{rule}_{r}" for rule in ("stem", "disjoint") for r in RETRIEVERS)
COLUMNS = ("tie", "group", *OUTCOMES, "uncertainty",
           *(f"{fit}_{head}" for fit in FITS for head in (4, 3)))


def read_scores(stream):
    """Read numerical test rows in their original order, without sorting by outcome."""
    reader = csv.reader(stream, strict=True)
    if tuple(next(reader, ())) != COLUMNS:
        raise ValueError("Unexpected OpenBookQA header")
    rows = list(reader)
    if len(rows) != N or any(len(row) != len(COLUMNS) for row in rows):
        raise ValueError("Unexpected OpenBookQA dimensions")
    columns = dict(zip(COLUMNS, zip(*rows)))
    for key, count in (("tie", N), ("group", FACTS)):
        values = columns[key]
        if len(set(values)) != count or any(not re.fullmatch("[0-9a-f]{64}", v) for v in values):
            raise ValueError(f"Invalid {key} hashes or count")
        columns[key] = np.unique(values, return_inverse=True)[1]
    for key in COLUMNS[2:]:
        x = np.asarray(columns[key], dtype=np.float64)
        if key in OUTCOMES:
            if not np.isin(x, (0, 1)).all():
                raise ValueError(f"Expected binary correctness for {key}")
            x = x.astype(np.int8)
        else:
            lower, upper = (0, .75) if key == "uncertainty" else (-1, 1)
            if not np.all((lower <= x) & (x <= upper)):
                raise ValueError(f"Invalid scores for {key}")
        columns[key] = x
    return columns


def ranks(score, tie):
    """Zero is best. The original SHA256 order resolves equal scores."""
    order = np.lexsort((tie, -score))
    return np.argsort(order)


def rerank(pair, indices, quota):
    """Apply a common draw to both rankings. Exact copies keep their draw order."""
    sampled = pair[:, indices]
    chosen = np.argsort(sampled, kind="stable", axis=-1)[..., :quota]
    masks = np.zeros(sampled.shape, dtype=np.int8)
    np.put_along_axis(masks, chosen, 1, axis=-1)
    return masks


def contrasts():
    for fit in FITS:
        source = fit.split("_")[1]
        yield fit, fit, source
        if source == "bm25":
            for target in ("dense", "hybrid"):
                yield f"{fit}_to_{target}", fit, target


def describe(pair, direct, retrieved):
    selected = pair < QUOTA
    four, three = np.where(selected, retrieved, direct)
    effect = four - three
    result = dict(four=int(four.sum()), three=int(three.sum()), net=int(effect.sum()),
                  delta_pp=100 * int(effect.sum()) / N,
                  disagree=int(np.count_nonzero(selected[0] != selected[1])),
                  four_only=int(np.count_nonzero(selected[0] & ~selected[1])),
                  three_only=int(np.count_nonzero(selected[1] & ~selected[0])),
                  wins=int(np.count_nonzero(effect > 0)), losses=int(np.count_nonzero(effect < 0)))
    return result, effect


def intervals(pairs, gains, effects, group, draws, chunk):
    """Share each paired draw across all matched and transferred comparisons."""
    question_rng = np.random.default_rng([SEED, 0])
    fact_rng = np.random.default_rng([SEED, 1])
    sizes = np.bincount(group)
    # The group bootstrap retains original decisions. Each group contributes
    # its full signed count and its full size, including on repeated draws.
    totals = {k: np.bincount(group, weights=v) for k, v in effects.items()}
    counts = {k: np.empty(draws, dtype=np.int64) for k in effects}
    rates = {k: np.empty(draws) for k in effects}
    for start in range(0, draws, chunk):
        length = min(chunk, draws - start)
        block = slice(start, start + length)
        ix = question_rng.integers(N, size=(length, N))
        sampled = fact_rng.integers(len(sizes), size=(length, len(sizes)))
        denominator = sizes[sampled].sum(axis=1)
        for fit, pair in pairs.items():
            four, three = rerank(pair, ix, QUOTA)
            difference = four - three
            for name, source, target in contrasts():
                if source == fit:
                    counts[name][block] = (difference * gains[target][ix]).sum(axis=1)
                    rates[name][block] = totals[name][sampled].sum(axis=1) / denominator
    return {key: dict(question_count_95=np.percentile(counts[key], [2.5, 97.5]).tolist(),
                      fact_per_question_95=np.percentile(rates[key], [2.5, 97.5]).tolist())
            for key in effects}


def analyze(data, draws=DRAWS, chunk=128):
    if draws < 1 or chunk < 1:
        raise ValueError("Expected positive draw count and chunk size")
    direct = data["direct"]
    low = ranks(data["uncertainty"], data["tie"]) < QUOTA
    gains = {r: data[r] - direct for r in OUTCOMES[1:]}
    baselines = {}
    for r, gain in gains.items():
        baselines[r] = dict(always=int(data[r].sum()),
                            uniform_expected=int(direct.sum()) + QUOTA / N * int(gain.sum()),
                            low_confidence=int(np.where(low, data[r], direct).sum()),
                            helps=int(np.count_nonzero(gain > 0)),
                            harms=int(np.count_nonzero(gain < 0)))
    pairs = {fit: np.stack([ranks(data[f"{fit}_{h}"], data["tie"]) for h in (4, 3)])
             for fit in FITS}
    results, effects = {}, {}
    for name, fit, target in contrasts():
        results[name], effects[name] = describe(pairs[fit], direct, data[target])
    limits = intervals(pairs, gains, effects, data["group"], draws, chunk)
    for key in results:
        results[key].update(limits[key])
    return dict(n=N, quota=QUOTA, supporting_facts=FACTS, seed=SEED, draws=draws,
                primary="stem_bm25", direct=int(direct.sum()), baselines=baselines,
                contrasts=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        data = read_scores(stream)
    print(json.dumps(analyze(data), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
