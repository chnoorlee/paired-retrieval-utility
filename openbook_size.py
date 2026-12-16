"""Matched-size sensitivity check. See plans/size.md and OPENBOOK.md."""
import argparse
import json
from pathlib import Path

import numpy as np

import openbook as ob
import openbook_prepare as prep
from refit_stability import check, fit, select


MASKS = ob.DATA.with_name("openbook_size.npz")
FREEZE = ob.DATA.parents[1] / "plans" / "openbook_freeze.json"
REPS = 400
SIZES = (3350, 358)


def draw(train, cal, rep):
    rng = np.random.default_rng([ob.SEED, 2, rep])
    return tuple(np.sort(rng.choice(pool, n, replace=False))
                 for pool, n in zip((train, cal), SIZES))


def read_data():
    with ob.DATA.open(encoding="utf8", newline="") as stream:
        return ob.read_scores(stream)


def generate(folder, target):
    prep.verify_lock(folder, FREEZE)
    _, rows, keys, groups = prep.read(folder, "fit")
    (_, train, cal), (_, tr2, ca2) = prep.splits(rows, groups)
    check((len(train), len(cal)) == (4912, 499), "source sizes")
    check((len(tr2), len(ca2)) == SIZES and len(keys) == prep.TEST, "target sizes")
    x = np.load(folder / "direct.npy", allow_pickle=False).astype(np.float64)
    with np.load(folder / "pred.npz", allow_pickle=False) as predictions:
        direct = predictions["direct"][:prep.TEST] == keys
        labels = [np.column_stack((direct, predictions[r][:prep.TEST] == keys)).astype(int)
                  for r in ob.RETRIEVERS]
    ties = [prep.sha("tie|" + row[0]) for row in rows[prep.TEST:]]
    tie = np.unique(ties, return_inverse=True)[1]
    check(len(set(ties)) == ob.N, "tie order")
    decisions = np.empty((REPS, len(labels), 2, ob.N), dtype=bool)
    for rep in range(REPS):
        tr, ca = draw(train, cal, rep)
        for j, y in enumerate(labels):
            scores, _ = fit(x, y, tr, ca)
            decisions[rep, j] = select(scores, tie, ob.N)
        if (rep + 1) % 50 == 0:
            print("Completed", rep + 1, flush=True)
    with target.open("xb") as stream:
        np.savez_compressed(stream, mask=decisions, tie=tie,
                            retrievers=ob.RETRIEVERS, heads=[4, 3])


def summarize(x, reference):
    return dict(mean=float(x.mean()), central=np.percentile(x, [2.5, 97.5]).tolist(),
                fact_filtered=int(reference), at_or_below=int(np.sum(x <= reference)))


def replay(path):
    data = read_data()
    with np.load(path, allow_pickle=False) as file:
        mask = file["mask"]
        check(np.array_equal(file["tie"], data["tie"]), "row alignment")
        check(np.array_equal(file["retrievers"], ob.RETRIEVERS), "retriever order")
        check(np.array_equal(file["heads"], [4, 3]), "scheme order")
    check(mask.shape == (REPS, len(ob.RETRIEVERS), 2, ob.N) and mask.dtype == bool,
          "mask format")
    check(np.all(mask.sum(-1) == ob.QUOTA), "quota")
    out = {}
    for j, r in enumerate(ob.RETRIEVERS):
        f, t = np.where(mask[:, j], data[r], data["direct"]).sum(-1).T
        fixed = np.stack([ob.ranks(data[f"disjoint_{r}_{h}"], data["tie"]) for h in (4, 3)])
        result, _ = ob.describe(fixed, data["direct"], data[r])
        out[r] = dict(four=summarize(f, result["four"]), three=summarize(t, result["three"]),
                      net=summarize(f - t, result["net"]))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", type=Path, metavar="WORK")
    parser.add_argument("--masks", type=Path)
    options = parser.parse_args()
    if options.rebuild:
        if not options.masks:
            parser.error("supply a new --masks output path for --rebuild")
        generate(options.rebuild, options.masks)
    print(json.dumps(replay(options.masks or MASKS), indent=2, allow_nan=False))
