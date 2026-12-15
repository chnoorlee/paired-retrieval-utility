"""Paired refits and mask-only replay. See STABILITY.md."""
from __future__ import annotations

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path
from time import monotonic
import warnings

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
POPS = {"qwen2.5-3b": "popqa", "smollm2-1.7b": "replication"}
ARCHIVE = ("flan_t5_xl", "flan_t5_xxl", "gpt")
MODELS = (*POPS, *ARCHIVE)
SEED = 20261215


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


@lru_cache(maxsize=5)
def published(name):
    path = DATA / (POPS.get(name, "adaptive") + ".csv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["model"] == name]
    metric = "token" if name in POPS else "em"
    size = 3200 if name in POPS else 500
    check(len(rows) == (3200 if name in POPS else 3000), "held row count")
    groups = np.array([r["dataset"] for r in rows]).reshape(-1, size)
    check(np.all(groups == groups[:, :1]) and len(set(groups[:, 0])) == len(groups), "cells")
    check(len({r["id"] for r in rows}) == len({r["tie"] for r in rows}) == len(rows), "IDs")
    return dict(ids=np.array([r["id"] for r in rows]), size=size,
                tie=np.argsort(np.argsort([r["tie"] for r in rows])),
                scores=np.array([[float(r["score_" + k]) for r in rows] for k in ("four", "three")]),
                y=np.array([[int(r[p + "_" + metric]) for r in rows] for p in ("base", "rag")]))


def draw(groups, rng):
    out = np.empty(len(groups), dtype=int)
    for value in np.unique(groups):
        ix = np.flatnonzero(groups == value)
        out[ix] = rng.choice(ix, len(ix), replace=True)
    return out


def generator(name, rep, stage):
    # Share draws between generators in a study, not across studies.
    return np.random.default_rng([SEED, int(name in ARCHIVE), rep, stage])


def test_draw(name, rep):
    size = published(name)["size"]
    groups = np.arange(len(published(name)["ids"])) // size
    return draw(groups, generator(name, rep, 2))


def select(scores, tie, size):
    """Select exactly half per cell. Ties between copies are stable in draw order."""
    check(size % 2 == 0 and scores.shape == (2, len(tie)) and np.isfinite(scores).all(), "rank inputs")
    ranks = scores.reshape(2, -1, size)
    order = np.lexsort((np.broadcast_to(tie.reshape(-1, size), ranks.shape), -ranks))
    mask = np.zeros_like(order, dtype=bool)
    np.put_along_axis(mask, order[:, :, :size // 2], True, axis=-1)
    return mask.reshape(scores.shape)


@lru_cache(maxsize=5)
def inputs(folder, name):
    with np.load(folder / (name + ".npz"), allow_pickle=False) as record:
        y, train, cal, ids = (record[k] for k in ("y", "tr", "cal", "ids"))
    x = np.load(folder / (name + ".npy"), allow_pickle=False, mmap_mode="r")
    check(np.array_equal(ids, published(name)["ids"]), "held ID alignment")
    shape = (1200, 500, 2048) if name in POPS else (2398, 600, 768)
    check((len(train), len(cal), x.shape[1]) == shape and x.shape[0] == len(y) + len(ids), "design")
    check(y.shape == (len(train) + len(cal), 2) and np.isin(y, [0, 1]).all(), "targets")
    check(x.dtype == np.float64 and np.isfinite(x).all(), "features")
    return x, y.astype(np.int64), train, cal


def fit(x, y, tr, ca):
    """Use frequency weights on distinct rows for the bootstrap training objective."""
    from scipy.optimize import minimize_scalar
    from scipy.special import logsumexp, softmax
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    idx, counts = np.unique(tr, return_counts=True)
    data = x[idx]
    scaler = StandardScaler().fit(data, sample_weight=counts)
    scaler.transform(data, copy=False)
    b, r = y.T
    scores, temps = [], []
    for n, labels, pos, neg in [(4, 2*b+r, 1, 2), (3, 1+r-b, 2, 0)]:
        mdl = LogisticRegression(C=.001, solver="lbfgs", max_iter=1000, random_state=0, tol=1e-8)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            mdl.fit(data, labels[idx], sample_weight=counts)
        check(np.array_equal(mdl.classes_, np.arange(n)) and max(mdl.n_iter_) < 1000, "fit")
        coef = mdl.coef_.T / scaler.scale_[:, None]
        bias = mdl.intercept_ - scaler.mean_ @ coef
        val = x[ca] @ coef + bias
        target = labels[ca]

        def loss(log_temp):
            z = val / np.exp(log_temp)
            return np.mean(logsumexp(z, axis=1) - z[np.arange(len(z)), target])

        opt = minimize_scalar(loss, method="bounded", bounds=np.log([.05, 20.]),
                              options={"maxiter": 1000, "xatol": 1e-12})
        check(opt.success and np.isfinite(opt.fun), "temperature")
        temp = float(np.exp(opt.x))
        p = softmax((x[len(y):] @ coef + bias) / temp, axis=1)
        scores.append(p[:, pos] - p[:, neg])
        temps.append(temp)
    return np.asarray(scores), temps


def one(folder, name, rep):
    x, y, train, cal = inputs(folder, name)
    pub = published(name)
    if rep < 0:
        tr, ca = np.arange(len(train)), np.arange(len(cal))
    else:
        tr = draw(train, generator(name, rep, 0))
        ca = draw(cal, generator(name, rep, 1))
    scores, temps = fit(x, y, tr, len(train) + ca)
    fixed = select(scores, pub["tie"], pub["size"])
    if rep < 0:
        delta = float(np.max(np.abs(scores - pub["scores"])))
        expected = select(pub["scores"], pub["tie"], pub["size"])
        print(name, "max error", delta, "changed", np.sum(expected != fixed), flush=True)
        check(delta < 1e-5 and np.array_equal(expected, fixed), "baseline mismatch")
        return
    ix = test_draw(name, rep)
    joint = select(scores[:, ix], pub["tie"][ix], pub["size"])
    return np.packbits(np.stack([fixed, joint]), axis=-1), temps


def worker(args):
    # Import the estimator before limiting BLAS to include its native libraries.
    import sklearn.linear_model  # noqa: F401
    from threadpoolctl import threadpool_limits

    folder, names, rep = args
    with threadpool_limits(limits=1):
        result = {name: one(folder, name, rep) for name in names}
    return rep, result


def run(folder, reps, jobs, names=MODELS):
    from concurrent.futures import ProcessPoolExecutor

    check(reps >= 2 and reps % 2 == 0, "need even replicate count")
    check(not any(folder.glob("draw*.npz")), "Use a clean work folder for new refits")
    for n in names:
        worker((folder, (n,), -1))
    check_alignment(folder, names)
    start = monotonic()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for rep, result in pool.map(worker, ((folder, names, j) for j in range(reps))):
            np.savez(folder / f"draw{rep:04d}.npz", **{k: v[0] for k, v in result.items()},
                     temperatures=np.array([result[k][1] for k in names]))
            if (rep+1) % 10 == 0:
                print(rep+1, "draws", round(monotonic()-start,1), "seconds", flush=True)


def check_alignment(folder, names):
    for cohort in (tuple(POPS), ARCHIVE):
        if set(cohort).issubset(names):
            a = cohort[0]
            for b in cohort[1:]:
                check(np.array_equal(published(a)["ids"], published(b)["ids"]), "paired test IDs")
                if folder is not None:
                    for sa, sb in zip(inputs(folder, a)[2:], inputs(folder, b)[2:]):
                        check(np.array_equal(sa, sb), "paired dataset strata")


def archive_inputs(source, snapshot, folder):
    """Regenerate archive development pairs and frozen features from upstream data."""
    import refit_archive as old

    old.verify(source, old.ARCHIVES)
    old.verify(snapshot, old.ENCODER)
    questions, cells, train, cal, held = old.split_questions(source)
    answers, refs = old.read_predictions(source, cells, evaluation=False)
    ids = train + cal + held
    encode = old.make_encoder(snapshot)
    question = encode([questions[i] for i in ids])
    for name in ARCHIVE:
        direct = encode([answers[name, "nor"][i] for i in ids])
        features = np.column_stack((question, direct)).astype(np.float64)
        y = [[old.exact(answers[name, k][i], refs[i]) for k in ("nor", "oner")]
             for i in train + cal]
        np.save(folder / (name + ".npy"), features)
        np.savez(folder / (name + ".npz"), y=y, ids=[old.sha(i) for i in held],
                 tr=[i.split("|")[0] for i in train], cal=[i.split("|")[0] for i in cal])


def collect(folder, reps, names):
    check_alignment(folder, names)
    paths = [folder / f"draw{i:04d}.npz" for i in range(reps)]
    arrays = {k: [] for k in (*names, "temperatures")}
    for path in paths:
        with np.load(path, allow_pickle=False) as item:
            check(set(item.files) == set(arrays), "draw contents")
            for k in arrays:
                arrays[k].append(item[k])
    return {key: np.stack(values) for key, values in arrays.items()}


def unpack(name, bits, reps):
    pub = published(name)
    n, size = len(pub["ids"]), pub["size"]
    check(bits.shape == (reps, 2, 2, n // 8) and bits.dtype == np.uint8, "packed mask")
    masks = np.unpackbits(bits, axis=-1).astype(bool)
    check(np.all(masks.reshape(-1, size).sum(axis=1) == size // 2), "quota")
    return masks


def stats(values):
    return dict(mean=float(np.mean(values)), median=float(np.median(values)),
                central95=np.percentile(values, [2.5, 97.5]).tolist())


def summarize_group(names, masks, reps):
    """Each generator has the same number of held questions in a group."""
    n = sum(len(published(name)["ids"]) for name in names)
    counts = np.zeros((reps, 2, 2), dtype=int)
    changes = np.zeros((reps, 2), dtype=int)
    between = np.zeros((reps // 2, 2), dtype=int)
    for name in names:
        chosen = unpack(name, masks[name], reps)
        b, r = published(name)["y"]
        check(np.isin([b, r], [0, 1]).all(), "outcomes")
        ix = np.arange(len(b))
        for rep in range(reps):
            for j, sample in enumerate((ix, test_draw(name, rep))):
                scores = np.where(chosen[rep, j], r[sample], b[sample])
                counts[rep, j] += scores.sum(axis=1)
        changes += (chosen[:, :, 0] != chosen[:, :, 1]).sum(axis=-1)
        between += (chosen[::2, 0] != chosen[1::2, 0]).sum(axis=-1)
    output = dict(n=n, independent_pairs=reps // 2,
                  refit_turnover_pct={label: stats(100 * between[:, j] / n)
                                      for j, label in enumerate(("four", "three"))})
    for j, label in enumerate(("fixed", "joint")):
        four, three = counts[:, j].T
        delta = four - three
        output[label] = dict(delta_pp=stats(100 * delta / n),
                             scheme_turnover_pct=stats(100 * changes[:, j] / n),
                             four_hits=stats(four), three_hits=stats(three),
                             positive=int((delta > 0).sum()), zero=int((delta == 0).sum()),
                             negative=int((delta < 0).sum()))
    return output


def summary(masks):
    names = ARCHIVE if set(masks) == set(ARCHIVE) | {"temperatures"} else MODELS
    check(set(masks) == set(names) | {"temperatures"}, "model list")
    check_alignment(None, names)
    temps = masks["temperatures"]
    reps = len(temps)
    check(reps > 0 and reps % 2 == 0, "even replicate count")
    check(temps.shape == (reps, len(names), 2) and np.all((temps >= .05) & (temps <= 20)),
          "calibration")
    out = dict(replicates=reps, seed=SEED, temperature_range=[float(temps.min()), float(temps.max())])
    for name in names:
        out[POPS.get(name, name)] = summarize_group((name,), masks, reps)
    out["adaptive"] = summarize_group(ARCHIVE, masks, reps)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fit", type=Path, help="Fit from prepared inputs, save new draws there")
    mode.add_argument("--collect", type=Path, help="Read completed draws and input manifests")
    mode.add_argument("--replay", type=Path, help="Numerical mask file to replay")
    parser.add_argument("--source", type=Path, help="Adaptive-RAG input folder for archive-only refit")
    parser.add_argument("--snapshot", type=Path, help="MiniLM snapshot folder")
    parser.add_argument("--archive-only", action="store_true")
    parser.add_argument("--reps", type=int, default=400)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--save", type=Path, help="Write a new NPZ of masks and temperatures")
    parser.add_argument("--output", type=Path, help="Write a new JSON summary")
    args = parser.parse_args()
    if args.source or args.snapshot:
        check(args.fit and args.archive_only and args.source and args.snapshot, "archive options")
        args.fit.mkdir(parents=True, exist_ok=False)
        archive_inputs(args.source, args.snapshot, args.fit)
    names = ARCHIVE if args.archive_only else MODELS
    if args.fit:
        run(args.fit, args.reps, args.jobs, names)
    if args.fit or args.collect:
        masks = collect(args.fit or args.collect, args.reps, names)
    else:
        with np.load(args.replay or DATA / "stability.npz", allow_pickle=False) as record:
            masks = dict(record)
    result = summary(masks)
    if args.save:
        with args.save.open("xb") as stream:
            np.savez_compressed(stream, **masks)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(encoded + "\n")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
