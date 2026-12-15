"""Sensitivity of a positive-score rule under the recorded paired refits."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np

import refit_stability as s


def refit(folder, name, rep):
    x, y, train, cal = s.inputs(folder, name)
    pub = s.published(name)
    tr = s.draw(train, s.generator(name, rep, 0))
    ca = s.draw(cal, s.generator(name, rep, 1))
    scores, temps = s.fit(x, y, tr, len(train) + ca)
    idx = s.test_draw(name, rep)
    masks = np.stack([s.select(scores, pub["tie"], pub["size"]),
                      s.select(scores[:, idx], pub["tie"][idx], pub["size"])])
    return np.packbits(masks, axis=-1), np.packbits(scores > 0, axis=-1), temps


def worker(args):
    import sklearn.linear_model  # noqa: F401
    from threadpoolctl import threadpool_limits

    folder, names, rep = args
    with threadpool_limits(limits=1):
        return rep, {name: refit(folder, name, rep) for name in names}


def run(folder, work, names, reps, jobs):
    """Verify all exact-quota decisions before retaining any signs from a draw."""
    s.check(1 <= reps <= 400 and jobs > 0, "replicate or worker count")
    s.check_alignment(folder, names)
    work.mkdir(parents=True, exist_ok=False)
    with np.load(s.DATA / "stability.npz", allow_pickle=False) as archive:
        base = dict(archive)
    start = monotonic()
    for name in names:
        s.worker((folder, (name,), -1))
    max_error = 0.0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for rep, result in pool.map(worker, ((folder, names, i) for i in range(reps))):
            signs = {}
            for name, (masks, positive, temps) in result.items():
                s.check(np.array_equal(masks, base[name][rep]), f"exact masks {name} {rep}")
                ref = base["temperatures"][rep, s.MODELS.index(name)]
                err = float(np.abs(ref - temps).max())
                s.check(err < 1e-5, f"calibration {name} {rep}")
                max_error = max(max_error, err)
                signs[name] = positive
            with (work / f"draw{rep:04d}.npz").open("xb") as stream:
                np.savez(stream, **signs)
            if (rep + 1) % 10 == 0 or rep + 1 == reps:
                print(rep + 1, "matched draws", round(monotonic() - start, 1),
                      "seconds, max temperature delta", max_error, flush=True)


def collect(folders, reps):
    s.check(1 <= reps <= 400, "replicate count")
    arrays = {}
    for folder in folders:
        columns = {}
        for rep in range(reps):
            path = folder / f"draw{rep:04d}.npz"
            with np.load(path, allow_pickle=False) as record:
                if not columns:
                    s.check(set(record.files) and not set(record.files).intersection(arrays),
                            "empty or duplicate generator")
                    columns = {name: [] for name in record.files}
                s.check(set(record.files) == set(columns), "generator mismatch across draws")
                for name in columns:
                    columns[name].append(record[name])
        arrays.update({name: np.stack(seq) for name, seq in columns.items()})
    return arrays


def counts(exact, signs, outcomes, size):
    """Both codings by cell. Omitted neutral cases save calls with no hit change."""
    b, r = outcomes
    gain = r - b
    keep = exact & signs
    skip = exact & ~signs

    def tally(values):
        return values.reshape(2, -1, size).sum(axis=-1)

    direct = tally(np.broadcast_to(b, exact.shape))
    full = tally(exact * gain)
    stopped = tally(keep * gain)
    avoided = tally(skip & (gain == -1))
    missed = tally(skip & (gain == 1))
    s.check(np.array_equal(stopped - full, avoided - missed), "gain identity")
    return np.stack((direct, full, stopped, tally(skip), avoided, missed), axis=-1)


def evaluate(name, bits, base, reps):
    pub = s.published(name)
    size, n = pub["size"], len(pub["ids"])
    y = pub["y"]
    s.check(np.isin(y, [0, 1]).all(), "binary outcomes")
    s.check(bits.shape == (reps, 2, n // 8) and bits.dtype == np.uint8, "packed signs")
    positive = np.unpackbits(bits, axis=-1).astype(bool)
    masks = s.unpack(name, base[:reps], reps)
    exact = s.select(pub["scores"], pub["tie"], size)
    original = counts(exact, pub["scores"] > 0, y, size)
    fixed, joint = [], []
    for rep in range(reps):
        ix = s.test_draw(name, rep)
        sign = positive[rep]
        fixed.append(counts(masks[rep, 0], sign, y, size))
        joint.append(counts(masks[rep, 1], sign[:, ix], y[:, ix], size))
    return {"original": original[None, ...], "fixed": np.stack(fixed), "joint": np.stack(joint)}


def directions(values):
    return dict(**s.stats(values), positive=int((values > 0).sum()), zero=int((values == 0).sum()),
                negative=int((values < 0).sum()))


def describe(panels, n):
    """Aggregate counts within draws before taking percentiles or directions."""
    out = dict(n=n, half_quota=n // 2)
    for key, panel in panels.items():
        row = out[key] = {}
        for j, coding in enumerate(("four", "three")):
            direct, full, stopped, saved, avoided, missed = panel[:, j].T
            diff = stopped - full
            numbers = dict(direct_hits=direct, exact_hits=direct + full, cap_hits=direct + stopped,
                           calls_saved=saved, harms_avoided=avoided, missed_benefits=missed,
                           cap_minus_exact_hits=diff, cap_minus_exact_pp=100 * diff / n,
                           cap_minus_direct_hits=stopped, cap_minus_direct_pp=100 * stopped / n)
            if key == "original":
                row[coding] = {k: v.item() for k, v in numbers.items()}
            else:
                row[coding] = {k: directions(v) for k, v in numbers.items()}
        delta = panel[:, 0, 2] - panel[:, 1, 2]
        values = 100 * delta / n
        row["cap_four_minus_three_pp"] = values.item() if key == "original" else directions(values)
    return out


def cell_labels(name):
    with (s.DATA / "adaptive.csv").open(encoding="utf-8-sig", newline="") as stream:
        return [r["dataset"] for r in csv.DictReader(stream)
                if r["model"] == name][::s.published(name)["size"]]


def summary(signs):
    names = s.ARCHIVE if set(signs) == set(s.ARCHIVE) else s.MODELS
    s.check(set(names) == set(signs), "model list")
    reps = len(signs[names[0]])
    s.check(1 <= reps <= 400, "replicate count")
    s.check_alignment(None, names)
    result = dict(replicates=reps, seed=s.SEED)
    pooled = {}
    total = 0
    with np.load(s.DATA / "stability.npz", allow_pickle=False) as exact:
        for name in names:
            pub = s.published(name)
            n = len(pub["ids"])
            cells = evaluate(name, signs[name], exact[name], reps)
            panels = {k: v.sum(axis=2) for k, v in cells.items()}
            row = result[s.POPS.get(name, name)] = describe(panels, n)
            if name in s.ARCHIVE:
                row["cells"] = {
                    label: describe({k: v[:, :, i] for k, v in cells.items()}, pub["size"])
                    for i, label in enumerate(cell_labels(name))
                }
                for key, panel in panels.items():
                    pooled[key] = pooled.get(key, 0) + panel
                total += n
    result["adaptive"] = describe(pooled, total)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fit", type=Path, help="Folder of prepared arrays, see STABILITY.md")
    mode.add_argument("--collect", action="append", type=Path, help="Completed draws, repeat per folder")
    mode.add_argument("--replay", type=Path, help="Packed score signs for a numerical replay")
    parser.add_argument("--archive-only", action="store_true", help="Fit archive generators only")
    parser.add_argument("--work", type=Path, help="New directory for fitting outputs")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--reps", type=int, default=400, help="First draws to fit or collect")
    parser.add_argument("--save", type=Path, help="New file for packed score signs")
    parser.add_argument("--output", type=Path, help="New JSON results file")
    args = parser.parse_args()
    if args.fit:
        s.check(args.work is not None, "specify --work for new draws")
        names = s.ARCHIVE if args.archive_only else s.MODELS
        run(args.fit, args.work, names, args.reps, args.jobs)
        signs = collect([args.work], args.reps)
    elif args.collect:
        signs = collect(args.collect, args.reps)
    else:
        with np.load(args.replay or s.DATA / "stop_refits.npz", allow_pickle=False) as archive:
            signs = dict(archive)
    result = summary(signs)
    if args.save:
        with args.save.open("xb") as stream:
            np.savez_compressed(stream, **signs)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(encoded + "\n")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
