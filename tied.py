"""Refit the symmetric neutral target on the archive at unit temperature."""

import argparse
import csv
import json
import os
from pathlib import Path
import warnings

import numpy as np

import refit_archive as archive
from refit_archive import check
import replay
import switches

POLICIES = ("uncalibrated_four", "tied", "uncalibrated_three")
CSV = Path(__file__).resolve().parent / "data" / "adaptive.csv"


def targets(utility):
    """Return row indices, class labels and weights with unit mass per pair."""
    u = np.asarray(utility)
    check(u.ndim == 1 and set(np.unique(u)) == {-1, 0, 1}, "Missing or invalid utility")
    zero = np.flatnonzero(u == 0)
    rows = np.concatenate((np.arange(u.size), zero))
    # Label 1 is benefit and label 2 is harm. Labels 0 and 3 share unchanged pairs.
    labels = np.concatenate((np.select([u == 1, u == -1], [1, 2]), np.full(len(zero), 3)))
    weights = np.where(u[rows] == 0, .5, 1.)
    check(np.all(np.bincount(rows, weights=weights) == 1), "Pair weights")
    return rows, labels, weights


def fit(x, utility):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    idx, labels, weights = targets(utility)
    check(x.ndim == 2 and len(x) == len(utility), "Training dimensions")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = LogisticRegression(C=.001, solver="lbfgs", tol=1e-8, max_iter=1000,
                                   random_state=0).fit(x[idx], labels, sample_weight=weights)
    check(np.array_equal(model.classes_, np.arange(4)) and max(model.n_iter_) < 1000,
          "Unexpected classes or incomplete fit")
    params = np.column_stack((model.intercept_, model.coef_))
    gap = float(np.max(np.abs(params[0] - params[3])))
    check(gap <= 1e-8, f"Asymmetric neutral logits ({gap})")
    return model


def reconstruct(source, snapshot):
    from scipy.special import softmax
    from sklearn.preprocessing import StandardScaler

    questions, cells, train, cal, held = archive.split_questions(source)
    answers, refs = archive.read_predictions(source, cells, evaluation=False)
    ids = train + cal + held
    encode = archive.make_encoder(snapshot)
    question = encode([questions[uid] for uid in ids])
    scores = {}
    for name in archive.MODELS:
        print("Encoding and fitting", name, flush=True)
        direct = encode([answers[name, "nor"][uid] for uid in ids])
        features = np.column_stack((question, direct)).astype(np.float64)
        check(features.shape == (5998, 768), "Feature alignment")
        x = StandardScaler().fit(features[:len(train)]).transform(features)
        b, r = [np.array([archive.exact(answers[name, k][uid], refs[uid]) for uid in train])
                for k in ("nor", "oner")]
        model = fit(x[:len(train)], r - b)
        test = x[-len(held):]
        p = model.predict_proba(test)
        scores[name] = p[:, 1] - p[:, 2]
        check(np.isfinite(scores[name]).all(), "Nonfinite utility")
        # Repeat with exactly equal neutral logits. This projection leaves the
        # grouped logit unchanged up to second order in the numerical mismatch.
        z = model.decision_function(test)
        neutral = (z[:, 0] + z[:, 3]) / 2
        gap = np.max(np.abs(z[:, 0] - z[:, 3]))
        equal = softmax(np.column_stack((neutral, z[:, 1:3], neutral)), axis=1)
        error = np.max(np.abs(scores[name] - (equal[:, 1] - equal[:, 2])))
        margin = min(np.diff(np.sort(cell)[249:251])[0] for cell in scores[name].reshape(-1, 500))
        print("Largest neutral logit gap, score error, smallest half-quota margin", gap, error, margin)
        check(error <= 1e-10 and margin > 2 * error, "Unstable symmetric approximation")
    return held, scores


def compare(held, scores):
    archive.verify(CSV.parent, {CSV.name:
                   "604db5cfc6410940b99889aeb71eaf793dc060e74c8467e9840825e7e4c5879f"})
    cells = replay.read_study(CSV, "adaptive")
    with CSV.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for j, ds in enumerate(archive.TASKS):
            subset = slice(500 * j, 500 * (j + 1))
            ids = held[subset]
            ties = [archive.sha("tie|" + uid) for uid in ids]
            for name in archive.MODELS:
                for uid, tie in zip(ids, ties, strict=True):
                    row = next(reader)
                    check((row["dataset"], row["model"], row["id"], row["tie"])
                          == (ds, name, archive.sha(uid), tie), "Archive row alignment")
                cells[ds, name].orders["tied"] = np.lexsort((ties, -scores[name][subset]))
        check(next(reader, None) is None, "Extra rows")
    return switches.analyze(cells, POLICIES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json" or args.output.exists():
        parser.error("Choose a new .json output path")
    archive.verify(args.source, archive.ARCHIVES)
    archive.verify(args.snapshot, archive.ENCODER)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1")
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        result = compare(*reconstruct(args.source, args.snapshot))
    content = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content + "\n")
    print(result["total"])


if __name__ == "__main__":
    main()
