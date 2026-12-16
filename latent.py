"""Grouped-neutral fit at unit temperature and action replay. See LATENT.md."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import warnings

import numpy as np

import refit_stability as rs
from refit_stability import check

C = .001
NSTART = 7
FILE = rs.DATA / "latent.npz"
METHODS = ("three", "tied", "latent", "four")


def objective(theta, x, u):
    """Return mean penalized loss and gradient. The last row holds intercepts."""
    from scipy.special import logsumexp

    w = theta.reshape(-1, 4)
    z = x @ w[:-1] + w[-1]
    log_denom = logsumexp(z, axis=1)
    residual = np.exp(z - log_denom[:, None])
    changed = np.flatnonzero(u)
    labels = np.where(u[changed] == 1, 1, 2)
    neutral = np.flatnonzero(u == 0)
    cols = np.ix_(neutral, [0, 3])
    log_mass = np.logaddexp(z[neutral, 0], z[neutral, 3])
    residual[changed, labels] -= 1
    residual[cols] -= np.exp(z[cols] - log_mass[:, None])
    loss = (log_denom.sum() - z[changed, labels].sum() - log_mass.sum()
            + np.sum(w[:-1]**2) / (2*C))
    grad = np.vstack((x.T @ residual + w[:-1]/C, residual.sum(axis=0)))
    return loss / len(u), grad.ravel() / len(u)


def gradient_error():
    rng = np.random.default_rng(20261216)
    x, u = rng.normal(size=(12, 3)), np.tile([-1, 0, 1], 4)
    theta = rng.normal(scale=.01, size=16)
    _, grad = objective(theta, x, u)
    h = 1e-6
    fd = np.array([(objective(theta + v, x, u)[0] - objective(theta - v, x, u)[0]) / (2*h)
                   for v in h * np.eye(len(theta))])
    return float(np.max(np.abs(grad - fd)))


def starts(model):
    w = np.vstack((model.coef_.T, model.intercept_))
    w[:, [0, 3]] = w[:, [0, 3]].mean(axis=1, keepdims=True)
    yield w
    for seed in range(NSTART - 1):
        rng = np.random.default_rng([20261216, seed])
        v = rng.normal(size=len(w)-1)
        v *= (.05 if seed % 2 == 0 else .5) / np.linalg.norm(v)
        out = w.copy()
        out[:, 0] += np.r_[v, .5]
        out[:, 3] -= np.r_[v, .5]
        yield out


def choose(stats):
    # Columns: converged, iterations, mean objective, gradient infinity norm,
    # neutral slope gap (L2 norm), absolute neutral intercept gap.
    check(stats.shape == (NSTART, 6) and np.isfinite(stats).all(), "optimizer summary")
    valid = stats[:, 0] == 1
    check(valid.any(), "no converged start")
    return int(np.flatnonzero(valid & (stats[:, 2] <= stats[valid, 2].min() + 1e-12))[0])


def fit_one(folder, name):
    from scipy.optimize import minimize
    from scipy.special import softmax
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import tied

    x, y, train, _ = rs.inputs(folder, name)
    n = len(train)
    scaler = StandardScaler().fit(x[:n])
    data = scaler.transform(x[:n])
    b, r = y[:n].T
    u = r - b
    tied_model = tied.fit(data, u)
    stats, params = [], []
    for w in starts(tied_model):
        result = minimize(objective, w.ravel(), args=(data, u), method="L-BFGS-B", jac=True,
                          options=dict(maxiter=2000, gtol=1e-8, ftol=1e-14, maxls=50))
        theta = result.x.reshape(-1, 4)
        params.append(theta)
        gap = theta[:, 0] - theta[:, 3]
        stats.append([int(result.success), result.nit, result.fun, np.max(np.abs(result.jac)),
                      np.linalg.norm(gap[:-1]), abs(gap[-1])])
    stats = np.asarray(stats)
    best = choose(stats)
    held = scaler.transform(x[len(y):])
    scores = []
    for target, pos, neg, n_classes in [(1+u, 2, 0, 3), (2*b+r, 1, 2, 4)]:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model = LogisticRegression(C=C, solver="lbfgs", max_iter=1000, random_state=0,
                                       tol=1e-8).fit(data, target)
        check(np.array_equal(model.classes_, np.arange(n_classes)), "missing class")
        p = model.predict_proba(held)
        scores.append(p[:, pos] - p[:, neg])
    p = tied_model.predict_proba(held)
    scores.append(p[:, 1] - p[:, 2])
    max_share = []
    for w in params:
        p = softmax(held @ w[:-1] + w[-1], axis=1)
        scores.append(p[:, 1] - p[:, 2])
        # Track the same component across rows, choosing it by the smaller
        # fitted intercept. Evaluate the diagnostic after start selection.
        delta = w[:, 0] - w[:, 3]
        if delta[-1] > 0:
            delta = -delta
        log_odds = max((a @ delta[:-1]).max() for a in (data, held)) + delta[-1]
        max_share.append(np.exp(-np.logaddexp(0, -log_odds)))
    record = rs.published(name)
    check(len(scores) % 2 == 0, "score pairs")
    masks = np.vstack([rs.select(np.array(scores[i:i+2]), record["tie"], record["size"])
                       for i in range(0, len(scores), 2)])
    print(name, "selected start", best, "converged", int(stats[:, 0].sum()), flush=True)
    return {name: np.packbits(masks, axis=1), name+"_stats": stats,
            name+"_ids": digest(record), name+"_share": np.array(max_share)}


def digest(record):
    return hashlib.sha256("\n".join(record["ids"]).encode("ascii")).hexdigest()


def replay(name, saved):
    rec = rs.published(name)
    check(str(saved[name+"_ids"]) == digest(rec), "row order")
    stats = saved[name+"_stats"]
    best = choose(stats)
    share = saved[name+"_share"]
    check(share.shape == (NSTART,) and np.all((0 <= share) & (share <= 1)), "shares")
    mask = np.unpackbits(saved[name], axis=1).astype(bool)
    check(mask.shape == (3 + NSTART, len(rec["ids"])), "action shape")
    size = rec["size"]
    check(np.all(mask.reshape(-1, size).sum(axis=1) == size // 2), "quota")
    if name != "smollm2-1.7b":
        path = rs.DATA / ("popqa.csv" if name in rs.POPS else "adaptive.csv")
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = [row for row in csv.DictReader(f) if row["model"] == name]
        scores = np.array([[float(row["score_uncalibrated_" + k]) for row in rows]
                           for k in ("three", "four")])
        check(np.array_equal(mask[:2], rs.select(scores, rec["tie"], size)), "unit T mismatch")
    base, rag = rec["y"]
    hits = np.where(mask, rag, base)
    order = [0, 2, 3 + best, 1]
    diff = hits[1] - hits[3 + best]
    return dict(hits=hits[order].sum(axis=1).tolist(), selected=best,
                switches=int(np.sum(mask[1] != mask[3+best])),
                wins=int(np.sum(diff > 0)), losses=int(np.sum(diff < 0)),
                symmetric_vs_tied=int(np.sum(mask[3] != mask[2])),
                asymmetric_vs_three=np.sum(mask[4:] != mask[0], axis=1).tolist(),
                max_share_asymmetric=float(share[1:].max()),
                all_latent_hits=hits[3:].sum(axis=1).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--archive-only", action="store_true")
    args = parser.parse_args()
    if (args.refit is None) != (args.output is None):
        parser.error("supply --refit and --output together")
    names = rs.ARCHIVE if args.archive_only else rs.MODELS
    if args.refit:
        from threadpoolctl import threadpool_limits
        error = gradient_error()
        check(error < 1e-8, "gradient check")
        print("Gradient error", error, flush=True)
        result = {}
        with threadpool_limits(limits=1):
            for name in names:
                result.update(fit_one(args.refit, name))
                print(name, replay(name, result), flush=True)
        with args.output.open("xb") as out:
            np.savez_compressed(out, **result)
    print("Counts in order", METHODS)
    with np.load(args.output or FILE, allow_pickle=False) as saved:
        for name in names:
            print(name, replay(name, saved))
            if args.details:
                print(saved[name+"_stats"])


if __name__ == "__main__":
    main()
