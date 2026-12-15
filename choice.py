"""Exploratory archive validation of a label choice and a usable budget."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from caps import read_cells
from refit_archive import (
    ARCHIVES,
    ENCODER,
    MODELS,
    TASKS,
    check,
    exact,
    make_encoder,
    read_predictions,
    sha,
    split_questions,
    verify,
)

CACHE = {
    "question": "e6da8f36b738a5f5744c94835c7010d21a1aa97b5613919f8206cbbd8e95fd7c",
    "flan_t5_xl": "1594b4fc1ab43b3de611d08577ff715261f56b8a216ee266fe276275189962ef",
    "flan_t5_xxl": "58887f9362f6ff67afd0e77a912ad8e950376303fb1d1d4d9be0b30674b51215",
    "gpt": "f84d701b449705cdf642f18397040bf2298459e128b02d3199f95052b6985fec",
}


def scores(x, labels, n, num_classes, c, split):
    fit = LogisticRegression(C=c, tol=1e-8, max_iter=1000, random_state=0).fit(
        x[:n], labels[:n]
    )
    check(np.array_equal(fit.classes_, np.arange(num_classes)), "classes")
    logits = fit.decision_function(x[n:])
    mask = np.arange(600) % 100 < (50 if split else 100)
    y = labels[n:][mask]

    def loss(log_temp):
        z = logits[:600][mask] / np.exp(log_temp)
        return np.mean(logsumexp(z, axis=1) - z[np.arange(len(y)), y])

    opt = minimize_scalar(
        loss,
        bounds=np.log([0.05, 20.0]),
        method="bounded",
        options={"maxiter": 1000, "xatol": 1e-12},
    )
    check(opt.success and np.isfinite(opt.fun), "calibration")
    p = softmax(logits / np.exp(opt.x), axis=1)
    return p[:, 1] - p[:, 2] if num_classes == 4 else p[:, 2] - p[:, 0]


def pick(values, ties, utility):
    """Validation only. Return scheme at half and utilization in tenths."""
    check(len(utility) == 50 and values.shape == (2, 50), "validation split")
    totals = []
    for row in values:
        rank = np.lexsort((ties, -row))
        totals.append(np.r_[0, utility[rank].cumsum()[4:25:5]])
    totals = np.array(totals)
    return int(np.argmax(totals[:, -1])), np.argmax(totals, axis=1), totals.tolist()


def analyze(x, train, cal, held, base, rag, model, evaluation):
    n = len(train)
    check((len(x), len(base), len(rag), n) == (5998, 2998, 2998, 2398), "roles")
    x = StandardScaler().fit(x[:n]).transform(x)
    labels = [(3, 1 + rag - base), (4, 2 * base + rag)]
    cases = []
    for split, c in [(True, 0.001)] + [(False, k) for k in (0.0001, 0.001, 0.01, 0.1)]:
        s = np.stack([scores(x, y, n, k, c, split) for k, y in labels])
        for j, ds in enumerate(TASKS):
            a = slice(100 * j + 50, 100 * j + 100)
            h = slice(500 * j, 500 * j + 500)
            row = dict(task=ds, model=model, split=split, C=c)
            if split:
                ties = [sha("tie|" + i) for i in cal[a]]
                selected, use, totals = pick(s[:, a], ties, (rag - base)[n:][a])
                row.update(chosen=3 + selected, validation_gain=totals)
            rows = evaluation[ds, model]
            check(
                [sha(i) for i in held[h]] == [r["id"] for r in rows], "held row order"
            )
            test = s[:, 600:][:, h]
            if not split and c == 0.001:
                original = np.array(
                    [[float(r["score_" + k]) for r in rows] for k in ("three", "four")]
                )
                check(np.max(abs(test - original)) < 1e-6, "reference score mismatch")
            ties = [r["tie"] for r in rows]
            rank = [np.lexsort((ties, -v)) for v in test]
            b, r = [
                np.array([int(t[k + "_em"]) for t in rows]) for k in ("base", "rag")
            ]

            def hits(i, calls):
                return int(b.sum() + (r - b)[rank[i][:calls]].sum())

            fixed = [hits(i, 250) for i in range(2)]
            row.update(
                fixed=fixed, different=len(set(rank[0][:250]) ^ set(rank[1][:250]))
            )
            if split:
                calls = (use * 50).tolist()
                row.update(
                    selected_hits=fixed[selected],
                    calls=calls,
                    flexible=[hits(i, calls[i]) for i in range(2)],
                )
            cases.append(row)
    return cases


def study(source, cache, snapshot):
    verify(source, ARCHIVES)
    questions, cells, train, cal, held = split_questions(source)
    answers, refs = read_predictions(source, cells, evaluation=False)
    dev = train + cal
    check(set(refs).isdisjoint(held), "unexpected held labels")
    if cache:
        verify(cache, {k + ".npy": v for k, v in CACHE.items()})

        def features(k, texts):
            return np.load(cache / (k + ".npy"), allow_pickle=False)

    else:
        verify(snapshot, ENCODER)
        encode = make_encoder(snapshot)

        def features(k, texts):
            return encode([texts[i] for i in dev + held])

    q = features("question", questions)
    evaluation = read_cells("adaptive")
    results = []
    for model in MODELS:
        direct = features(model, answers[model, "nor"])
        b, r = [
            np.array([int(exact(answers[model, k][i], refs[i])) for i in dev])
            for k in ("nor", "oner")
        ]
        x = np.column_stack((q, direct)).astype(np.float64)
        results.extend(analyze(x, train, cal, held, b, r, model, evaluation))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    features_arg = parser.add_mutually_exclusive_group(required=True)
    features_arg.add_argument("--cache", type=Path)
    features_arg.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        print(
            json.dumps(
                study(args.source, args.cache, args.snapshot), indent=2, allow_nan=False
            )
        )
