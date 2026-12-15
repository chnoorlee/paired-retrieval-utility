"""Exploratory simulation. These probabilities and draws are not QA measurements."""

import json
import warnings
import numpy as np
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def features(rng, n):
    return rng.uniform([0.5, -1.0], [1.5, 1.0], (n, 2))


def distribution(x, a):
    v, t = x.T
    return softmax(np.column_stack([a * t, v, np.zeros(len(t)), -a * t]), axis=1)


def value(scores, truth):
    if len(truth) != len(scores) or len(scores) % 2:
        raise ValueError("Even test batch required")
    chosen = np.argsort(-scores, kind="stable")[: len(scores) // 2]
    return 100 * truth[chosen].sum() / len(scores)


def comparison(x, labels, test, truth, c):
    scaler = StandardScaler().fit(x)
    train, z = scaler.transform(x), scaler.transform(test)
    out = []
    for y, pos, neg in [(labels, 1, 2), (np.array([1, 2, 0, 1])[labels], 2, 0)]:
        model = LogisticRegression(C=c, tol=1e-8, max_iter=1000, random_state=0).fit(
            train, y
        )
        if not np.array_equal(model.classes_, np.arange(4 if pos == 1 else 3)):
            raise ValueError("Missing training class")
        p = model.predict_proba(z)
        out.append(value(p[:, pos] - p[:, neg], truth))
    return out


def simulate(reps=200):
    rng = np.random.default_rng(20261215)
    test = features(rng, 10000)
    results = []
    for a in (0, 1, 2, 4):
        p = distribution(test, a)
        truth = p[:, 1] - p[:, 2]
        oracle = value(truth, truth)
        for n in (1200, 12000):
            runs = {0.001: [], 1.0: []}
            for _ in range(reps):
                x = features(rng, n)
                cdf = distribution(x, a).cumsum(axis=1)
                labels = (rng.random((n, 1)) >= cdf[:, :3]).sum(axis=1)
                for c, pairs in runs.items():
                    pairs.append(comparison(x, labels, test, truth, c))
            for c, pairs in runs.items():
                four, three = np.array(pairs).T
                delta = four - three
                results.append(
                    dict(
                        a=a,
                        n=n,
                        C=c,
                        repetitions=reps,
                        oracle_pp=oracle,
                        regret4_pp=oracle - four.mean(),
                        regret3_pp=oracle - three.mean(),
                        mean_pp=delta.mean(),
                        sd_pp=delta.std(ddof=1),
                        range95_pp=np.percentile(delta, [2.5, 97.5]).tolist(),
                        positive=int((delta > 0).sum()),
                        negative=int((delta < 0).sum()),
                    )
                )
    return results


if __name__ == "__main__":
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        print(json.dumps(simulate(), indent=2, allow_nan=False))
