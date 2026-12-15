"""Re-evaluate fixed rankings under upper bounds on retrieval. No fitting."""

import csv
import json
from pathlib import Path
import numpy as np

DATA = Path(__file__).parent / "data"


def read_cells(study):
    cells = {}
    with (DATA / (study + ".csv")).open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            cells.setdefault((row["dataset"], row["model"]), []).append(row)
    return cells


def order(rows, method):
    scores = np.array([float(row["score_" + method]) for row in rows])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite score")
    ties = [r["tie"] for r in rows]
    if len(set(ties)) != len(ties):
        raise ValueError("Duplicate tie key")
    return scores, np.lexsort((ties, -scores))


def rescored(counts, rank, gains, k, eligible):
    """Rerank copies within each resampled cell. Count partial boundary ties."""
    m = counts[:, rank]
    take = np.minimum(m, np.maximum(0, k - m.cumsum(axis=1) + m))
    y = take * gains[rank]
    return np.column_stack(
        (y.sum(axis=1), y[:, :eligible].sum(axis=1), take[:, :eligible].sum(axis=1))
    )


def estimate(study, reps=10000):
    cells = read_cells(study)
    metric = "em" if study == "adaptive" else "token"
    size = sum(map(len, cells.values()))
    rng = np.random.default_rng(20261215)
    methods = ("four", "three")
    measures = {m: np.zeros((reps, 3), dtype=np.int64) for m in methods}
    thinned = {m: np.zeros(reps) for m in methods}
    records = {}
    skipped = []
    baseline = 0
    quartiles = {m: np.zeros(4, dtype=int) for m in methods}
    info = {}
    for (ds, model), rows in cells.items():
        b, r = [
            np.array([int(row[p + "_" + metric]) for row in rows])
            for p in ("base", "rag")
        ]
        gains = r - b
        baseline += int(b.sum())
        n = len(rows)
        if n % 4:
            raise ValueError("Quarter quotas must be integral")
        ids = [row["id"] for row in rows]
        if ds in info and ids != info[ds][0]:
            raise ValueError("Unpaired generators")
        ranks = {}
        for m in methods:
            scores, rank = order(rows, m)
            ranks[m] = (rank, int((scores > 0).sum()))
            omitted = gains[rank[ranks[m][1] : n // 2]]
            if len(omitted):
                full_gain = int(gains[rank[: n // 2]].sum())
                kept_gain = full_gain - int(omitted.sum())
                random_gain = full_gain * (n // 2 - len(omitted)) / (n // 2)
                skipped.append(
                    dict(
                        dataset=ds,
                        model=model,
                        scheme=m,
                        calls_saved=len(omitted),
                        missed_benefits=int((omitted == 1).sum()),
                        harms_avoided=int((omitted == -1).sum()),
                        exact_minus_draft=full_gain,
                        cap_minus_draft=kept_gain,
                        expected_random_subset_minus_draft=random_gain,
                        cap_minus_expected_subset=kept_gain - random_gain,
                    )
                )
            quartiles[m] += gains[rank].reshape(4, -1).sum(axis=1)
            for q in (25, 50, 75, 100):
                k = q * n // 100
                for price in (None, 0, 0.01, 0.05, 0.10):
                    take = k if price is None else min(k, int((scores > price).sum()))
                    h = int(b.sum() + gains[rank[:take]].sum())
                    z = records.setdefault((m, q, price), [0, 0, 0.0])
                    z[0] += take
                    z[1] += h
                    z[2] += float(b.sum() + take * gains.mean())
        info.setdefault(ds, (ids, []))[1].append((gains, ranks))
    for ids, generators in info.values():
        n = len(ids)
        for start in range(0, reps, 128):
            batch = min(128, reps - start)
            draw = rng.integers(n, size=(batch, n))
            counts = np.bincount(
                (draw + n * np.arange(batch)[:, None]).ravel(), minlength=batch * n
            ).reshape(batch, n)
            for u, ranks in generators:
                for m, (rank, eligible) in ranks.items():
                    cell = rescored(
                        counts, rank, u, n // 2, eligible
                    )
                    measures[m][start : start + batch] += cell
                    # Uniformly retain the realized number of searches from
                    # this cell's exact half. Expectation counts drawn copies.
                    thinned[m][start : start + batch] += cell[:, 0] * cell[:, 2] / (n // 2)

    def bounds(delta):
        return np.percentile(100 * delta / size, [2.5, 97.5]).tolist()

    resampled = {}
    for m, matrix in measures.items():
        exact, cap, calls = matrix.T
        resampled[m] = dict(
            cap_minus_exact_pp=bounds(cap - exact),
            cap_minus_expected_subset_pp=bounds(cap - thinned[m]),
            cap_minus_direct_pp=bounds(cap),
            coverage_pct=bounds(calls),
        )
    resampled["cap_four_minus_three_pp"] = bounds(
        measures["four"][:, 1] - measures["three"][:, 1]
    )
    summary = [
        dict(
            scheme=m,
            quota=q,
            price=p,
            calls=k,
            hits=h,
            net_hits=h - (p or 0) * k,
            uniform_hits=w,
        )
        for (m, q, p), (k, h, w) in records.items()
    ]
    return dict(
        rows=size,
        direct=baseline,
        quartiles={m: v.tolist() for m, v in quartiles.items()},
        results=summary,
        skipped_at_half_zero=skipped,
        reranked_half_cap_95=resampled,
        replicates=reps,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            {s: estimate(s) for s in ("popqa", "replication", "adaptive")},
            allow_nan=False,
            indent=2,
        )
    )
