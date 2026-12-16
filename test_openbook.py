"""Check the fixed-allocation replay against direct, row-by-row calculations."""
import csv
import io
import random
import unittest

import numpy as np

import openbook as ob


def synthetic_rows():
    """Many ties, unequal group sizes, and distinct scores for each fit."""
    rng = random.Random(20261216)
    rows = []
    for i in range(500):
        tie = f"{499 - i:064x}"
        group = f"{i % 417:064x}"
        outcomes = [rng.randrange(2) for _ in range(5)]
        uncertainty = rng.randrange(4) / 4
        scores = [rng.randint(-2, 2) / 2 for _ in range(12)]
        rows.append([tie, group, *outcomes, uncertainty, *scores])
    return rows


def read(rows):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(ob.COLUMNS)
    writer.writerows(rows)
    stream.seek(0)
    return ob.read_scores(stream)


def chosen(rows, score):
    order = sorted(range(len(rows)), key=lambda i: (-rows[i][score], rows[i]["tie"]))
    return set(order[:250])


def hits(rows, actions, target):
    return [row[target] if i in actions else row["direct"] for i, row in enumerate(rows)]


class OpenBookTest(unittest.TestCase):
    def test_bad_rows(self):
        with self.assertRaises(ValueError):
            read(synthetic_rows()[:-1])
        for column, invalid in (("tie", "0"*64), ("group", "x"*64), ("direct", -1),
                                ("bm25", 2), ("uncertainty", .76),
                                ("disjoint_dense_3", float("nan")), ("stem_hybrid_4", 1.01)):
            with self.subTest(column=column):
                rows = synthetic_rows()
                rows[0][ob.COLUMNS.index(column)] = invalid
                with self.assertRaises(ValueError):
                    read(rows)

    def test_equal_scores_and_repeated_copies(self):
        ranks = ob.ranks(np.array([.2, .7, .7]), np.array([0, 2, 1]))
        np.testing.assert_array_equal(ranks, [2, 1, 0])
        pair = np.stack((ranks, ranks[::-1]))
        sample = np.array([[2, 0, 2, 0, 2]])
        np.testing.assert_array_equal(ob.rerank(pair, sample, 2),
                                      [[[1, 0, 1, 0, 0]], [[0, 1, 0, 1, 0]]])

    def test_point_estimates(self):
        raw = synthetic_rows()
        rows = [dict(zip(ob.COLUMNS, r)) for r in raw]
        results = ob.analyze(read(raw), draws=3)
        self.assertEqual(results["primary"], "stem_bm25")
        self.assertEqual(len(results["contrasts"]), 10)
        direct = sum(r["direct"] for r in rows)
        self.assertEqual(results["direct"], direct)
        low = chosen(rows, "uncertainty")
        for target in ("random", "bm25", "dense", "hybrid"):
            always = sum(r[target] for r in rows)
            self.assertEqual(results["baselines"][target], dict(
                always=always, uniform_expected=(direct + always)/2,
                low_confidence=sum(hits(rows, low, target)),
                helps=sum(r[target] > r["direct"] for r in rows),
                harms=sum(r[target] < r["direct"] for r in rows)))
        for rule in ("stem", "disjoint"):
            for source in ("bm25", "dense", "hybrid"):
                prefix = rule + "_" + source
                four = chosen(rows, prefix + "_4")
                three = chosen(rows, prefix + "_3")
                targets = ("bm25", "dense", "hybrid") if source == "bm25" else (source,)
                for target in targets:
                    name = prefix if source == target else prefix + "_to_" + target
                    a, b = hits(rows, four, target), hits(rows, three, target)
                    result = results["contrasts"][name]
                    net = sum(a) - sum(b)
                    expected = dict(four=sum(a), three=sum(b), net=net, delta_pp=net/5,
                                    disagree=len(four ^ three), four_only=len(four - three),
                                    three_only=len(three - four),
                                    wins=sum(x > y for x, y in zip(a, b)),
                                    losses=sum(x < y for x, y in zip(a, b)))
                    self.assertEqual({k: result[k] for k in expected}, expected, name)

    def test_paired_bootstraps(self):
        raw = synthetic_rows()
        data = read(raw)
        draws = 37
        result = ob.analyze(data, draws=draws, chunk=6)
        self.assertEqual(result, ob.analyze(data, draws=draws, chunk=17))
        rows = [dict(zip(ob.COLUMNS, r)) for r in raw]
        qrng = np.random.default_rng([20261216, 0])
        frng = np.random.default_rng([20261216, 1])
        q_draws = qrng.integers(500, size=(draws, 500))
        f_draws = frng.integers(417, size=(draws, 417))
        # Expand entire clusters explicitly, including all copies of repeated groups.
        for fit, target, suffix in (("stem_bm25", "bm25", ""),
                                    ("disjoint_bm25", "dense", "_to_dense")):
            def outcome(sample, head):
                return hits(sample, chosen(sample, fit + head), target)

            groups = [[] for _ in range(417)]
            for row, a, b in zip(rows, outcome(rows, "_4"), outcome(rows, "_3")):
                groups[int(row["group"], 16)].append(a - b)
            counts, rates = [], []
            for questions, facts in zip(q_draws, f_draws):
                sample = [rows[i] for i in questions]
                counts.append(sum(outcome(sample, "_4")) - sum(outcome(sample, "_3")))
                effects = [v for g in facts for v in groups[g]]
                rates.append(sum(effects)/len(effects))
            observed = result["contrasts"][fit + suffix]
            np.testing.assert_allclose(observed["question_count_95"],
                                       np.percentile(counts, [2.5, 97.5]))
            np.testing.assert_allclose(observed["fact_per_question_95"],
                                       np.percentile(rates, [2.5, 97.5]))


if __name__ == "__main__":
    unittest.main()
