"""Synthetic PopQA cells with changing prevalence and repeated cutoff rows."""

import unittest

import numpy as np

import replay
import transfer_diagnostics as diag


def example(controls=True):
    base = np.array([0, 1, 1, 0, 0, 0, 0, 1])
    rag = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    orders = dict(four=np.arange(8), three=np.arange(7, -1, -1))
    if controls:
        orders["error"] = np.roll(np.arange(8), 3)
    return replay.Cell(orders, np.column_stack([base, rag, base]),
                       np.column_stack([rag, base, base]), np.ones(8, bool))


def brute(cell, draw):
    # Expand every copy, rank them explicitly and score the chosen answer.
    b, r = cell.base[draw, 0], cell.rag[draw, 0]
    scores = {}
    result = {}
    for name, order in cell.orders.items():
        ranks = np.argsort(order)[draw]
        chosen = np.argsort(ranks)[:len(draw) // 2]
        answers = b.copy()
        answers[chosen] = r[chosen]
        scores[name] = answers.sum()
        if name in ("four", "three"):
            result[f"{name}_versus_uniform"] = answers.sum() - (r.sum() + b.sum()) / 2
            result[f"{name}_extra_benefits"] = sum(answers > b) - sum(r > b) / 2
            result[f"{name}_avoided_harms"] = sum(r < b) / 2 - sum(answers < b)
    scores.update(direct=b.sum(), always=r.sum())
    for key in scores.keys() - {"four"}:
        result[f"four_versus_{key}"] = scores["four"] - scores[key]
    return result


class TransferTests(unittest.TestCase):
    def test_shared_draws_and_decomposition(self):
        for study in ("popqa", "replication"):
            cell = example(study == "popqa")
            report = diag.analyze({("popqa", "model"): cell}, study, iterations=139)
            rng = np.random.Generator(np.random.PCG64(20261212))
            draws = rng.integers(8, size=(139, 8), dtype=np.int64)
            samples = [brute(cell, draw) for draw in draws]
            point = brute(cell, np.arange(8))
            self.assertEqual(set(report["contrasts"]), set(point))
            self.assertEqual(report["four_minus_three_replicates_verified"], len(draws))
            for key, row in report["contrasts"].items():
                expected = np.array([s[key] for s in samples]) * 100 / 8
                self.assertEqual(row["delta_pp"], point[key] * 100 / 8)
                np.testing.assert_allclose(row["interval"], np.percentile(expected, [2.5, 97.5]))

    def test_invalid_counts(self):
        for weights in (np.zeros((1, 8), int), np.array([[1, 7]]), np.ones((1, 8)),
                        np.array([[-1, 3, 1, 1, 1, 1, 1, 1]])):
            with self.assertRaisesRegex(ValueError, "complete question counts"):
                diag.contrasts(example(), 0, weights)


if __name__ == "__main__":
    unittest.main()
