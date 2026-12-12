"""Synthetic checks for exploratory, archive-only retrieval diagnostics."""

import unittest

import numpy as np

import diagnostics as diag
import replay


def make_cell(shift=0):
    base = np.array([0, 0, 0, 1, 1, 0, 1, 1])
    rag = np.array([1, 1, 0, 1, 0, 1, 1, 0])
    # The token column is deliberately inconsistent with the EM column.
    orders = {name: np.roll(np.arange(8), i + shift)
              for i, name in enumerate(("four", *diag.COMPARATORS))}
    return replay.Cell(orders, np.column_stack([base, rag]), np.column_stack([rag, base]))


def brute(cell, draw):
    """Expand all copies and calculate scores from the chosen binary answer."""
    k = len(draw) // 2
    base = cell.base[:, 0]
    rag = cell.rag[:, 0]
    utility = rag - base
    counts = {}
    for key, order in cell.orders.items():
        ranks = {uid: rank for rank, uid in enumerate(order)}
        chosen = sorted(draw, key=ranks.get)
        counts[key] = sum(rag[chosen[:k]]) + sum(base[chosen[k:]])
        if key == "four":
            selected = utility[chosen[:k]]
    expected = (sum(base[draw]) + sum(rag[draw])) / 2
    extra = sum(selected == 1) - sum(utility[draw] == 1) / 2
    avoided = sum(utility[draw] == -1) / 2 - sum(selected == -1)
    return np.asarray([counts["four"] - expected, extra, avoided,
                       *(counts["four"] - counts[other] for other in diag.COMPARATORS),
                       *(counts["three"] - counts[other] for other in diag.THREE_COMPARATORS)])


class DiagnosticTests(unittest.TestCase):
    def test_duplicated_cutoffs_and_changing_prevalence(self):
        cell = make_cell()
        draws = np.array([np.arange(8), [1, 1, 2, 2, 2, 3, 7, 7], [4] * 8,
                          [1] * 8, [0, 1, 3, 4, 4, 4, 6, 7]])
        counts = np.array([np.bincount(draw, minlength=8) for draw in draws])
        observed = diag.contrast_counts(cell, counts)
        expected = np.array([brute(cell, draw) for draw in draws])
        np.testing.assert_array_equal(observed, expected)
        np.testing.assert_array_equal(observed[2:4], np.zeros((2, len(diag.NAMES))))

    def test_shared_draws_and_percentiles(self):
        cells = {(ds, model): make_cell(i + 2 * j)
                 for i, ds in enumerate(("task_a", "task_b"))
                 for j, model in enumerate(("one", "two", "three"))}
        iterations = 153
        result = diag.analyze(cells, iterations)
        rng = np.random.Generator(np.random.PCG64(20261213))
        draws = {d: rng.integers(8, size=(iterations, 8), dtype=np.int64)
                 for d in ("task_a", "task_b")}
        reference = {
            key: np.vstack([brute(cell, draw) for draw in draws[key[0]]])
            for key, cell in cells.items()
        }
        for group, report in [*result["models"].items(), ("macro", result["macro"])]:
            keys = [k for k in cells if group == "macro" or k[1] == group]
            n = 8 * len(keys)
            points = sum(brute(cells[k], np.arange(8)) for k in keys) * 100 / n
            values = sum(reference[k] for k in keys) * 100 / n
            self.assertEqual(report["n"], n)
            self.assertEqual(report["selected"], n // 2)
            self.assertEqual(report["opportunities"]["benefits"], 3 * len(keys))
            self.assertEqual(report["opportunities"]["harms"], 2 * len(keys))
            for col, name in enumerate(diag.NAMES):
                row = report["contrasts"][name]
                self.assertEqual(row["delta_pp"], points[col])
                np.testing.assert_allclose(row["interval"],
                                           np.percentile(values[:, col], [2.5, 97.5]))

    def test_reject_non_multisets(self):
        for weights in (np.ones((1, 8)), np.zeros((1, 8), int), np.array([[1, 7]]),
                        np.array([[-1, 3, 1, 1, 1, 1, 1, 1]])):
            with self.assertRaisesRegex(ValueError, "complete question counts"):
                diag.contrast_counts(make_cell(), weights)


if __name__ == "__main__":
    unittest.main()
