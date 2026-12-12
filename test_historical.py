"""Synthetic regression checks for threshold selection and historical intervals."""

import hashlib
import unittest
from unittest.mock import Mock

import numpy as np

import historical as hist


def example() -> dict[str, hist.Stratum]:
    """Two unequal groups, with two optimal thresholds and distinct baselines."""
    return {
        "TruthfulQA": hist.Stratum(
            np.array([0.8, 0.4]), np.array([1, -1]), np.array([True, False])
        ),
        "HaluEval": hist.Stratum(
            np.array([0.7, 0.6, 0.5, 0.3]),
            np.array([1, 0, -1, 1]),
            np.array([True, False, False, False]),
        ),
    }


class HistoricalTests(unittest.TestCase):
    def test_inclusive_cutoff_prefers_fewer_calls(self) -> None:
        selection = hist.select_threshold(example())
        self.assertEqual(selection["candidates"], 7)
        self.assertEqual(selection["threshold"], 0.7)
        self.assertEqual(selection["maximizing_counts"], [2, 3])
        self.assertEqual(selection["retrieved"], 2)

    def test_tied_scores_stay_together_and_no_calls_are_possible(self) -> None:
        group = hist.Stratum(np.ones(3), np.zeros(3), np.zeros(3, dtype=bool))
        selected = hist.select_threshold({"a": group, "b": group})
        self.assertEqual(selected["candidates"], 2)
        self.assertEqual(selected["maximizing_counts"], [0, 6])
        self.assertEqual(selected["threshold"], np.nextafter(1.0, np.inf))

    def test_reject_changed_mask_or_file(self) -> None:
        groups = example()
        groups["TruthfulQA"].transport[0] = False
        with self.assertRaisesRegex(ValueError, "transport mask"):
            hist.analyze(groups, 2)
        source = Mock()
        source.read_bytes.return_value = b"changed\n"
        with self.assertRaisesRegex(ValueError, "original order"):
            hist.read_development(source)

    def test_reference_indices(self) -> None:
        self.assertEqual(hist.REPLICATES, 10_000)
        self.assertEqual(hist.SIZES, {"TruthfulQA": 100, "HaluEval": 400})
        first = hist.draw_indices("TruthfulQA", 100, 0)
        last = hist.draw_indices("HaluEval", 400, 9999)
        np.testing.assert_array_equal(first[:5], [51, 57, 47, 55, 52])
        np.testing.assert_array_equal(last[-5:], [199, 348, 375, 253, 177])

    def test_fixed_actions_and_shared_draws(self) -> None:
        # Direct and retrieval outcomes in the same order as example().
        answers = {
            "TruthfulQA": [(0, 1), (1, 0)],
            "HaluEval": [(0, 1), (0, 0), (1, 0), (0, 1)],
        }
        report = hist.analyze(example(), 63)
        by_group = {}
        for name, rows in answers.items():
            size = len(rows)
            samples = []
            for i in range(63):
                difference = np.zeros(2)
                for j in range(size):
                    message = f"retrieval-utility-bootstrap-v1|{name}|{i}|{j}".encode()
                    index = int(hashlib.sha256(message).hexdigest(), 16) % size
                    direct, retrieval = rows[index]
                    # The first question in each group retrieves on every copy.
                    observed = retrieval if index == 0 else direct
                    difference += [observed - direct, observed - retrieval]
                samples.append(100 * difference / size)
            by_group[name] = np.array(samples)
        macro = (by_group["TruthfulQA"] + by_group["HaluEval"]) / 2
        for i, key in enumerate(("gate_minus_direct", "gate_minus_always")):
            self.assertAlmostEqual(report["macro"][key]["delta_pp"], (37.5, 25.0)[i])
            for name, data in {**by_group, "macro": macro}.items():
                result = (
                    report["macro"] if name == "macro" else report["per_dataset"][name]
                )
                self.assertAlmostEqual(
                    result[key]["bootstrap_mean_pp"], data[:, i].mean()
                )
                np.testing.assert_allclose(
                    result[key]["interval_pp"], np.percentile(data[:, i], [2.5, 97.5])
                )


if __name__ == "__main__":
    unittest.main()
