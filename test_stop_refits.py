"""Checks for the positive-score cap and its paired replay."""
import csv
import json
import unittest
from unittest.mock import patch

import numpy as np

import stop_refits as stop


class StopTests(unittest.TestCase):
    def test_signs_and_zero_boundary(self):
        scores = np.array([[1, 0, -1, -2, 1, -1, -2, -3],
                           [1, 0, -1, -2, 1, 2, -1, -2]])
        inputs = (None, None, np.arange(4), np.arange(2))
        with patch.object(stop.s, "inputs", return_value=inputs), \
             patch.object(stop.s, "published", return_value=dict(tie=np.arange(8), size=4)), \
             patch.object(stop.s, "test_draw", return_value=np.array([1, 1, 0, 0, 4, 6, 7, 7])), \
             patch.object(stop.s, "fit", return_value=(scores, [1, 1])):
            mask, bits, _ = stop.refit(None, "gpt", 0)
        positive = np.unpackbits(bits, axis=-1)
        np.testing.assert_array_equal(positive, [[1, 0, 0, 0, 1, 0, 0, 0],
                                                 [1, 0, 0, 0, 1, 1, 0, 0]])
        full = np.unpackbits(mask, axis=-1)
        self.assertEqual(full[0, 0, 1], 1)
        np.testing.assert_array_equal(full[1, 0], [0, 0, 1, 1, 1, 1, 0, 0])

    def test_missed_benefit_avoided_harm_and_unchanged(self):
        half = np.array([[True] * 4 + [False] * 4] * 2)
        signs = np.array([[0, 0, 0, 1, 0, 0, 0, 0], [1, 0, 1, 1, 1, 1, 1, 1]], dtype=bool)
        y = np.array([[0, 1, 1, 0, 0, 0, 0, 0], [1, 0, 1, 1, 0, 0, 0, 0]])
        actual = stop.counts(half, signs, y, 8)[:, 0]
        np.testing.assert_array_equal(actual, [[2, 1, 1, 3, 1, 1], [2, 1, 2, 1, 1, 0]])

    def test_invalid_packed_data(self):
        with self.assertRaisesRegex(ValueError, "packed signs"):
            stop.evaluate("gpt", np.zeros((2, 2, 375)), None, 2)
        with self.assertRaisesRegex(ValueError, "model list"):
            stop.summary({})

    def test_original_fits_agree_with_previous_cap_study(self):
        with (stop.s.DATA / "caps.json").open(encoding="utf8") as f:
            previous = json.load(f)
        with (stop.s.DATA / "stop_refits.json").open(encoding="utf8") as f:
            report = json.load(f)
        for study in ("adaptive", "popqa", "replication"):
            for row in previous[study]["results"]:
                if row["quota"] == 50 and row["price"] in (0, None):
                    original = report[study]["original"][row["scheme"]]
                    exact = row["price"] is None
                    self.assertEqual(original["direct_hits"], previous[study]["direct"])
                    self.assertEqual(original["exact_hits" if exact else "cap_hits"], row["hits"])
                    saved = 0 if exact else original["calls_saved"]
                    self.assertEqual(report[study]["half_quota"] - saved, row["calls"])

    def test_released_summaries_independently(self):
        with (stop.s.DATA / "stop_refits.json").open(encoding="utf8") as f:
            report = json.load(f)
        self.assertEqual(report["replicates"], 400)
        self.assertEqual(report["seed"], 20261215)
        with np.load(stop.s.DATA / "stop_refits.npz", allow_pickle=False) as signs, \
             np.load(stop.s.DATA / "stability.npz", allow_pickle=False) as full:
            studies = [("popqa", ["qwen2.5-3b"]), ("replication", ["smollm2-1.7b"]),
                       ("adaptive", ["flan_t5_xl", "flan_t5_xxl", "gpt"])]
            for study, names in studies:
                archive = study == "adaptive"
                size = 500 if archive else 3200
                metric = "em" if archive else "token"
                with (stop.s.DATA / (study + ".csv")).open(encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.DictReader(f))
                n = len(rows) // len(names)
                ix = np.empty((400, n), dtype=int)
                for rep in range(400):
                    rng = np.random.default_rng([20261215, int(archive), rep, 2])
                    offsets = np.arange(0, n, size)[:, None]
                    ix[rep] = (offsets + rng.integers(0, size, (n // size, size))).ravel()
                pooled = np.zeros((2, 2, 400, 3), dtype=int)
                for name in names:
                    records = [r for r in rows if r["model"] == name]
                    base, rag = [np.array([int(row[k + metric]) for row in records])
                                 for k in ("base_", "rag_")]
                    exact = np.unpackbits(full[name], axis=-1).astype(bool)
                    eligible = np.unpackbits(signs[name], axis=-1).astype(bool)
                    for j in range(2):
                        for k in range(2):
                            keep = eligible[:, k]
                            if j:
                                keep = keep[np.arange(400)[:, None], ix]
                                b, r = base[ix], rag[ix]
                            else:
                                b, r = base, rag
                            mask = exact[:, j, k]
                            capped = np.where(mask & keep, r, b)
                            pooled[j, k, :, 0] += n // 2 - (mask & keep).sum(axis=1)
                            pooled[j, k, :, 1] += (capped - np.where(mask, r, b)).sum(axis=1)
                            pooled[j, k, :, 2] += (capped - b).sum(axis=1)
                for j, panel in enumerate(("fixed", "joint")):
                    for k, coding in enumerate(("four", "three")):
                        record = report[study][panel][coding]
                        fields = ("calls_saved", "cap_minus_exact_hits", "cap_minus_direct_hits")
                        for field, values in zip(fields, pooled[j, k].T):
                            obs = record[field]
                            self.assertAlmostEqual(obs["mean"], values.mean())
                            np.testing.assert_allclose(obs["central95"], np.quantile(values, [.025, .975]))
                            for key, sign in (("negative", -1), ("zero", 0), ("positive", 1)):
                                self.assertEqual(obs[key], np.sum(np.sign(values) == sign))


if __name__ == "__main__":
    unittest.main()
