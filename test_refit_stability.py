"""Paired refit invariants and independent checks of the released summaries."""
import csv
from importlib.util import find_spec
import json
import unittest
from unittest.mock import patch

import numpy as np

import refit_stability as s


class StabilityTests(unittest.TestCase):
    def test_released_results(self):
        with (s.DATA / "stability.json").open(encoding="utf8") as stream:
            result = json.load(stream)
        self.assertEqual(result["replicates"], 400)
        self.assertEqual(result["seed"], 20261215)
        with np.load(s.DATA / "stability.npz", allow_pickle=False) as source:
            models = [("popqa", ["qwen2.5-3b"]), ("replication", ["smollm2-1.7b"]),
                      ("adaptive", ["flan_t5_xl", "flan_t5_xxl", "gpt"])]
            self.assertEqual(source["temperatures"].shape, (400, 5, 2))
            for study, names in models:
                with (s.DATA / (study + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
                    records = list(csv.DictReader(stream))
                archive = study == "adaptive"
                metric = "em" if archive else "token"
                size = 500 if archive else 3200
                gains, masks = [], []
                for name in names:
                    gains.append([int(row["rag_" + metric]) - int(row["base_" + metric])
                                  for row in records if row["model"] == name])
                    masks.append(np.unpackbits(source[name], axis=-1).astype(np.int8))
                chosen = np.array(masks)
                n = len(records)
                self.assertTrue(np.all(chosen.reshape(-1, size).sum(axis=1) == size // 2))
                for panel, key in enumerate(("fixed", "joint")):
                    contrast = chosen[:, :, panel, 0] - chosen[:, :, panel, 1]
                    per_draw = []
                    for i in range(400):
                        gain = np.array(gains)
                        if panel:
                            rng = np.random.default_rng([20261215, int(archive), i, 2])
                            slots = rng.integers(0, size, (gain.shape[1] // size, size))
                            offsets = np.arange(0, gain.shape[1], size).reshape(-1, 1)
                            gain = gain[:, (slots + offsets).ravel()]
                        per_draw.append((contrast[:, i] * gain).sum() * 100 / n)
                    row = result[study][key]
                    self.assertAlmostEqual(row["delta_pp"]["mean"], np.mean(per_draw))
                    np.testing.assert_allclose(row["delta_pp"]["central95"],
                                               np.quantile(per_draw, [.025, .975]))
                    self.assertAlmostEqual(row["scheme_turnover_pct"]["mean"],
                                           100 * np.mean(np.abs(contrast)))
                for j, label in enumerate(("four", "three")):
                    switched = chosen[:, ::2, 0, j] != chosen[:, 1::2, 0, j]
                    self.assertAlmostEqual(result[study]["refit_turnover_pct"][label]["mean"],
                                           100 * np.mean(switched))

    def test_resample_within_noncontiguous_strata(self):
        groups = np.tile(["a", "b", "a", "c"], 50)
        for names in (s.ARCHIVE, tuple(s.POPS)):
            first = s.draw(groups, s.generator(names[0], 12, 0))
            np.testing.assert_array_equal(groups[first], groups)
            self.assertLess(len(set(first)), len(groups))
            for name in names[1:]:
                np.testing.assert_array_equal(first, s.draw(groups, s.generator(name, 12, 0)))
            for rep, stage in ((12, 1), (13, 0)):
                self.assertFalse(np.array_equal(first, s.draw(groups, s.generator(names[0], rep, stage))))

    def test_quota_per_cell_including_duplicates(self):
        scores = np.array([[9, 9, 9, 9, -4, -2, -3, -1], [3, 4, 4, 4, 2, 1, 1, 0]])
        tie = np.array([3, 1, 1, 0, 7, 6, 5, 4])
        masks = s.select(scores, tie, 4)
        # The earlier of two identical copies wins the last place in the first cell.
        np.testing.assert_array_equal(masks, [[0, 1, 0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 1, 0, 1, 0]])
        with self.assertRaisesRegex(ValueError, "rank inputs"):
            s.select(scores, tie, 3)
        with self.assertRaisesRegex(ValueError, "rank inputs"):
            s.select(np.full_like(scores, np.nan, dtype=float), tie, 4)

    def test_paired_contrast_and_two_turnover_definitions(self):
        selected = np.array([1]*4 + [0]*4)
        opposite = 1 - selected
        bits = np.packbits(np.array([[[selected, selected], [selected, opposite]],
                                     [[opposite, selected], [opposite, selected]]]), axis=-1)
        pub = dict(size=8, ids=np.arange(8), y=np.stack([opposite, selected]))
        with patch.object(s, "published", return_value=pub), \
             patch.object(s, "test_draw", return_value=np.arange(7, -1, -1)):
            result = s.summarize_group(("sample",), {"sample": bits}, 2)
            self.assertEqual(result["fixed"]["delta_pp"]["mean"], -50)
            self.assertEqual(result["joint"]["delta_pp"]["mean"], 0)
            self.assertEqual(result["joint"]["positive"], 1)
            self.assertEqual(result["joint"]["negative"], 1)
            self.assertEqual(result["fixed"]["zero"], 1)
            self.assertEqual(result["fixed"]["scheme_turnover_pct"]["mean"], 50)
            self.assertEqual(result["refit_turnover_pct"]["four"]["mean"], 100)
            self.assertEqual(result["refit_turnover_pct"]["three"]["mean"], 0)
            with self.assertRaisesRegex(ValueError, "quota"):
                s.unpack("sample", np.zeros_like(bits), 2)
            with self.assertRaisesRegex(ValueError, "packed mask"):
                s.unpack("sample", bits.astype(float), 2)

    @unittest.skipUnless(find_spec("sklearn"), "optional refit dependencies")
    def test_duplicate_counts_and_literal_copies(self):
        from threadpoolctl import threadpool_limits

        rng = np.random.default_rng(21)
        x = rng.normal(size=(64, 5))
        y = np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (12, 1))
        tr = np.r_[np.arange(32), rng.integers(0, 32, 20)]
        ca = np.array([32, 32, 32, 33, 34, 34, 35])
        ix = np.r_[tr, ca]
        with threadpool_limits(limits=1):
            scored, t = s.fit(x, y, tr, ca)
            copied, tt = s.fit(np.vstack([x[ix], x[48:]]), y[ix],
                               np.arange(len(tr)), np.arange(len(tr), len(ix)))
        np.testing.assert_allclose(scored, copied, atol=1e-7)
        np.testing.assert_allclose(t, tt, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
