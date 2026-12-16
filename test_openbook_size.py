"""Independent replay checks for the matched-size sensitivity analysis."""
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import openbook_size as size


class SizeTest(unittest.TestCase):
    def test_subset_design(self):
        first, second = np.arange(4912) * 2, 10000 + np.arange(499)
        a, b = size.draw(first, second, 37)
        self.assertEqual((len(a), len(b)), (3350, 358))
        for values, pool in ((a, first), (b, second)):
            self.assertTrue(np.all(np.diff(values) > 0))
            self.assertTrue(np.isin(values, pool).all())
        rng = np.random.default_rng([20261216, 2, 37])
        np.testing.assert_array_equal(a, sorted(rng.choice(first, 3350, replace=False)))
        np.testing.assert_array_equal(b, sorted(rng.choice(second, 358, replace=False)))
        self.assertFalse(np.array_equal(size.draw(first, second, 38)[0], a))

    def test_replay(self):
        with size.ob.DATA.open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        report = size.replay(size.MASKS)
        with np.load(size.MASKS, allow_pickle=False) as file:
            masks = file["mask"]
        self.assertEqual(masks.shape, (400, 3, 2, 500))
        self.assertEqual(hashlib.sha256(masks.tobytes()).hexdigest(),
                         "8b657fb22ef4aaac2b3cad7f70bec1a56213d7e58e1db89f324e7cc1e68e7ef0")
        for index, retriever in enumerate(("bm25", "dense", "hybrid")):
            direct = sum(int(r["direct"]) for r in rows)
            gain = np.array([int(r[retriever]) - int(r["direct"]) for r in rows], dtype=int)
            four, three = (direct + masks[:, index] @ gain).T
            for name, v in (("four", four), ("three", three), ("net", four - three)):
                result = report[retriever][name]
                self.assertAlmostEqual(result["mean"], sum(v) / 400)
                self.assertEqual(result["at_or_below"], sum(v <= result["fact_filtered"]))
                np.testing.assert_allclose(result["central"], np.quantile(v, [.025, .975]))

    def test_corrupt_record(self):
        with np.load(size.MASKS, allow_pickle=False) as file:
            saved = dict(file)
        for key, error in (("heads", "scheme order"), ("tie", "row alignment"),
                           ("retrievers", "retriever order"), ("mask", "quota")):
            with self.subTest(key=key), TemporaryDirectory() as td:
                path = Path(td) / "wrong.npz"
                bad = np.zeros_like(saved[key]) if key == "mask" else saved[key][::-1]
                np.savez(path, **{**saved, key: bad})
                with self.assertRaisesRegex(ValueError, error):
                    size.replay(path)


if __name__ == "__main__":
    unittest.main()
