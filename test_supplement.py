"""Synthetic checks for the two supplementary reports."""

import unittest
from unittest.mock import patch

import numpy as np

import supplement


class SupplementTests(unittest.TestCase):
    def test_candidates(self):
        rows = [dict(id=str(i), raw_correct=".5", raw_incorrect=".5",
                     contextual_correct="1", contextual_incorrect=".2") for i in range(400)]
        development = [dict(id=str(i), dataset="halueval") for i in range(400)]
        with patch.object(supplement, "read_rows", side_effect=[rows, development]):
            result = supplement.candidates(supplement.DATA)
        self.assertEqual(result["raw"]["auroc"], .5)
        self.assertEqual(result["raw"]["false_positive"], 400)
        self.assertEqual(result["contextual"]["auroc"], 1)
        rows[0]["raw_correct"] = "nan"
        with patch.object(supplement, "read_rows", side_effect=[rows, development]):
            with self.assertRaises(ValueError):
                supplement.candidates(supplement.DATA)

    def test_both_branches(self):
        base, rag = np.array([3, 1]), np.array([7, 96])
        masks = dict(always=np.array([True, True]), half=np.array([True, False]))
        result = supplement.totals(base, rag, masks)
        self.assertEqual(result["rag_tokens"], 103)
        self.assertEqual(result["policies"]["always"]["routed_tokens"], 107)
        self.assertEqual(result["policies"]["half"]["routed_tokens"], 11)
        with self.assertRaises(ValueError):
            supplement.totals(base, rag + 1, masks)
        with self.assertRaises(ValueError):
            supplement.totals(base, rag, {"invalid": base})


if __name__ == "__main__":
    unittest.main()
