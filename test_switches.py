"""Synthetic checks of the three action patterns and the slope penalty identity."""

from itertools import product
import unittest

import numpy as np

import replay
import switches


def example():
    # All binary triples in F, T, C order. Each column selects four rows.
    triples = np.array(list(product([0, 1], repeat=3)))
    orders = {policy: np.argsort(-selected, kind="stable")
              for policy, selected in zip(switches.POLICIES, triples.T, strict=True)}
    utility = np.array([1, 1, -1, 1, 1, 0, -1, -1])
    base, rag = (utility < 0).astype(int), (utility > 0).astype(int)
    return replay.Cell(orders, np.column_stack((base, rag)), np.column_stack((rag, base)))


class SwitchTests(unittest.TestCase):
    def test_all_eight_triples(self):
        report = switches.summarize(example())
        self.assertEqual(report["nonzero"], 7)
        self.assertEqual(report["categories"], {
            "agree": dict(n=2, nonzero=2),
            "four": dict(n=2, nonzero=2, wins=1, losses=1, net=0),
            "tangent": dict(n=2, nonzero=1, wins=0, losses=1, net=-1),
            "three": dict(n=2, nonzero=2, wins=2, losses=0, net=2),
        })
        self.assertEqual(report["pairs"], {
            "four_minus_tangent": dict(disagree=4, nonzero=3, wins=2, losses=1, net=1),
            "four_minus_three": dict(disagree=4, nonzero=4, wins=1, losses=3, net=-2),
            "tangent_minus_three": dict(disagree=4, nonzero=3, wins=0, losses=3, net=-3),
        })

    def test_unanimity_and_aggregation(self):
        c = example()
        reversed_cell = replay.Cell(c.orders, c.rag, c.base)
        same = replay.Cell(dict.fromkeys(switches.POLICIES, c.orders["four"]), c.base, c.rag)
        result = switches.analyze({("a", "x"): c, ("a", "y"): same,
                                   ("b", "x"): reversed_cell, ("b", "y"): same})
        self.assertEqual(result["cells"]["a"]["y"]["categories"]["agree"]["n"], 8)
        self.assertEqual(result["models"]["y"]["pairs"]["four_minus_three"]["disagree"], 0)
        total = result["total"]
        self.assertEqual(total["n"], 32)
        self.assertEqual(total["categories"]["agree"]["n"], 20)
        for pair in total["pairs"].values():
            self.assertEqual(pair["net"], 0)
            self.assertEqual(pair["disagree"], 8)

    def test_centered_slope_penalty(self):
        def penalty(*rows):
            slopes = np.stack(rows)
            return np.sum((slopes - slopes.mean(axis=0)) ** 2)

        rng = np.random.default_rng(17)
        for dim in (1, 9, 384):
            a, b, c, d = rng.standard_normal((4, dim))
            difference = penalty(a, b, c + d / 2, c - d / 2) - penalty(a, b, c)
            expected = np.sum((a + b - 2 * c) ** 2) / 12 + np.sum(d ** 2) / 2
            self.assertAlmostEqual(difference, expected, places=10)
            mid = (a + b) / 2
            self.assertAlmostEqual(penalty(a, b, mid, mid), penalty(a, b, mid), places=10)


if __name__ == "__main__":
    unittest.main()
