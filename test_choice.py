"""Regression checks for exploratory analyses. Fit tests use REFIT.md dependencies."""

import json
from importlib.util import find_spec
import unittest
import numpy as np
import assessments
import caps


def load(name):
    return json.loads((caps.DATA / (name + ".json")).read_text(encoding="utf8"))


class FollowupTests(unittest.TestCase):
    def test_partial_copies(self):
        rng = np.random.default_rng(19)
        for n in (4, 12, 48):
            gains = rng.integers(-1, 2, n)
            ranks = rng.permutation(n)
            counts = rng.multinomial(n, np.ones(n) / n, size=16)
            for eligible in (0, n // 3, n):
                replay = caps.rescored(counts, ranks, gains, n // 2, eligible)
                for c, row in zip(counts, replay):
                    taken = np.repeat(ranks, c[ranks])[: n // 2]
                    valid = taken[np.isin(taken, ranks[:eligible])]
                    self.assertEqual(
                        row.tolist(),
                        [gains[taken].sum(), gains[valid].sum(), len(valid)],
                    )

    def test_budget_records(self):
        for name, saved in load("caps").items():
            result = caps.estimate(name, 8)
            for key in (
                "rows",
                "direct",
                "quartiles",
                "results",
                "skipped_at_half_zero",
            ):
                self.assertEqual(result[key], saved[key])
            for scheme in ("three", "four"):
                cells = [
                    r for r in result["skipped_at_half_zero"] if r["scheme"] == scheme
                ]
                budget = {
                    r["price"]: r
                    for r in result["results"]
                    if r["scheme"] == scheme and r["quota"] == 50
                }
                self.assertEqual(
                    sum(r["calls_saved"] for r in cells),
                    budget[None]["calls"] - budget[0]["calls"],
                )
                self.assertEqual(
                    sum(r["harms_avoided"] - r["missed_benefits"] for r in cells),
                    budget[0]["hits"] - budget[None]["hits"],
                )
            for r in result["results"]:
                self.assertLessEqual(100 * r["calls"], r["quota"] * result["rows"])
                self.assertAlmostEqual(
                    r["net_hits"], r["hits"] - (r["price"] or 0) * r["calls"]
                )

    def test_matched_budget(self):
        from itertools import combinations
        from unittest.mock import patch

        example = [
            dict(id=str(i), tie=str(i), base_token=int(u < 0), rag_token=int(u > 0),
                 score_four=2 - i, score_three=1 - i)
            for i, u in enumerate([1, -1, -1, 0, 0, 0, 0, 0])
        ]
        with patch.object(caps, "read_cells", return_value={("test", "x"): example}):
            cells = caps.estimate("test", 16)["skipped_at_half_zero"]
        self.assertEqual(len(cells), 2)
        for cell, k in zip(cells, (2, 1)):
            gains = [sum(s) for s in combinations([1, -1, -1, 0], k)]
            self.assertEqual(cell["expected_random_subset_minus_draft"], np.mean(gains))
            self.assertEqual(cell["cap_minus_expected_subset"], (k == 1) - np.mean(gains))

    def test_assessment_replay(self):
        out = assessments.analyze()
        self.assertEqual(out, load("assessments"))
        for dataset, expected in zip(
            ("popqa", "replication", "adaptive"), [[2, 2], [3, 4], [-17, 7]]
        ):
            self.assertEqual(out[dataset]["equal_text_bounds"], expected)
        self.assertEqual(assessments.bounds("0", "1"), (0, 1))
        self.assertEqual(assessments.bounds("?", "?"), (0, 1))
        with self.assertRaises(ValueError):
            assessments.bounds("1", "-")

    def test_validation_choices(self):
        rows = load("choice")
        self.assertEqual(len(rows), 90)
        for row in rows:
            if not row["split"]:
                continue
            gains = np.array(row["validation_gain"])
            selected = gains[:, -1].argmax()
            self.assertEqual(3 + selected, row["chosen"])
            self.assertEqual(row["selected_hits"], row["fixed"][selected])
            self.assertEqual(row["calls"], (50 * gains.argmax(axis=1)).tolist())

    def test_simulation_records(self):
        rows = load("mechanism")
        self.assertEqual(len(rows), 16)
        for row in rows:
            self.assertAlmostEqual(
                row["regret3_pp"] - row["regret4_pp"], row["mean_pp"]
            )
            self.assertLessEqual(row["positive"] + row["negative"], 200)

    @unittest.skipUnless(
        find_spec("sklearn") and find_spec("scipy"), "Requires fit dependencies"
    )
    def test_logic(self):
        import choice, mechanism

        selected, use, _ = choice.pick(np.ones((2, 50)), np.arange(50), np.zeros(50))
        self.assertEqual(selected, 0)
        self.assertEqual(use.tolist(), [0, 0])
        x = np.array([[1.0, 0.0], [1.0, -1.0], [1.0, 1.0], [1.0, 0.0]])
        p = mechanism.distribution(x, 4)
        u = p[:, 1] - p[:, 2]
        self.assertGreater(u[0], u[1])
        self.assertAlmostEqual(u[1], u[2])
        self.assertAlmostEqual(mechanism.value(u, u), 50 * u[0])


if __name__ == "__main__":
    unittest.main()
