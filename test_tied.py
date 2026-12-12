"""Synthetic tests for the exploratory symmetric fit and loss."""

import importlib.util
import unittest

import numpy as np

import replay
import switches
import tied


class TiedTests(unittest.TestCase):
    def test_units_and_class_order(self):
        rows, labels, weights = tied.targets([1, 0, -1, 0])
        mass = np.zeros((4, 4))
        np.add.at(mass, (rows, labels), weights)
        np.testing.assert_array_equal(mass, [[0, 1, 0, 0], [.5, 0, 0, .5],
                                             [0, 0, 1, 0], [.5, 0, 0, .5]])
        with self.assertRaises(ValueError):
            tied.targets([0, 1, -1, 2])

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "needs scikit-learn")
    def test_tied_optimum_satisfies_grouped_objective(self):
        # Parameterize the three grouped logits by two slopes relative to neutral.
        # The half-penalty is .5 * (||a||^2 + ||b||^2 - ||a+b||^2/4).
        from scipy.special import softmax

        rng = np.random.default_rng(98)
        x = rng.standard_normal((70, 6))
        u = rng.choice([-1, 0, 1], size=70)
        model = tied.fit(x, u)
        slopes = model.coef_[1:3] - model.coef_[0]
        intercepts = model.intercept_[1:3] - model.intercept_[0] - np.log(2.)
        p = softmax(np.column_stack((np.zeros(len(x)), x @ slopes.T + intercepts)), axis=1)
        np.testing.assert_allclose(p[:, 1:], model.predict_proba(x)[:, 1:3], atol=1e-10)
        residual = p[:, 1:] - np.column_stack((u == 1, u == -1))
        grad = residual.T @ x + (slopes - slopes.sum(axis=0) / 4) / model.C
        np.testing.assert_allclose(grad / len(x), 0, atol=1e-6)
        np.testing.assert_allclose(residual.mean(axis=0), 0, atol=1e-6)

    def test_alternative_policy_names(self):
        orders = dict(zip(tied.POLICIES, map(np.array, [[0, 1], [1, 0], [0, 1]]), strict=True))
        cell = replay.Cell(orders, np.array([[0], [1]]), np.array([[1], [0]]))
        report = switches.summarize(cell, tied.POLICIES)
        self.assertEqual(report["pairs"]["uncalibrated_four_minus_tied"]["net"], 2)
        self.assertEqual(report["pairs"]["tied_minus_uncalibrated_three"]["net"], -2)
        with self.assertRaises(ValueError):
            switches.summarize(cell, ("tied",) * 3)


if __name__ == "__main__":
    unittest.main()
