from importlib.util import find_spec
import unittest

import numpy as np

import latent as l


@unittest.skipUnless(find_spec("scipy"), "objective needs SciPy")
class LatentObjectiveTest(unittest.TestCase):
    def test_gradient(self):
        self.assertLess(l.gradient_error(), 1e-8)

    def test_grouped_loss_and_translation(self):
        x = np.array([[-1.], [0.], [1.]])
        u = np.array([-1, 0, 1])
        w = np.array([[.002, .001, -.003, .01], [1., -2., 0., -3.]])
        p = np.exp(x @ w[:-1] + w[-1])
        p /= p.sum(axis=1, keepdims=True)
        expected = -np.log([p[0, 2], p[1, 0] + p[1, 3], p[2, 1]]).sum()
        expected += np.sum(w[0]**2) / (2*l.C)
        loss, grad = l.objective(w.ravel(), x, u)
        self.assertAlmostEqual(loss, expected / len(x))
        swapped = w[:, [3, 1, 2, 0]]
        swapped[-1] += 1000.
        other, other_grad = l.objective(swapped.ravel(), x, u)
        self.assertAlmostEqual(loss, other)
        np.testing.assert_allclose(grad.reshape(-1, 4)[:, [3, 1, 2, 0]], other_grad.reshape(-1, 4))

    def test_symmetric_logit_gradient(self):
        x = np.eye(3)
        u = np.array([0, 1, -1])
        w = np.zeros((4, 4))
        loss, grad = l.objective(w.ravel(), x, u)
        self.assertAlmostEqual(loss, (np.log(2) + 2*np.log(4))/3)
        np.testing.assert_array_equal(grad.reshape(-1, 4)[:, 0], grad.reshape(-1, 4)[:, 3])


class LatentReplayTest(unittest.TestCase):
    def test_choose(self):
        stats = np.zeros((l.NSTART, 6))
        with self.assertRaises(ValueError):
            l.choose(stats)
        stats[1:4, 0] = 1
        stats[1:4, 2] = [1., .51, .51-1e-13]
        self.assertEqual(l.choose(stats), 2)
        stats[3, 2] = .51-2e-12
        self.assertEqual(l.choose(stats), 3)

    def test_released_masks(self):
        with np.load(l.FILE, allow_pickle=False) as saved:
            expected = [[472, 473, 472, 471], [545, 543, 545, 543], [798, 793, 798, 794],
                        [901, 900, 901, 905], [1060, 1060, 1060, 1061]]
            for name, counts in zip(l.rs.MODELS, expected, strict=True):
                result = l.replay(name, saved)
                self.assertEqual(result["hits"], counts)
                self.assertEqual(result["wins"] - result["losses"], counts[3] - counts[2])
                self.assertEqual(result["asymmetric_vs_three"], [0]*6)
                self.assertEqual(result["symmetric_vs_tied"], 0)
                self.assertTrue(np.all(saved[name+"_stats"][:, 0] == 1))
                self.assertLess(result["max_share_asymmetric"], 7.838e-11)


if __name__ == "__main__":
    unittest.main()
