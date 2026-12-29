"""Synthetic fixtures only. No trajectories or model parameters required."""
import json
import unittest
import numpy as np
from metrics05 import episode_mean, errors, paired


class MetricsTests(unittest.TestCase):
    def test_horizon_order_units_arms_and_chunk_boundary(self):
        y = np.zeros((4097, 56), np.float32)
        pred = y.copy()
        p = pred[-1].reshape(4, 2, 7)
        p[:, 0, :2] = [.003, -.004]
        p[:, 1, 0] = .001
        p[:, 1, 6] = [-1, 2, 3, -4]
        p[:, 1, 3] = np.radians([10., 20., 30., 40.])
        out = errors(pred, y)
        self.assertEqual(out.shape, (4097, 4, 3))
        self.assertEqual(out.dtype, np.float64)
        self.assertTrue(np.all(out[:-1] == 0))
        np.testing.assert_allclose(out[-1], [[5., 10.*i, i] for i in range(1, 5)], rtol=1e-6)

    def test_short_arc_wrap_and_noncommuting_axes(self):
        p = np.zeros((4, 2, 7))
        t = p.copy()
        p[:, 0, 3] = np.radians([179., 180., 90., 1e-8])
        t[:2, 0, 3] = np.radians([-179., -180.])
        t[2, 0, 4] = np.pi/2  # orthogonal quarter turns are 120 degrees apart
        a, b = p.reshape(1, 56), t.reshape(1, 56)
        np.testing.assert_allclose(errors(a, b)[0, :, 1], [2., 0., 120., 1e-8], atol=1e-12)
        np.testing.assert_allclose(errors(a, b), errors(b, a))
        self.assertTrue(np.all(errors(a, a) == 0))

    def test_episode_weights_and_shape(self):
        x = np.array([1., 3., 5., 11.])
        np.testing.assert_equal(episode_mean(x, [3, 1]), [3., 11.])
        y = np.tile(x[:, None, None], (1, 4, 3)).astype(np.float32)
        m = episode_mean(y, np.array([3, 1], dtype=np.uint32))
        self.assertEqual(m.dtype, np.float64)
        self.assertEqual(m.shape, (2, 4, 3))
        np.testing.assert_equal(m.mean(0), np.full((4, 3), 7.))

    def test_paired_effects_ties_and_intervals(self):
        rng = np.random.default_rng(3)
        b = rng.uniform(10., 20., (3, 157, 4))
        a = b + rng.uniform(-1., 1., b.shape)
        a[:, :, 0] = b[:, :, 0]
        a[:, :, 1] -= 2.
        result = paired(a, b, seed=7, reps=257)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result, paired(a, b, seed=7, reps=257))
        self.assertEqual(result["win_pct"][:2], [0., 100.])
        self.assertEqual(result["ci"][0], [0., 0.])
        # Direct, unchunked per-seed draws as an independent reference.
        ix = np.random.default_rng(7).integers(157, size=(257, 157))
        draws = (a[:, ix] - b[:, ix]).mean(axis=(0, 2))
        np.testing.assert_allclose(result["ci"], np.percentile(draws, [2.5, 97.5], axis=0).T)
        np.testing.assert_allclose(result["seeds"], (a-b).mean(1))
        np.testing.assert_allclose(result["mean"], (a-b).mean((0, 1)))

    def test_invalid_inputs(self):
        p = np.zeros((1, 56))
        for bad in (p[0], p[:, :14], p[:0], p.astype(complex), p+np.nan):
            with self.assertRaises(ValueError):
                errors(p, bad)
        for sizes in ([1, 0], [1.], [], [1, 2], [[1]], [True]):
            with self.assertRaises(ValueError):
                episode_mean(p, sizes)
        scores = np.ones((3, 10, 4))
        for bad in (scores[:2], scores[:, :0], scores[:, :, :2], scores+np.inf, -scores):
            with self.assertRaises(ValueError):
                paired(scores, bad)
        for opts in (dict(seed=False), dict(seed=-1), dict(reps=0), dict(reps=1.2)):
            with self.assertRaises(ValueError):
                paired(scores, scores, **opts)


if __name__ == "__main__":
    unittest.main()
