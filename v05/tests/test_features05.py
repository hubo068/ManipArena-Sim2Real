"""Synthetic alignment, causality and horizon tests."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from features04 import build as v04
from features05 import HORIZONS, build, velocity


class FeaturesTest(unittest.TestCase):
    def test_v04_overlap(self):
        s = np.random.default_rng(82).normal(size=(67, 28))
        s.flags.writeable = False
        for domain in ("new", "real"):
            z, old = build(s, domain), v04(s, domain)
            self.assertEqual(set(z), {"x", "start", "y"})
            for k, width in (("x", 52), ("start", 2), ("y", 56)):
                self.assertEqual(z[k].shape, (45, width))
                self.assertEqual(z[k].dtype, np.float32)
            assert_array_equal(z["x"], old["aligned"][:45])
            assert_array_equal(z["y"][:, :28], old["y"][:45])
            assert_array_equal(z["start"], np.tile(s[0, [6, 13]].astype("f"), (45, 1)))

    def test_future_is_label_only(self):
        s = np.zeros((33, 28))
        t = 6
        s[t+1:] = .5
        s[t, 14:] = .6
        sim, real = build(s, "new"), build(s, "real")
        # The final inspected origin is t. Simulation cannot see even q[t].
        assert_array_equal(sim["x"][:t-1], 0.)
        assert_array_equal(velocity(sim["x"])[:t-1], 0.)
        assert_array_equal(real["x"][:t-2], 0.)
        assert_allclose(real["x"][t-2, 14:26], .6)
        assert_allclose(real["x"][t-2, 40:], .6)
        assert_array_equal(sim["y"][t-2, ::14], .5)

    def test_four_horizons_and_unclipped_velocity(self):
        self.assertEqual(tuple(HORIZONS), (1, 5, 10, 20))
        s = np.zeros((23, 28))
        t = np.arange(23)
        s[:, 0], s[:, 13] = t**2, 2*t
        s[:, 5] = .25*t
        z = build(s, "real")
        y, pred = [a.reshape(4, 14) for a in (z["y"], velocity(z["x"]))]
        h = np.asarray(HORIZONS)
        assert_array_equal(y[:, 0], (2+h)**2-4)
        assert_array_equal(pred[:, 0], 3*h)
        assert_array_equal(y[:, 13], 2*h)
        assert_array_equal(pred[:, 13], 2*h)
        assert_allclose(y[:, 5], (.25*h+np.pi) % (2*np.pi)-np.pi)
        assert_allclose(pred[:, 5], .25*h)

    def test_wraparound_and_same_row_jaws(self):
        s = np.zeros((23, 28))
        s[:2, 5] = np.pi-.01
        s[2:, 5] = -np.pi+.02
        s[0, 14] = np.pi-.01
        s[1:, 14] = -np.pi+.02
        s[2, [6, 13]] = [1., 2.]
        s[:, [20, 27]] = 99.
        x = build(s, "new")["x"][0]
        assert_allclose(x[[31, 40]], .03)
        assert_array_equal(x[[6, 13, 32, 39]], [1, 2, 1, 2])
        assert_allclose(build(s, "real")["x"][0, 40], 0.)

    def test_reject_bad_input(self):
        for s in (np.zeros((22, 28)), np.zeros((24, 27)), np.full((24, 28), np.nan)):
            with self.assertRaises(ValueError):
                build(s, "real")
        with self.assertRaises(ValueError):
            build(np.zeros((23, 28)), "unknown")
        with self.assertRaises(ValueError):
            velocity(np.zeros((1, 28)))


if __name__ == "__main__":
    unittest.main()
