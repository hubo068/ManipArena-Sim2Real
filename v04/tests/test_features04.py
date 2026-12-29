"""Synthetic checks for timing boundaries, target reconstruction and scoring."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from features04 import build, errors


class TestFeatures04(unittest.TestCase):
    def test_layout_and_offsets(self):
        s = np.arange(12*28, dtype=float).reshape(-1, 28)/100
        original = s.copy()
        for domain in ("real", "new"):
            d = build(s, domain)
            self.assertEqual(set(d), {"ee", "aligned", "raw", "y"})
            for k, z in d.items():
                self.assertEqual(z.shape, (5, 28 if k == "y" else 52))
                self.assertEqual(z.dtype, np.float32)
            np.testing.assert_equal(d["ee"][:, 14:26], 0)
            np.testing.assert_equal(d["ee"][:, 40:], 0)
            q = s[:, list(range(14, 20))+list(range(21, 27))]
            for k in ("raw", "aligned"):
                start = 1 if k == "aligned" and domain == "new" else 2
                np.testing.assert_allclose(d[k][:, :14], s[2:7, :14])
                np.testing.assert_allclose(d[k][:, 14:26], q[start:start+5])
                np.testing.assert_allclose(d[k][:, 40:], .28)
                np.testing.assert_allclose(d[k][:, 26:29], .28)
            if domain == "real":
                np.testing.assert_array_equal(d["aligned"], d["raw"])
                self.assertFalse(np.shares_memory(d["aligned"], d["raw"]))
            np.testing.assert_allclose(d["y"][:, [0, 6, 7, 13]], .28)
            np.testing.assert_allclose(d["y"][:, [14, 20, 21, 27]], 1.4)
        np.testing.assert_array_equal(s, original)
        self.assertEqual(build(s[:8], "new")["y"].shape, (1, 28))

    def test_mutating_future_does_not_change_inputs(self):
        rng = np.random.default_rng(31)
        s = rng.normal(size=(22, 28))
        for domain in ("real", "new"):
            ref = build(s, domain)
            for t in (2, 6, len(s)-6):
                altered = s.copy()
                altered[t+1:] += rng.normal(size=altered[t+1:].shape)
                changed = build(altered, domain)
                for k in ("ee", "aligned", "raw"):
                    np.testing.assert_array_equal(ref[k][:t-1], changed[k][:t-1])
                self.assertFalse(np.allclose(ref["y"][t-2], changed["y"][t-2]))
        # No joint channel from t is available to the aligned simulation variant.
        altered = s.copy()
        altered[6, 14:] += 1.
        before, after = build(s, "new"), build(altered, "new")
        for k in ("ee", "aligned", "y"):
            np.testing.assert_array_equal(before[k][4], after[k][4])
        self.assertFalse(np.allclose(before["raw"][4], after["raw"][4]))

    def test_rotations_reconstruct_in_base_frame(self):
        s = np.random.default_rng(9).normal(size=(8, 28))
        d = build(s, "real")
        for arm in (0, 7):
            r = Rotation.from_euler("xyz", s[:, arm+3:arm+6])
            for j, k, v in ((1, 2, d["raw"][0, 26:40]),
                            (2, 3, d["y"][0, :14]), (2, 7, d["y"][0, 14:])):
                restored = Rotation.from_rotvec(v[arm+3:arm+6])*r[j]
                self.assertLess((restored*r[k].inv()).magnitude(), 1e-6)
        s[:] = 0.
        s[1, [5, 14]], s[2, [5, 14]] = np.deg2rad([179, -179])
        row = build(s, "real")["raw"][0]
        np.testing.assert_allclose(row[[31, 40]], np.deg2rad(2), atol=1e-7)

    def test_independent_arms_and_horizons(self):
        pred, y = np.zeros((2, 28)), np.zeros((2, 28))
        pred[0, [0, 1, 7, 12, 6, 13]] = [.003, .004, .001, np.pi/2, .6, .1]
        pred[0, [14+7, 14+5, 14+13]] = [.015, np.deg2rad(179), -.5]
        y[0, 14+5] = np.deg2rad(-179)
        pred[1, 10] = 2*np.pi
        score = errors(pred, y)
        self.assertEqual(score.shape, (2, 2, 3))
        self.assertEqual(score.dtype, np.float64)
        np.testing.assert_allclose(score[0], [[5, 90, .6], [15, 2, .5]], atol=1e-10)
        np.testing.assert_allclose(score[1], 0., atol=1e-10)
        a, b = np.random.default_rng(29).normal(size=(2, 20, 28))
        qa, qb = (Rotation.from_rotvec(z.reshape(-1, 7)[:, 3:6]) for z in (a, b))
        expected = np.rad2deg((qa*qb.inv()).magnitude()).reshape(-1, 2, 2).max(2)
        np.testing.assert_allclose(errors(a, b)[:, :, 1], expected, atol=1e-10)

    def test_rejections(self):
        s = np.zeros((8, 28))
        for x in (s[:7], s[:, :27], s.ravel(), s+np.nan, s+1j):
            with self.assertRaises(ValueError):
                build(x, "real")
        with self.assertRaises(ValueError):
            build(s, "old")
        for y in (s[:1], s[:, :27], s+np.inf):
            with self.assertRaises(ValueError):
                errors(s, y)


if __name__ == "__main__":
    unittest.main()
