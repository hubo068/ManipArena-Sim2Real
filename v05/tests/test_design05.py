"""Data-free tests for the six paired training conditions."""
import unittest
import numpy as np
from base05 import features, JAWS
from prepare05 import scales
from train05 import plan, model, fingerprint


class Design(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.z = dict(x=rng.normal(size=(12, 52)).astype("f"),
                      start=np.full((12, 2), 2., "f"), y=rng.normal(size=(12, 56)).astype("f"))
        self.s = scales("fruit", self.z, {})

    def test_shift_and_mask(self):
        z, s = self.z, self.s
        b = {k: a.copy() for k, a in z.items()}
        b["x"][:, JAWS] += 3.
        b["start"] += 3.
        for m in ("ee", "aligned"):
            self.assertFalse(np.allclose(features(z, s, m, "raw"), features(b, s, m, "raw")))
            for j in ("relative", "mask"):
                a = features(z, s, m, j)
                np.testing.assert_allclose(a, features(b, s, m, j), atol=1e-6)
                np.testing.assert_array_equal(a[:, 26:40], features(z, s, m, "raw")[:, 26:40])
                if j == "mask":
                    self.assertFalse(a[:, JAWS].any())

    def test_ablate_only_joints(self):
        for jaw in ("raw", "relative", "mask"):
            x = features(self.z, self.s, "aligned", jaw)
            self.assertTrue(x[:, 14:26].any() and x[:, 40:].any())
            x[:, 14:26] = x[:, 40:] = 0
            np.testing.assert_array_equal(x, features(self.z, self.s, "ee", jaw))
        with self.assertRaises(ValueError):
            features(self.z, self.s, "raw", "raw")

    def test_frozen_and_constant(self):
        for k in self.z:
            self.z[k][:] = 0
        g = scales("blocks", self.z, dict(mean=np.arange(14), std=np.full(14, .4)))
        np.testing.assert_array_equal(g["xm"][:14], np.arange(14))
        self.assertTrue((g["rs"] > 0).all() and (g["ys"] > 0).all())
        self.assertTrue(np.isfinite(features(self.z, g, "aligned", "relative")).all())

    def test_budget(self):
        a = plan(23, 15)
        self.assertEqual(a.shape, (2400, 256))
        np.testing.assert_array_equal(a, plan(23, 15))
        self.assertTrue(0 <= a.min() <= a.max() < 15)
        self.assertEqual(fingerprint(model(23)), fingerprint(model(23)))
        self.assertNotEqual(fingerprint(model(23)), fingerprint(model(24)))
        self.assertEqual(sum(p.numel() for p in model(23).parameters()), 19832)
