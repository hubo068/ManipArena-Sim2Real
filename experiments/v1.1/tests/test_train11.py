"""Small algebra and schedule tests. No updates, video reads, or rollouts."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
try:
    import numpy as np
    import torch
    import train11 as t
except ModuleNotFoundError as missing:
    if missing.name not in {"torch", "numpy"}:
        raise
    t = None


@unittest.skipIf(t is None, "requires A10 numeric stack")
class Training(unittest.TestCase):
    def test_causal_rows(self):
        sz = np.array([84]*402)
        fit = t.rows(sz, "new_fit")
        self.assertEqual(len(np.unique(fit)), 6144)
        starts, counts = np.unique(fit//84, return_counts=True)
        self.assertEqual(len(starts), 96)
        self.assertTrue((counts == 64).all() and ((fit % 84) < 64).all())
        self.assertEqual(t.rows(sz, "real_check").size, len(sz))
        with self.assertRaises(ValueError):
            t.rows(sz, "test")

    def test_image_ablation(self):
        x = np.ones((2,52), "f")
        d = np.ones((2,6), "f")
        z = np.random.default_rng(12).random((2,192), dtype="f")
        scale = t.image_scale(z)
        a = t.design(x,d,z,scale,False)
        b = t.design(x,d,1-z,scale,False)
        c = t.design(x,d,z,scale,True)
        self.assertTrue(np.array_equal(a,b) and np.array_equal(a[:, :58],c[:, :58]))
        self.assertTrue(np.all(a[:,58:] == 0) and np.any(c[:,58:] != 0))
        self.assertTrue(np.allclose(t.centered(z),t.centered(z+0.1), atol=5e-7))
        with self.assertRaises(ValueError):
            t.design(x,d,z[:,:191],scale,True)

    def test_dual_arm_limits(self):
        anchor = np.arange(6, dtype=float)[None,:]
        delta = t.estimate(anchor, np.array([[3.,4.,0.,0.,0.,.2]]))-anchor
        np.testing.assert_allclose(delta, [[.03,.04,0,0,0,.02]], atol=1e-9)

    def test_frozen_pair(self):
        m = t.model(261270)
        self.assertEqual(sum(a.numel() for a in m.parameters()), 20614)
        self.assertEqual(t.fingerprint(m), t.fingerprint(t.model(261270)))
        self.assertNotEqual(t.fingerprint(m), t.fingerprint(t.model(261271)))
        self.assertEqual(t.plan(261270, 6144).shape, (2400,256))
