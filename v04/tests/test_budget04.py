"""No data access. Synthetic paired-budget, masking and scoring checks."""
import unittest
import numpy as np
from base04 import CFG, features
from train04 import model, plan, fingerprint
from evaluate04 import intervene, reduce_errors
from prepare04 import scales


class BudgetTests(unittest.TestCase):
    def test_matched_plan(self):
        a = plan(11, 137)
        self.assertEqual(a.shape, (CFG["steps"], CFG["batch"]))
        np.testing.assert_array_equal(a, plan(11, 137))
        self.assertEqual((a.min(), a.max()), (0, 136))
        self.assertFalse(np.array_equal(a, plan(12, 137)))
        self.assertEqual(fingerprint(model(11)), fingerprint(model(11)))
        self.assertNotEqual(fingerprint(model(12)), fingerprint(model(11)))

    def test_mask_after_normalization(self):
        rng = np.random.default_rng(55)
        a = rng.normal(size=(100, 52)).astype(np.float32)
        b = a.copy()
        b[:, 14:26] += .1
        b[:, 40:] += .2
        z = dict(aligned=a, raw=b, y=np.zeros((100, 28), dtype=np.float32))
        norm = scales("blocks", z, {"mean": np.ones(14), "std": np.full(14, 2.)})
        self.assertTrue((norm["ys"] > 0).all())
        ee = features(z, norm, "ee", "delta")
        np.testing.assert_array_equal(ee[:, :14], (a[:, :14]-1)/2)
        self.assertFalse(ee[:, 14:26].any() or ee[:, 40:].any())
        raw = features(z, norm, "raw", "delta")
        aligned = features(z, norm, "aligned", "delta")
        np.testing.assert_array_equal(raw[:, 26:40], aligned[:, 26:40])
        self.assertFalse(features(z, norm, "raw", "single")[:, 26:].any())
        q = intervene(raw, aligned, slice(14, 26))
        self.assertTrue(np.all(q[:, 40:] != aligned[:, 40:]))
        np.testing.assert_array_equal(intervene(q, aligned, slice(40, 52)), aligned)
        self.assertFalse(np.array_equal(raw, aligned))

    def test_no_frame_weighting(self):
        v = np.zeros((10, 2, 3))
        v[0] = 100
        avg = reduce_errors(v, np.array([1, 9]))
        np.testing.assert_allclose(avg.mean(axis=0), 50)
        with self.assertRaises(ValueError):
            reduce_errors(v, np.array([1, 10]))
