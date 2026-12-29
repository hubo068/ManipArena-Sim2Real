"""Synthetic-only checks of the causal button reference adapter."""
import json
import unittest
import numpy as np
from button07 import adapt


def sample(*episodes):
    sizes = np.array([len(g)-2 for g in episodes], int)
    x = np.zeros((sizes.sum(), 52), "f")
    ref = np.empty((len(x), 2), "f")
    lo = 0
    for n, g in zip(sizes, episodes):
        sl = slice(lo, lo+n)
        ref[sl] = g[0]
        x[sl, [6, 13]] = np.asarray(g[2:])[:, None]
        x[sl, [32, 39]] = np.diff(g[1:])[:, None]
        lo += n
    return dict(x=x, start=ref, sizes=sizes, y=np.full((len(x), 56), 4., "f"))


class Reference(unittest.TestCase):
    def test_causal_prefix_freeze_reset(self):
        z = sample([.01, .02, .03, .04, .05, .5, .9], [1., 2., 3.])
        m, _ = adapt(z, "median", "clean")
        np.testing.assert_allclose(m["start"][:, 0], [.02, .025, .03, .03, .03, 2.])
        first, _ = adapt(z, "first", "clean")
        for k in z:
            np.testing.assert_array_equal(first[k], z[k])
        for method in ("first", "median", "guard"):
            short, _ = adapt(sample([.01, .02, .03]), method, "clean")
            full, _ = adapt(z, method, "clean")
            for field in ("x", "start"):
                np.testing.assert_array_equal(full[field][:1], short[field])

    def test_start_error_and_common_offset(self):
        z = sample([0.]*6)
        for method in ("first", "median", "guard"):
            a, _ = adapt(z, method, "initial")
            np.testing.assert_allclose(a["start"], .1 if method == "first" else 0.)
            np.testing.assert_array_equal(a["x"], z["x"])
            b, _ = adapt(z, method, "bias", -.1)
            np.testing.assert_array_equal(b["x"][:, [6, 13]], b["start"])
            np.testing.assert_array_equal(b["x"][:, [32, 39]], 0.)

    def test_spike_and_repaired_history(self):
        z = sample([0.]*35, [1.]*13)
        unguarded, _ = adapt(z, "median", "spike")
        np.testing.assert_allclose(unguarded["x"][8:10, 32], [.1, -.1])
        for scenario in ("spike", "drop"):
            out, stats = adapt(z, "guard", scenario)
            self.assertEqual(stats["triggered"], 3)
            self.assertEqual(stats["affected"], 3)
            self.assertEqual(stats["missing"], 3 if scenario == "drop" else 0)
            json.dumps(stats, allow_nan=False)
            self.assertIs(out["y"], z["y"])
            np.testing.assert_array_equal(out["x"], z["x"])
        np.testing.assert_array_equal(z["x"][:33], 0.)

    def test_step_recovery(self):
        z = sample([0.]*20)
        out, stats = adapt(z, "guard", "step")
        self.assertEqual(stats["triggered"], 1)
        self.assertEqual(stats["affected"], 10)
        np.testing.assert_allclose(out["x"][8:, 6], [0.]+[.1]*9)
        np.testing.assert_allclose(out["x"][8:, 32], [0., .1]+[0.]*8)

    def test_nonfinite_and_rejection(self):
        z = sample([.2]*10)
        z["x"][2, 6] = np.inf
        z["start"][:, 1] = np.nan
        out, _ = adapt(z, "guard", "clean")
        self.assertTrue(np.isfinite(out["x"]).all() and np.isfinite(out["start"]).all())
        np.testing.assert_allclose(out["x"][:, 6], .2)
        np.testing.assert_allclose(out["x"][:, 32], 0.)
        with self.assertRaises(ValueError):
            adapt(z, "first", "drop")
        z["x"][0, 13] = np.nan
        with self.assertRaises(ValueError):
            adapt(z, "guard", "clean")
