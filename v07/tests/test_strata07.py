"""Synthetic strata checks with known training cuts and unequal trajectories."""
import json
import unittest
import numpy as np
from strata07 import strata


class Stability(unittest.TestCase):
    def setUp(self):
        x = np.zeros((4, 52))
        x[:, 26] = np.arange(4)/1000.
        x[:, 40:] = 5.
        self.fit = dict(x=x, sizes=[4], xm=np.ones(52), xs=np.full(52, 2.))
        y = np.zeros((6, 52))
        y[:, 33] = [0, -.001, -.002, .003, .001, 0]
        y[-1, 26] = -.005
        y[:, 40:] = 5.
        y[[2, 5], 40:] = 5.1
        self.z = dict(x=y, sizes=[1, 3, 2], early=[True, False, False])
        self.e = dict(ee=np.full((3, 6), 3.), aligned=np.zeros((3, 6)),
                      dq=np.arange(6)[None, :]+np.arange(3)[:, None])

    def test_cuts_and_ties(self):
        r = strata(self.fit, self.z, self.e)
        json.dumps(r, allow_nan=False)
        np.testing.assert_allclose(r["speed_cut"], [1, 2])
        self.assertEqual(r["dq_cut"], 2.)
        rows = r["rows"]
        self.assertEqual([rows[k]["windows"] for k in
                          ("slow", "mid", "fast", "inside", "outside", "early", "late")],
                         [3, 1, 2, 4, 2, 1, 5])
        self.assertEqual(rows["mid"]["n"], 1)
        self.assertAlmostEqual(rows["mid"]["win"], 0.)
        self.assertAlmostEqual(r["p95"]["dq"], 5.75)

    def test_pairing_and_episode_weights(self):
        rows = strata(self.fit, self.z, self.e)["rows"]
        # Mean dq across seeds and then within episodes is [1,3,5.5].
        a = rows["all"]
        self.assertAlmostEqual(a["dq"], 9.5/3)
        self.assertAlmostEqual(a["win"], 100/3)
        np.testing.assert_allclose(a["seeds"], np.arange(3)-5/6)
        idx = np.random.default_rng(261250).integers(3, size=(2000, 3))
        sample = np.array([-2., 0., 2.5])[idx].mean(1)
        np.testing.assert_allclose(a["ci"], np.percentile(sample, [2.5, 97.5]))
        # Two eligible windows in the middle episode count as one vote.
        self.assertAlmostEqual(rows["inside"]["dq"], (1+3+5)/3)
        self.assertAlmostEqual(rows["outside"]["diff"], 1.5)

    def test_empty_groups(self):
        self.z["early"] = [False]*3
        self.z["x"][:] = 0.
        r = strata(self.fit, self.z, self.e)
        self.assertNotIn("late", r["rows"])
        self.assertNotIn("early", r["rows"])
        for tag in ("mid", "fast", "outside"):
            self.assertEqual(r["rows"][tag]["n"], 0)
            self.assertIsNone(r["rows"][tag]["diff"])
        json.dumps(r, allow_nan=False)

    def test_reject_invalid(self):
        for invalid in (dict(sizes=[6, 0]), dict(sizes=[5]), dict(early=[True])):
            with self.assertRaises(ValueError):
                strata(self.fit, {**self.z, **invalid}, self.e)
        for bad in (np.zeros((2, 6)), self.e["ee"]*-1, np.full((3, 6), np.nan)):
            with self.assertRaises(ValueError):
                strata(self.fit, self.z, dict(self.e, dq=bad))
