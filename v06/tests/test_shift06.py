"""Synthetic, data-free tests for the V0.6 fruit shift diagnostics."""
import json
import unittest
import numpy as np
from shift06 import analyze


def group(distance, side=26):
    x = np.zeros((len(distance), 52))
    x[:, side] = np.array(distance)*.001
    return dict(x=x, sizes=np.array([len(x)]))


def losses(delta):
    e = np.full(len(delta), 2.)
    return dict(ee=e, aligned=e+delta, q=e+1, dq=e-.1)


class Shift(unittest.TestCase):
    def setUp(self):
        self.fit = group(range(6))
        self.fit.update(xm=np.zeros(52), xs=np.ones(52))
        signs = np.array([-1., 1.]*3)[:, None]
        for s in (slice(14, 26), slice(40, 52)):
            self.fit["x"][:, s] = signs
        self.z = group([0, .5, 2, 4], side=33)
        self.z["sizes"] = np.array([1, 3])
        self.z["x"][[1, 3], 21] = -20
        self.z["x"][[2, 3], 42] = 20
        self.loss = losses([0., 2., 4., 6.])

    def test_flags_and_contributions(self):
        r = analyze(self.fit, self.z, self.loss)
        json.dumps(r, allow_nan=False)
        self.assertEqual(r["q"]["worst"]["name"], "R2")
        self.assertEqual(r["q"]["worst"]["shift"], -10)
        self.assertEqual(r["dq"]["widest"]["name"], "L3")
        self.assertEqual(r["dq"]["any_pct"], 50)
        self.assertEqual(r["q"]["cut"], 1)
        self.assertEqual(r["q"]["outside"]["fit_pct"], 0)
        self.assertEqual(r["overall"]["gap"], 3)
        parts = r["joint"]
        self.assertEqual([parts[k]["gap"] for k in ("none", "q", "dq", "both")], [0, 2, 4, 6])
        self.assertEqual(sum(p["contribution"] for p in parts.values()), 3)
        self.assertEqual(r["q"]["inside"]["contribution"]+r["q"]["outside"]["contribution"], 3)

    def test_reweight_speed(self):
        speed = analyze(self.fit, self.z, self.loss)["speed"]
        np.testing.assert_allclose(speed["cut"], [5/3, 10/3])
        self.assertEqual(speed["low"]["n"], 2)
        self.assertAlmostEqual(speed["standardized_gap"], 11/3)
        self.assertAlmostEqual(speed["fit_coverage_pct"], 100)
        self.assertEqual(speed["coverage_pct"], 100)
        part = analyze(self.fit, group([0, 1, 4]), losses([1., -1., 4.]))["speed"]
        self.assertIsNone(part["mid"]["gap"])
        self.assertAlmostEqual(part["fit_coverage_pct"], 200/3)
        self.assertAlmostEqual(part["standardized_gap"], 2)

    def test_no_support_and_ties(self):
        self.fit["x"][:, 26] = 0
        g = analyze(self.fit, group([1]), losses([2.]))["speed"]
        self.assertIsNone(g["standardized_gap"])
        self.assertEqual(g["fit_coverage_pct"], 0)
        self.assertEqual(g["coverage_pct"], 0)
        self.assertEqual(g["low"]["fit_pct"], 100)
        self.assertEqual(g["low"]["contribution"], 0)
        self.assertEqual(g["mid"]["n"], 0)

    def test_invalid_windows_and_errors(self):
        with self.assertRaises(ValueError):
            analyze(self.fit, self.z, losses([2., 3.]))
        with self.assertRaises(ValueError):
            analyze(self.fit, self.z, losses([0., 2., 3., -4.]))
        self.fit["sizes"][0] -= 1
        with self.assertRaises(ValueError):
            analyze(self.fit, self.z, self.loss)
