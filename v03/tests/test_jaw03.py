"""Offline gripper checks on synthetic, independent trajectories."""
import json
from types import SimpleNamespace
import unittest

import numpy as np

import jaw03 as jaw


def clips():
    rows = []
    for task in jaw.TASKS:
        for d in ("real", "new"):
            for fold in ("fit", "check"):
                s = np.zeros((101, 28))
                x = np.linspace(0., 4.5, 101)
                if task == "buttons":
                    x *= .001
                s[:, 6] = x if d == "new" else 1.1 * x - .1
                s[:, 13] = x if d == "new" else .85 * x + .05
                rows.append(SimpleNamespace(domain=d, task=task, fold=fold, s=s))
    return rows


class JawTest(unittest.TestCase):
    def test_fit_and_held_out(self):
        rows = clips()
        a = jaw.run(rows)
        json.dumps(a, allow_nan=False)
        means = a["tasks"]["blocks"]["mean"]
        self.assertLess(means["quantile"]["w1"], means["raw"]["w1"])
        self.assertLess(means["robust"]["w1"], means["fixed"]["w1"])
        for e in rows:
            if e.task == "buttons" or e.fold == "check":
                e.s[:] = 1.e6
        self.assertEqual(jaw.run(rows)["maps"], a["maps"])
        with self.assertRaises(ValueError):
            jaw.fit_maps(rows)
        with self.assertRaises(ValueError):
            jaw.fit_maps(e for e in rows if e.fold == "fit")

    def test_monotonicity_clamp_and_bad_input(self):
        m = jaw.run(clips())["maps"]
        for k in jaw.MODES[1:]:
            v, mask = jaw.map_jaw([-1, 1, 2, 3, 6], m, arm="left", mode=k)
            self.assertEqual(mask.tolist(), [True, False, False, False, True])
            self.assertTrue(np.all(np.diff(v) * (-1 if k == "reverse" else 1) >= 0))
        with self.assertRaises(ValueError):
            jaw.map_jaw(np.nan, m, arm="left", mode="raw")
        m["left"]["robust"]["x"] = [0., 0.]
        with self.assertRaises(ValueError):
            jaw.map_jaw(.3, m, arm="left", mode="robust")

    def test_equal_weight_and_w1(self):
        a = jaw._distribution([[np.zeros(5), np.full(500, 2.)]])
        b = jaw._distribution([[np.zeros(30)]])
        self.assertAlmostEqual(jaw._gap(a, b), 1.)
        self.assertAlmostEqual(jaw._gap(b, a), 1.)

    def test_no_motion_across_boundaries(self):
        a = jaw._motion([np.zeros(5), np.ones(5)], (0., 1.))
        self.assertEqual(a["rising"]["n"], 0)
        b = jaw._motion([np.array([0., 0., .5, 1., 0.])], (0., 1.))
        self.assertEqual(b["rising"]["median_ms"], 100.)
        self.assertEqual(b["falling"]["median_ms"], 50.)

    def test_low_span_and_ties(self):
        rows = clips()
        for e in rows:
            e.s[:, 6] = np.round(e.s[:, 6])
        m = jaw.run(rows)["maps"]
        self.assertTrue(np.all(np.diff(m["left"]["quantile"]["x"]) > 0))
        for e in rows:
            e.s[:, 6] *= .01
        with self.assertRaises(ValueError):
            jaw.run(rows)
