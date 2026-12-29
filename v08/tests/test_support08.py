"""Synthetic right-arm tests. No data or simulator is required."""
import json
import unittest

import numpy as np

from support08 import analyze


ANCHOR = ([0, 0, 0], [0, 0, 0, 1])
CHAINS = {"right_arm": [dict(kind="PhysicsRevoluteJoint", axis="Z",
                             a=ANCHOR, b=ANCHOR) for _ in range(6)]}


def fixture(*sizes):
    return dict(x=np.zeros((sum(sizes), 52), np.float32), sizes=np.array(sizes))


def evaluate(fit, z, domain="real"):
    ee = np.arange(len(z["x"]), dtype=float)
    result = analyze(fit, z, domain, CHAINS, dict(ee=ee, dq=ee+1))
    json.dumps(result, allow_nan=False)
    return result


class SupportTest(unittest.TestCase):
    def test_gate_before_minimization(self):
        fit, z = fixture(34), fixture(34)
        fit["x"][:, 7] = .5
        # Nearest XYZ fails rotation. Nearest pose fails direction.
        # Both have lower ungated pose cost than the third valid match.
        fit["x"][1:4, 7] = [0, .004, .02]
        fit["x"][1:4, 12] = np.deg2rad([16, 14, 14])
        fit["x"][1:4, 33] = [.006, -.006, .006]
        z["x"][:, 33] = .006
        copy = z["x"].copy()
        result = evaluate(fit, z)
        np.testing.assert_array_equal(z["x"], copy)
        for stage, distance in [("xyz", 0), ("pose", 4), ("motion", 20)]:
            row = result[stage]["fast"]
            self.assertEqual(row["n"], 32)
            self.assertEqual(row["distinct"], 1)
            self.assertAlmostEqual(row["median"][0], distance, places=5)
            self.assertIsNone(row["miss"]["gap"])
            self.assertIsNone(result[stage]["still"]["pct"])

    def test_boundaries_and_equal_episode_counts(self):
        fit, z = fixture(34), fixture(34, 40)
        fit["x"][:, 7] = .025
        fit["x"][:, 12] = np.deg2rad(15.)
        fit["x"][:, 33] = .001
        z["x"][34:, 33] = .005
        result = evaluate(fit, z)
        self.assertEqual(result["pose"]["all"]["n"], 64)
        row = result["motion"]["all"]
        self.assertEqual(row["pct"], 50.)
        self.assertEqual(row["hit"], dict(n=32, ee=16.5, dq=17.5, gap=1.))
        self.assertEqual(row["miss"], dict(n=32, ee=53.5, dq=54.5, gap=1.))
        self.assertEqual(result["motion"]["still"]["pct"], 100.)
        self.assertEqual(result["motion"]["moving"]["pct"], 0.)
        self.assertIsNone(result["motion"]["moving"]["median"])
        self.assertEqual(result["motion"]["fast"]["total"], 0)

    def test_direction_threshold_and_position_misses(self):
        fit, z = fixture(34), fixture(34)
        fit["x"][:, 33] = .003
        z["x"][1:9, 33:35] = [.002, .002*np.sqrt(3)]
        z["x"][9:17, 33:35] = [.002, .004]
        z["x"][17:25, 7] = .0251
        z["x"][25:33, 10] = np.deg2rad(15.1)
        result = evaluate(fit, z)
        self.assertEqual([result[k]["all"]["n"] for k in ("xyz", "pose", "motion")],
                         [24, 16, 8])

    def test_home_reference_and_wrapped_joint_gaps(self):
        fit, z = fixture(34), fixture(34)
        fit["x"][0, 20] = np.pi/2+.4
        fit["x"][0, 46] = .4
        fit["x"][1:-1, 21] = np.pi-.01
        z["x"][1:-1, 21] = -np.pi+.01
        z["x"][1:-1, 25] = .3
        z["x"][:, 12] = np.pi/2
        row = evaluate(fit, z)["motion"]["all"]
        np.testing.assert_allclose(row["median"], [0, 0], atol=1e-4)
        np.testing.assert_allclose(row["after"], [.02-2*np.pi, .3], atol=1e-6)
        np.testing.assert_allclose(row["abs_gap"], [.02, .3], atol=1e-6)
        z["x"][:, 12] = 0.
        z["x"][0, 20] = np.pi/2
        self.assertEqual(evaluate(fit, z, "new")["pose"]["all"]["n"], 32)
        self.assertEqual(evaluate(fit, z, "real")["pose"]["all"]["n"], 0)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            evaluate(fixture(34), fixture(2))
        with self.assertRaises(ValueError):
            evaluate(fixture(34), fixture(34), "other")
        with self.assertRaises(ValueError):
            analyze(fixture(34), fixture(34), "real", CHAINS,
                    dict(ee=np.zeros(34), dq=np.zeros(33)))
