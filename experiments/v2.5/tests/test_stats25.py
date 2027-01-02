"""Synthetic V2.5 two-axis pairing and replay checks."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

EX = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(EX/version/"src") for version in ("v2.5", "v2.3")]
from stats25 import compare, verify_pairs


def panel(n=3):
    seed, view, path, win = np.indices((n, 6, 24, 16))
    common = 40 + seed*path + win
    r = common + view
    a = common + 2 - 2*view
    e = common + path - 12 + 2*seed + (win-7.5) + 3*view
    x = np.stack([r, a, e], axis=2)
    return {"goal": x, "packet": x*2}


class TestStats25(unittest.TestCase):
    def test_known_contrasts(self):
        data = panel()
        stats = compare(data)
        self.assertEqual(len(stats), 90)
        self.assertEqual(stats["goal_full_EA"]["seeds"], [-2.5, -.5, 1.5])
        self.assertEqual(stats["goal_full_EA"]["worse"], 11)
        self.assertEqual(stats["goal_full_EA"]["ci"], [-3.875, 2.875])
        self.assertEqual(stats["goal_motion_ER"]["diff"], 7.5)
        self.assertEqual(stats["packet_joint_AR"]["ci"], [-26., -26.])
        for pair, gap in (("face-full", 1), ("dual-full", 2), ("motion-full", 3),
                          ("coord-full", 4), ("joint-motion", 2), ("joint-coord", 1), ("joint-full", 5),
                          ("joint-face", 4), ("joint-dual", 3)):
            for branch, scale in (("R", 1), ("A", -2), ("E", 3)):
                q = stats[f"goal_{pair}_{branch}"]
                self.assertEqual(q["ci"], [gap*scale]*2)
                self.assertEqual(q["worse"], 24 if scale > 0 else 0)
                self.assertEqual(stats[f"packet_{pair}_{branch}"]["diff"], gap*scale*2)
        self.assertTrue(verify_pairs(data, json.loads(json.dumps(stats, allow_nan=False))))

    def test_paired_shift(self):
        data = panel(2)
        rng = np.random.default_rng(29)
        data["goal"] += rng.uniform(size=data["goal"].shape)
        stats = compare(data)
        data["goal"] += rng.uniform(size=(2, 1, 1, 24, 16))
        self.assertTrue(verify_pairs(data, stats))
        data["packet"][1, 4, 2, 23, 15] += .1
        self.assertRaises(ValueError, verify_pairs, data, stats)

    def test_invalid_panel(self):
        data = panel()
        x = data["goal"]
        for bad in (x[:1], x[:2], panel(4)["goal"], x[:, :5], x[:, :, :2], x[..., :15],
                    x[:, :, :, :23], x.astype("f"), np.ma.array(x)):
            self.assertRaises(ValueError, compare, dict(data, goal=bad))
        self.assertRaises(ValueError, compare, dict(data, extra=x))
        x[2, 4, 2, 23, 15] = np.nan
        self.assertRaises(ValueError, compare, data)
        self.assertRaises(ValueError, verify_pairs, data, {})

    def test_replay_rejects_mutations(self):
        data = panel()
        stats = compare(data)
        for key, field, value in (("goal_full_EA", "ci", [0., 0.]),
                                  ("goal_face-full_A", "worse", 24),
                                  ("goal_dual-full_E", "diff", 0.),
                                  ("goal_joint-coord_R", "seeds", [2., 2.])):
            broken = deepcopy(stats)
            broken[key][field] = value
            self.assertRaises(ValueError, verify_pairs, data, broken)
        self.assertRaises(ValueError, verify_pairs, data, dict(stats, unexpected={}))
        del stats["packet_joint-coord_E"]
        self.assertRaises(ValueError, verify_pairs, data, stats)
