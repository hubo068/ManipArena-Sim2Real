"""Regression tests with synthetic paired differences of known sign and size."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from pairs23 import compare, verify_pairs


def panel(n=3):
    seed, v, path, win = np.indices((n, 4, 24, 16))
    common = 40+seed*path+win
    r = common+v
    a = common+2-2*v
    e = common+path-12+2*seed+(win-7.5)+3*v
    x = np.stack([r, a, e], axis=2)
    return {"goal": x, "packet": x*2}


class TestPairs23(unittest.TestCase):
    def test_contrasts(self):
        data = panel()
        result = compare(data)
        self.assertEqual(len(result), 54)
        item = result["goal_full_EA"]
        self.assertEqual(item["diff"], -.5)
        self.assertEqual(item["seeds"], [-2.5, -.5, 1.5])
        self.assertEqual(item["worse"], 11)
        np.testing.assert_allclose(item["ci"], [-3.916666666666666, 2.791666666666668],
                                   rtol=0, atol=1.e-12)
        self.assertEqual(result["goal_full_ER"]["diff"], 1.5)
        self.assertEqual(result["goal_full_AR"]["ci"], [2., 2.])
        for v, name in enumerate(("wrist", "relation", "history"), 1):
            for term, scale in (("R", 1), ("A", -2), ("E", 3), ("dEA", 5), ("dER", 2)):
                entry = result[f"goal_{name}_{term}"]
                self.assertEqual(entry["ci"], [scale*v]*2)
                self.assertEqual(entry["worse"], 24 if scale > 0 else 0)
                self.assertEqual(result[f"packet_{name}_{term}"]["diff"], scale*v*2)
        self.assertTrue(verify_pairs(data, json.loads(json.dumps(result, allow_nan=False))))

    def test_two_seeds_shared_shift(self):
        data = panel(2)
        x = np.random.default_rng(791).uniform(size=(2, 4, 3, 24, 16))
        data["goal"] += x
        result = compare(data)
        self.assertTrue(verify_pairs(data, result))
        data["goal"] += x[:, :1, :1]
        self.assertTrue(verify_pairs(data, result))
        data["packet"][0, 1, 1, 4, 0] += .1
        self.assertRaises(ValueError, verify_pairs, data, result)

    def test_roster(self):
        data = panel()
        x = data["goal"]
        for bad in (x[1:], x[:1], panel(4)["goal"], x[:, :3], x[:, :, :2],
                    x[:, :, :, :23], x[..., :15], x.astype("f"), np.ma.array(x)):
            self.assertRaises(ValueError, compare, dict(data, goal=bad))
        self.assertRaises(ValueError, compare, {"packet": x})
        self.assertRaises(ValueError, compare, dict(data, added=x))
        x[2, 3, 2, 23, 15] = np.nan
        self.assertRaises(ValueError, compare, data)
        self.assertRaises(ValueError, verify_pairs, data, {})

    def test_corruption(self):
        data = panel()
        result = compare(data)
        key = "goal_full_EA"
        for field, value in (("diff", 0), ("ci", [0, 1]), ("seeds", []),
                             ("worse", 12), ("worse", 11.), ("extra", True)):
            broken = deepcopy(result)
            broken[key][field] = value
            self.assertRaises(ValueError, verify_pairs, data, broken)
        self.assertRaises(ValueError, verify_pairs, data, dict(result, typo={}))
        del result["packet_history_dER"]
        self.assertRaises(ValueError, verify_pairs, data, result)
