"""Frozen paired bootstrap, dimensions, inclusion and corruption tests."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from paired22 import compare, verify_pairs


def panel():
    seed, path, win = np.indices((7,24,16))
    score = np.zeros((7,3,24,16))
    common = 20+seed*path+win
    score[:,0] = common
    score[:,1] = common+2
    score[:,2] = common+2*seed+path-10+(win-7.5)
    return {"goal_mm":score}


class TestPaired(unittest.TestCase):
    def test_reference(self):
        data = panel()
        out = compare(data)
        self.assertEqual(set(out),{"goal_mm_E_A","goal_mm_E_R","goal_mm_A_R"})
        q = out["goal_mm_E_A"]
        self.assertEqual(q["diff"],5.5)
        self.assertEqual(q["seeds"],[-.5,1.5,3.5,5.5,7.5,9.5,11.5])
        self.assertEqual((q["best"],q["worst"]),(-6,17))
        np.testing.assert_allclose(q["ci"],[1.3331845238095228,9.601339285714285],rtol=0,atol=1.e-12)
        self.assertEqual(out["goal_mm_E_R"]["diff"],7.5)
        self.assertEqual(out["goal_mm_A_R"]["ci"],[2.,2.])
        self.assertTrue(verify_pairs(data,json.loads(json.dumps(out,allow_nan=False))))

    def test_crossed_pairing(self):
        x = np.random.default_rng(503).uniform(size=(7,3,24,16))
        data = {"first":x, "second":2*x}
        q = compare(data)
        self.assertTrue(verify_pairs(data,q))
        for pair in ("E_R","A_R","E_A"):
            np.testing.assert_array_equal(q["second_"+pair]["ci"],2*np.array(q["first_"+pair]["ci"]))
        # A shared change per (seed, trajectory, window) vanishes under pairing.
        shifted = compare({"first":x+np.arange(24)[None,None,:,None]})
        for key in shifted:
            np.testing.assert_allclose(shifted[key]["ci"],q[key]["ci"],atol=1.e-12,rtol=0)
        self.assertRaises(ValueError,verify_pairs,data,compare(data,123))

    def test_roster(self):
        x = panel()["goal_mm"]
        for a in (x[:6],x[:,:2],x[:,:,:23],x[...,:15],x.astype("f"),np.ma.array(x)):
            self.assertRaises(ValueError,compare,{"x":a})
        self.assertRaises(ValueError,compare,{})
        x[5,2,22,15] = np.nan
        self.assertRaises(ValueError,compare,{"x":x})

    def test_invalid_report(self):
        data = panel()
        out = compare(data)
        key = "goal_mm_E_A"
        for name in ("diff","worst","best","ci","seeds"):
            corrupt = deepcopy(out)
            if name in ("ci","seeds"):
                corrupt[key][name][0] += .01
            else:
                corrupt[key][name] += .01
            self.assertRaises(ValueError,verify_pairs,data,corrupt)
        out[key]["ci"] = [1.]
        self.assertRaises(ValueError,verify_pairs,data,out)
        del out[key]
        self.assertRaises(ValueError,verify_pairs,data,out)
