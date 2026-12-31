"""Offline fixtures for native22. These do not read the project datasets."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import native22 as n


def fixture():
    rng = np.random.default_rng(7332)
    z = dict(seed=np.array(n.SEEDS))
    for k,tail in n.SHAPES.items():
        z[k] = np.zeros((10,114,*tail),dtype=int if k in ("ids","skills") else float)
    z["views"] = rng.normal(size=z["views"].shape).astype("f2")
    issued = rng.normal(size=z["prev"].shape)*.2
    actual = issued+rng.normal(size=issued.shape)*.003
    z["prev"] = (issued/n.SCALE).astype("f")
    z["robot"] = np.concatenate([actual/n.SCALE, (actual-issued)/n.DELTA],-1).astype("f")
    z["y"][:,:-1] = issued[:,1:].astype("f")
    for color,(start,arm) in enumerate(((0,1),(28,0),(56,1))):
        for j in range(54):
            z["ids"][:9,start+j,arm] = 1+54*color+j
            z["skills"][:9,start+j,arm] = 1 if j<23 else 2 if j<32 else 3 if j<39 else 4
            z["goals"][:9,start+j,arm] = [.11,-.4,.02,.04]
    return z


class TestNative(unittest.TestCase):
    def test_complete_roster(self):
        a = n.audit(fixture())
        self.assertEqual((a["layouts"],a["packets"],a["views"],a["issued_pairs"]),(10,1140,3420,1130))
        self.assertEqual(a["active_arms"],[486,972])
        self.assertEqual(a["goals_per_dispatch"],[9,9,9])
        self.assertEqual(a["target_pairs"],[1130,1110,1080])
        json.dumps(a,allow_nan=False)

    def test_feedback_and_command_shift(self):
        z = fixture()
        z["robot"][0,0,4,22] += .05
        self.assertRaises(ValueError,n.audit,z)
        z = fixture()
        z["y"][:,0] = z["y"][:,1]
        self.assertRaises(ValueError,n.audit,z)

    def test_bad_goal_and_skill(self):
        z = fixture()
        z["goals"][9,2,0,0] = .2
        self.assertRaises(ValueError,n.audit,z)
        z["goals"][9,2,0,0] = 0
        z["skills"][0,23,1] = 1
        self.assertRaises(ValueError,n.audit,z)

    def test_roster_and_vision(self):
        z = fixture()
        z["seed"][:2] = z["seed"][0]
        self.assertRaises(ValueError,n.audit,z)
        z["seed"] = np.array(n.SEEDS)
        z["views"][2,:,1] = z["views"][2,:,2]
        self.assertRaises(ValueError,n.audit,z)

    def test_physical_horizons(self):
        x = np.zeros((2,570,14))
        x[0,:,0] = np.arange(570)*.001
        x[0,:,7] = -x[0,:,0]
        x[0,:,6] = x[0,:,0]+.2
        x[0,:,13] = .75
        x[1,:,0] = 99.
        y,mask = n.subgoals(x.reshape(2,114,5,14))
        np.testing.assert_allclose(y[0,0,:,0,0],[.003,.015,.03])
        np.testing.assert_allclose(y[0,0,:,1,0],[-.003,-.015,-.03])
        np.testing.assert_allclose(y[0,0,:,0,6],[.207,.219,.234])
        self.assertTrue((y[0,0,:,1,6]==.75).all())
        self.assertFalse(mask[:,-1].any() or y[~mask].any())
        self.assertFalse(y[1,...,0].any())

    def test_world_log_and_short_arc(self):
        a = np.array([[np.pi/2,0.,0.],[0.,0.,np.deg2rad(179)]])
        b = np.array([[0.,np.pi/2,0.],[0.,0.,np.deg2rad(-179)]])
        delta = n._relative(a,b)
        np.testing.assert_allclose(n._matrix(delta)@n._matrix(a),n._matrix(b),atol=1e-12)
        np.testing.assert_allclose(delta[1],[0,0,np.deg2rad(2)],atol=1.e-12)
