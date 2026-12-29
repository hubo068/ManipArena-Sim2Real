"""Synthetic checks of V0.5 references, neighbours and held-out pose matching."""
import json
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from coords03 import fk
from pose07 import audit, _match


CHAIN = [dict(kind="PhysicsRevoluteJoint", axis=axis,
              a=([.07, .02, 0], [0, 0, 0, 1]), b=([0, 0, .03], [0, 0, 0, 1]))
         for axis in "ZYXXYZ"]
GEOMETRY = {"right_arm": CHAIN}


def fixture(simulation):
    # First joint crosses the wrap just before the first cached sample.
    rows = []
    for n, value in [(38, .25), (45, -.15)]:
        home = np.array([np.pi-.01, value, -.1, .15, .08, -.05])
        step = np.array([.021, .002, -.004, .003, 0, .004])
        q = home+np.arange(1, n+1)[:, None]*step
        t = fk(CHAIN, q)
        b = fk(CHAIN, (home if simulation else np.zeros(6))[None])[0]
        x = np.zeros((n, 52), dtype=np.float32)
        x[:, 7:10] = t[:, :3, 3]-b[:3, 3]
        x[:, 10:13] = Rotation.from_matrix(t[:, :3, :3] @ b[:3, :3].T).as_euler("xyz")
        x[:, 20:26] = (q+np.pi) % (2*np.pi)-np.pi
        x[:, 46:52] = step
        rows.append(x)
    return dict(x=np.vstack(rows), sizes=np.array(list(map(len, rows))))


class PoseAudit(unittest.TestCase):
    def test_two_references_lag_and_offset(self):
        sim, real, shifted = fixture(True), fixture(False), fixture(False)
        shifted["x"][:, 21] += .10
        shifted["x"][:, 25] -= .15
        copy = real["x"].copy()
        z = audit(sim, shifted, sim, real, GEOMETRY)
        np.testing.assert_array_equal(real["x"], copy)
        json.dumps(z, allow_nan=False)
        np.testing.assert_allclose(z["shift"], [0, .10, 0, 0, 0, -.15], atol=1e-6)
        for domain in ("sim", "real"):
            row = z[domain]
            self.assertEqual(row["n"], 64)
            for k in ("aligned", "relative"):
                self.assertLess(max(row[k]["max"]), .001)
            for k in ("previous", "next", "shifted"):
                self.assertGreater(row[k]["median"][1], .1)
        self.assertEqual(z["match"]["pose"]["pct"], 100.)
        self.assertLess(max(z["match"]["pose"]["abs_gap"]), .001)

    def test_match_support_and_wrapped_gaps(self):
        p, r, q = np.zeros((1, 3)), np.eye(3)[None], np.zeros((1, 6))
        real = (p, Rotation.from_euler("x", [30], degrees=True).as_matrix(), q+2*np.pi)
        out = _match((p, r, q), real, False)
        self.assertEqual(out["n"], 1)
        self.assertLess(max(out["abs_gap"]), 1e-12)
        out = _match((p, r, q), real, True)
        self.assertEqual(out["n"], 0)
        self.assertIsNone(out["after"])

    def test_invalid_episode(self):
        z = fixture(True)
        bad = dict(x=z["x"], sizes=np.array([2, len(z["x"])-2]))
        with self.assertRaises(ValueError):
            audit(z, z, bad, z, GEOMETRY)
