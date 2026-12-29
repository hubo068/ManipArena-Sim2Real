"""Synthetic checks of the task map, joint ablations and waveform routing."""
import unittest
import numpy as np
from base06 import CFG, conditions, centered, obs, scales
from mix06 import combine, xyz10, pair
from train05 import model, plan


class Routing(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(163)
        z = dict(x=rng.normal(size=(16, 52)).astype("f"), sizes=np.array([7, 9]),
                 start=np.ones((16, 2), "f"), xm=np.zeros(52, "f"), xs=np.ones(52, "f"),
                 ym=np.zeros(56, "f"), ys=np.ones(56, "f"), rm=np.zeros(2, "f"),
                 rs=np.ones(2, "f"))
        self.z, self.s = z, scales(z)

    def test_causal_reference_and_wrap(self):
        z = self.z
        z["x"][:2, 14] = [np.pi-.06, -np.pi+.04]
        a = centered(z)
        self.assertAlmostEqual(float(a[1, 0]), .1, places=5)
        self.assertFalse(a[[0, 7]].any())
        z["x"][4:] = -20
        np.testing.assert_array_equal(a[:4], centered(z)[:4])

    def test_joint_conditions(self):
        x = self.z["x"]
        for name, slots in {"q":np.r_[14:26], "dq":np.r_[40:52], "left":np.r_[14:20, 40:46],
                            "right":np.r_[20:26, 46:52], "aligned":np.r_[14:26, 40:52]}.items():
            exp = obs(self.z, self.s, "fruit", "raw")
            exp[:, slots] = x[:, slots]
            np.testing.assert_array_equal(exp, obs(self.z, self.s, "fruit", name))
        with self.assertRaises(ValueError):
            obs(self.z, self.s, "blocks", "dq")

    def test_task_jaw_and_budget(self):
        for t in CFG["tasks"]:
            aligned = obs(self.z, self.s, t, "aligned")
            target = self.z["x"][:, [6, 13]] - (1 if t == "buttons" else 0)
            np.testing.assert_array_equal(aligned[:, [6, 13]], target)
        self.assertEqual(sum(len(conditions(t))*3 for t in CFG["tasks"]), 51)
        self.assertEqual(plan(13, 400).shape, (2400, 256))
        self.assertEqual(sum(p.numel() for p in model(1).parameters()), 19832)

    def test_combination(self):
        p = np.zeros((2, 56), "f")
        cv = np.ones_like(p)
        for k, w in (("hard", [1., 0., 0., 0.]), ("blend", [1., .5, 0., 0.])):
            a = combine(p, cv, k).reshape(2, 4, 2, 7)
            np.testing.assert_array_equal(a[..., :3], np.broadcast_to(np.array(w)[None,:,None,None],
                                                                      (2, 4, 2, 3)))
            self.assertFalse(a[..., 3:].any())
        self.assertFalse(p.any())
        p[:, 35] = .002
        np.testing.assert_allclose(xyz10(p, np.zeros_like(p)), [2., 2.])
        paired = pair(np.zeros((3, 2)), np.ones((3, 2)))
        self.assertEqual(paired["win"], 100.)
        np.testing.assert_array_equal(paired["ci"], [-1., -1.])
