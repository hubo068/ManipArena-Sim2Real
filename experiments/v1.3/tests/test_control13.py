"""Synthetic interventions. No physics, checkpoint training or demonstration I/O."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

import numpy as np

EX = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(EX/v/"src") for v in ("v1.3", "v1.1")]
import control13 as c


class Policy:
    def __init__(self, factor):
        self.factor = factor

    def __call__(self, x, start, phase, supplied, mode):
        self.timer.append(.1)
        if mode != ("linear_goal" if self.factor == 1 else "guided"):
            raise AssertionError("policy routing")
        if phase == 0:
            if supplied is not None:
                raise AssertionError("early goal")
            return np.full(6, .01)
        return supplied*self.factor+getattr(self,"code",0.)


def simulate(plant, x, start, callback, mode, sign):
    plant.d.time = 1.
    goal = callback(x, start, 0, None, mode)
    cmd = np.zeros((30, 2, 3))
    for phase, (a, b) in enumerate(((8, 15), (15, 23), (23, 30)), 1):
        cmd[a:b] = callback(x, start, phase, goal, mode).reshape(2, 3)
    pos = cmd.copy()
    pos[4:8, :, 1] += np.array([.02, -.02])*sign
    return pos, cmd, 2, goal


def design(x, d, gap, phase, enabled):
    return np.column_stack([x, d/.05, gap/.15, np.eye(3)[phase-1]]).astype("f")


class Control13(unittest.TestCase):
    def setUp(self):
        self.plant = SimpleNamespace(d=SimpleNamespace(time=0.))
        self.policies = {m: Policy(i+1) for i, m in enumerate(c.METHODS)}
        self.rows = [dict(main=dict(x=np.zeros(52), start=np.zeros(2), row=i), sign=s)
                     for i, s in enumerate((1, -1))]
        self.p = np.array([.25,.75])
        self.goals = np.zeros((2, 3, 6))
        self.goals[:, 0] = .0100001
        self.goals[:, 1] = .02
        self.goals[:, 2] = .0100001+self.p[:,None]*(.02-.0100001)

    def test_crossed_grid(self):
        a = c.crossed(simulate, self.plant, self.policies, self.rows, self.goals, self.p)
        self.assertEqual(a["pos"].shape, (2, 3, 3, 2, 30, 2, 3))
        np.testing.assert_array_equal(a["sign"], [1, -1])
        np.testing.assert_array_equal(a["real_rows"], [0, 1])
        np.testing.assert_array_equal(a["d_goal"], np.full((2, 6), .01))
        for i, g, j, k in np.ndindex(2, 3, 3, 2):
            idx = i, g, j, k
            expected = self.goals[i,g] if g else np.full(6,.01)
            code = 2*self.p[i]-1 if g and j==2 else 0.
            np.testing.assert_array_equal(a["cmd"][idx][8].ravel(), expected*(j+1)+code)
            self.assertEqual(a["pos"][idx][4, 0, 1], .02*self.rows[i]["sign"]*k)

    def test_fail_closed(self):
        def wrong(*args):
            p, cmd, ik, goal = simulate(*args)
            cmd[0] = cmd[-1]
            return p, cmd, ik, goal
        with self.assertRaisesRegex(ValueError, "early command"):
            c.crossed(wrong, self.plant, self.policies, self.rows, self.goals, self.p)
        with self.assertRaises(ValueError):
            c.crossed(simulate, self.plant, self.policies, self.rows, self.goals[:, :2], self.p)
        with self.assertRaisesRegex(ValueError, "endpoint cap"):
            c._targets(np.arange(18).reshape(1, 3, 6), np.ones(1), 1)
        for p in ([.3, .1], [np.nan, .5], [-.2, .4], [1.2, 0], [1]):
            with self.assertRaises(ValueError):
                c._targets(self.goals, p, 2)

    def test_windows(self):
        updates, phase, shift = c._updates([0, 30], [21, 30], 261270)
        np.testing.assert_array_equal(updates, [5, 10, 15, 35, 40, 45])
        np.testing.assert_array_equal(phase, [1, 2, 3, 1, 2, 3])
        self.assertEqual(len(np.unique(shift, axis=0)), 6)
        for bad in ([1], [31], [-1], [0, 0]):
            with self.assertRaises(ValueError):
                c._updates(bad, [21, 30], 261270)

    def test_shared_state_and_label_intervention(self):
        n = 1024
        stub = SimpleNamespace(XYZ=np.array([0, 1, 2, 7, 8, 9]), SCALE=.05, design=design,
                               FIVE=np.array([14, 15, 16, 21, 22, 23]),
                               feature=lambda obs, *_: obs["x"],
                               predict=lambda _, x, s: np.zeros((len(x), 56), "f"))
        fit = dict(x=np.zeros((n+20, 52), "f"), y=np.zeros((n+20, 56), "f"),
                   start=np.zeros((n+20, 2), "f"), sizes=np.array([n+20]))
        goals = np.zeros((n, 3, 6))
        p = np.linspace(0., 1., n)
        goals[:, 1, 0] = .03
        goals[:, 2, 0] = p*.03
        args = (fit, 261270, "fruit", {}, None, np.arange(n), goals, p)
        with patch.dict(sys.modules, head10=stub):
            a, b, y = c.examples(*args)
            fit["y"][:, 14] = .05
            aa, bb, yy = c.examples(*args)
        self.assertEqual(a.shape, (9216, 68))
        self.assertFalse(np.any(fit["x"]))
        np.testing.assert_array_equal(aa, a)
        np.testing.assert_array_equal(bb, b)
        np.testing.assert_allclose(yy[:, 0]-y[:, 0], 1., atol=1.e-6)
        np.testing.assert_array_equal(a[:, :67], b[:, :67])
        np.testing.assert_array_equal(a[:, 67], np.zeros(9216))
        np.testing.assert_array_equal(b[::3, 67], np.zeros(3072))
        for j in (1,2):
            np.testing.assert_allclose(b[j::3,67], np.repeat(2*p-1, 3), atol=1.e-7)
        _, phase, shift = c._updates(np.arange(n),fit["sizes"],261270)
        for j in range(3):
            v = (goals[:,j].repeat(3,axis=0)-shift)/(4-phase[:,None])
            lengths = np.linalg.norm(v.reshape(-1,2,3),axis=2)
            scale = np.minimum(1., .05/lengths).repeat(3,axis=1)
            np.testing.assert_allclose(y[j::3], (-shift-v*scale)/.05, atol=1e-6)

    def test_correction_includes_both_limits(self):
        # First arm saturates before adding the negative residual, second after.
        # Every nontranslation channel of D remains untouched.
        five = np.array([14, 15, 16, 21, 22, 23])
        stub = SimpleNamespace(XYZ=np.array([0,1,2,7,8,9]), design=design, FIVE=five,
                               feature=lambda obs,*_: obs["x"],
                               predict=lambda *_: np.zeros((1,56), "f"))
        calls = []

        def head(x):
            calls.append(x.copy())
            return SimpleNamespace(numpy=lambda: np.array([[-.25,0,0,0,3,4]], "f"))
        model = c.Residual("fruit", {}, None, head)
        model.code = .375
        torch = SimpleNamespace(inference_mode=nullcontext, from_numpy=lambda x:x)
        with patch.dict(sys.modules, head10=stub, torch=torch):
            obs, jaws = np.zeros(52, "f"), np.zeros(2, "f")
            first = model(obs, jaws, 0, None, "guided")
            self.assertFalse(first.any() or calls)
            after = model(obs, jaws, 1, np.array([1.,0,0,0,0,0]), "guided")
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0][0,67], .375)
        np.testing.assert_allclose(after[five], [.0375,0,0,0,.03,.04], atol=1e-7)
        self.assertEqual(model.caps, 1)
        self.assertFalse(np.delete(after, five).any())


if __name__ == "__main__":
    unittest.main()
