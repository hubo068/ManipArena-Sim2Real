"""Synthetic interventions. No physics, checkpoint training or demonstration I/O."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

import numpy as np

EX = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(EX/v/"src") for v in ("v1.2", "v1.1")]
import control12 as c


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
        return supplied*self.factor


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


class Control12(unittest.TestCase):
    def setUp(self):
        self.plant = SimpleNamespace(d=SimpleNamespace(time=0.))
        self.policies = {m: Policy(i+1) for i, m in enumerate(c.METHODS)}
        self.rows = [dict(main=dict(x=np.zeros(52), start=np.zeros(2), row=i), sign=s)
                     for i, s in enumerate((1, -1))]
        self.goals = np.arange(36, dtype=float).reshape(2, 3, 6)/1000.

    def test_crossed_grid(self):
        a = c.crossed(simulate, self.plant, self.policies, self.rows, self.goals)
        self.assertEqual(a["pos"].shape, (2, 3, 3, 2, 30, 2, 3))
        np.testing.assert_array_equal(a["sign"], [1, -1])
        np.testing.assert_array_equal(a["real_rows"], [0, 1])
        np.testing.assert_array_equal(a["d_goal"], np.full((2, 6), .01))
        for i, g, j, k in np.ndindex(2, 3, 3, 2):
            idx = i, g, j, k
            np.testing.assert_array_equal(a["cmd"][idx][8].ravel(), self.goals[i, g]*(j+1))
            self.assertEqual(a["pos"][idx][4, 0, 1], .02*self.rows[i]["sign"]*k)

    def test_fail_closed(self):
        def wrong(*args):
            p, cmd, ik, goal = simulate(*args)
            cmd[0] = cmd[-1]
            return p, cmd, ik, goal
        with self.assertRaisesRegex(ValueError, "early command"):
            c.crossed(wrong, self.plant, self.policies, self.rows, self.goals)
        with self.assertRaises(ValueError):
            c.crossed(simulate, self.plant, self.policies, self.rows, self.goals[:, :2])
        with self.assertRaisesRegex(ValueError, "endpoint cap"):
            c._targets(np.arange(24).reshape(1, 4, 6), 1)

    def test_windows(self):
        updates, phase, shift = c._updates([0, 30], [21, 30], 261270)
        np.testing.assert_array_equal(updates, [5, 10, 15, 35, 40, 45])
        np.testing.assert_array_equal(phase, [1, 2, 3, 1, 2, 3])
        self.assertEqual(len(np.unique(shift, axis=0)), 6)
        for bad in ([1], [31], [-1], [0, 0]):
            with self.assertRaises(ValueError):
                c._updates(bad, [21, 30], 261270)

    def test_shared_state_and_label_intervention(self):
        n = 2048
        stub = SimpleNamespace(XYZ=np.array([0, 1, 2, 7, 8, 9]), SCALE=.05, design=design,
                               FIVE=np.array([14, 15, 16, 21, 22, 23]),
                               feature=lambda obs, *_: obs["x"],
                               predict=lambda _, x, s: np.zeros((len(x), 56), "f"))
        fit = dict(x=np.zeros((n+20, 52), "f"), y=np.zeros((n+20, 56), "f"),
                   start=np.zeros((n+20, 2), "f"), sizes=np.array([n+20]))
        goals = np.zeros((n, 4, 6))
        goals[:, :, 0] = np.arange(4)*.01
        args = (fit, 261270, "fruit", {}, None, np.arange(n), goals)
        with patch.dict(sys.modules, head10=stub):
            a, b, y = c.examples(*args)
            fit["y"][:, 14] = .05
            aa, bb, yy = c.examples(*args)
        self.assertEqual(a.shape, (18432, 67))
        self.assertFalse(np.any(fit["x"]))
        np.testing.assert_array_equal(aa, a)
        np.testing.assert_array_equal(bb, b)
        np.testing.assert_allclose(yy[:, 0]-y[:, 0], 1., atol=1.e-6)
        np.testing.assert_array_equal(a[:, :58], b[:, :58])
        np.testing.assert_array_equal(a[:, 64:], b[:, 64:])
        np.testing.assert_array_equal(y[::3], y[2::3])
        np.testing.assert_allclose(b[:, 58]-a[:, 58], np.tile([1, 2, 3], n*3)/15,
                                   atol=1.e-7)


if __name__ == "__main__":
    unittest.main()
