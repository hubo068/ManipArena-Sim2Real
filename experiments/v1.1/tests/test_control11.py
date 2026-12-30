"""Synthetic goal routing, trial pairing and prefix invariants. No device or dataset."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from control11 import CASES, METHODS, crossed, first_origin, with_goal


class StubPolicy:
    def __call__(self, x, start, phase, supplied, mode):
        self.timer.append(.01)
        out = np.zeros(56)
        if phase:
            out[:6] = supplied * (1 if mode == METHODS[0] else 2)
        else:
            if supplied is not None:
                raise AssertionError("endpoint entered first packet")
            out[42:48] = .25
        return out


def simulate(plant, x, start, callback, mode, sign):
    plant.d.time = 1.
    cmd = np.zeros((30, 2, 3))
    goal = callback(x, start, 0, None, mode)[42:48]
    for phase, (a, b) in enumerate(((8, 15), (15, 23), (23, 30)), 1):
        cmd[a:b] = callback(x, start, phase, goal, mode)[:6].reshape(2, 3)
    pos = cmd.copy()
    pos[4:8, :, 1] += np.array([.02, -.02])*sign
    return pos, cmd, 1, goal


class Control11(unittest.TestCase):
    def setUp(self):
        self.plant = SimpleNamespace(d=SimpleNamespace(time=0.))
        self.policy = StubPolicy()
        self.rows = [dict(main=dict(x=np.zeros(52), start=np.zeros(2), row=i), sign=s)
                     for i, s in enumerate((1, -1))]
        self.goals = np.arange(24, dtype=float).reshape(2, 2, 6)/100.

    def test_goal_only_at_feedback(self):
        seen = []

        def track(x, start, phase, goal, mode):
            seen.append(None if goal is None else goal.copy())
            if goal is not None:
                goal[:] = 999
            return phase

        original = np.arange(6, dtype=float)
        router = with_goal(track, original)
        original[:] = -1
        for phase in range(4):
            router(None, None, phase, original if phase else None, METHODS[1])
        self.assertIsNone(seen[0])
        np.testing.assert_array_equal(seen[1:], np.tile(np.arange(6), (3, 1)))
        with self.assertRaises(ValueError):
            router(None, None, 0, original, METHODS[0])
        for bad in (np.ones(5), np.full(6, np.nan)):
            with self.assertRaises(ValueError):
                with_goal(track, bad)

    def test_factors_and_causality(self):
        data = crossed(simulate, self.plant, self.policy, self.rows, self.goals)
        self.assertEqual(data["pos"].shape, (2, 2, 2, 2, 30, 2, 3))
        self.assertEqual(data["timer_ms"].shape, (2, 2, 2, 2, 4))
        np.testing.assert_array_equal(data["d_goal"], np.full((2, 6), .25))
        np.testing.assert_array_equal(data["sign"], [1, -1])
        np.testing.assert_array_equal(data["real_rows"], [0, 1])
        for i, g, j, k in np.ndindex(2, 2, 2, 2):
            idx = i, g, j, k
            np.testing.assert_array_equal(data["cmd"][idx][8].ravel(), self.goals[i, g]*(j+1))
            self.assertEqual(data["pos"][idx][4, 0, 1], .02*self.rows[i]["sign"]*k)

    def test_early_response_rejected(self):
        def wrong(*args):
            p, c, ik, d = simulate(*args)
            c[0] = c[-1]
            return p, c, ik, d
        with self.assertRaisesRegex(ValueError, "changed first command"):
            crossed(wrong, self.plant, self.policy, self.rows, self.goals)

    def test_baseline_and_changed_archive(self):
        labels = [(c, m) for c in CASES for m in METHODS]
        ref = crossed(simulate, self.plant, self.policy, self.rows, np.full_like(self.goals, .25))
        traces = np.stack([np.stack([ref[name][0, 0, j, k] for name in ("pos", "cmd")])
                           for k, j in np.ndindex(2, 2)])
        pos, cmd = first_origin(simulate, self.plant, self.policy, self.rows[0], labels, traces)
        for actual, name in ((pos, "pos"), (cmd, "cmd")):
            np.testing.assert_array_equal(actual, ref[name][0, 0])
        traces[1, 0, -1, 0, 0] += .001
        with self.assertRaisesRegex(ValueError, "trajectory mismatch"):
            first_origin(simulate, self.plant, self.policy, self.rows[0], labels, traces)


if __name__ == "__main__":
    unittest.main()
