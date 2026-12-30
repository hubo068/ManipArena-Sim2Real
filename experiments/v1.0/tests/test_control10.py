"""Synthetic regression without demonstration files or a physics renderer."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from feedback09 import XYZ, rollout as replay09
from control10 import SCHEMES, rollout


class Slide:
    def __init__(self):
        self.d = SimpleNamespace(qvel=np.zeros(12))
        self.m, self._mj = object(), Mock()

    def reset(self, q):
        self.q = q.copy()
        self.p = np.zeros((2, 3))
        self.r = np.repeat(np.eye(3)[None], 2, axis=0)
        self.inputs = []
        self.d.qvel.fill(0.)

    def observe(self):
        return self.q.copy(), self.p.copy(), self.r.copy()

    def half(self):
        return self.q.copy(), self.mid.copy(), self.r.copy()

    def step(self, xyz, rot):
        self.inputs.append(xyz.copy())
        self.mid = (self.p+xyz)*.5
        self.p, self.r = xyz.copy(), rot.copy()
        return len(self.inputs) % 10 == 0


class Control(unittest.TestCase):
    def setUp(self):
        self.first = np.linspace(-.02, .02, 52, dtype=np.float32)
        self.start = np.zeros(2)
        self.y = np.linspace(-.04, .04, 56, dtype=np.float32)

    def test_exact_v09_regression(self):
        def pred(x, jaws, *args):
            return self.y + .3*x[0]
        for mode in ("one", "smooth"):
            a = replay09(Slide(), self.first, self.start, pred, mode, [1, .5, 0, 0], 1000.)
            b = rollout(Slide(), self.first, self.start, pred, mode, 0)
            for old, new in zip(a[:3], b[:3]):
                np.testing.assert_array_equal(old, new)
            self.assertEqual(b[2], 3)

    def test_frozen_endpoint(self):
        goal0 = self.first[XYZ].astype(float)+self.y[[42, 43, 44, 49, 50, 51]]
        for mode in SCHEMES:
            plant = Slide()
            calls = []
            def pred(x, start, phase, goal, policy):
                self.assertEqual(policy, mode)
                calls.append((phase, len(plant.inputs)))
                if phase == 0:
                    self.assertIsNone(goal)
                else:
                    np.testing.assert_array_equal(goal, goal0)
                    goal[:] = 1000.
                return self.y + phase*.01
            pos, cmd, _, goal = rollout(plant, self.first, self.start, pred, mode, 0)
            np.testing.assert_array_equal(goal, goal0)
            self.assertEqual(calls, [(0, 0)] if mode == "one" else
                             [(0, 0), (1, 8), (2, 15), (3, 23)])
            self.assertEqual(pos.shape, cmd.shape)
            self.assertEqual(pos.shape, (30, 2, 3))

    def test_disturbance_on_plant_only_and_half_tick_feedback(self):
        first = np.zeros(52)
        for sign in (-1, 1):
            plant, seen = Slide(), []
            def pred(x, *args):
                seen.append(x.copy())
                return np.zeros(56)
            pos, cmd, _, goal = rollout(plant, first, self.start, pred, "guided", sign)
            shifts = np.zeros_like(cmd)
            shifts[4:8, :, 1] = [.02*sign, -.02*sign]
            np.testing.assert_allclose(pos-cmd, shifts, atol=1e-12)
            np.testing.assert_array_equal(cmd[:8], np.zeros((8, 2, 3)))
            np.testing.assert_allclose(seen[1][[1, 8]], shifts[7, :, 1], atol=1e-8)
            np.testing.assert_array_equal(goal, np.zeros(6))

    def test_reset_velocity_and_input_contract(self):
        plant = Slide()
        for warm in (True, False):
            rollout(plant, self.first, self.start, lambda *args: self.y, "one", 0, warm)
            if warm:
                np.testing.assert_allclose(plant.d.qvel, 20.*self.first[40:52])
                plant._mj.mj_forward.assert_called_once_with(plant.m, plant.d)
            else:
                np.testing.assert_array_equal(plant.d.qvel, np.zeros(12))
        for mode, noise, y in (("logged", 0, self.y), ("one", 2, self.y),
                               ("blind", 0, np.zeros(7)), ("smooth", 0, np.full(56, np.nan))):
            with self.assertRaises(ValueError):
                rollout(plant, self.first, self.start, lambda *args: y, mode, noise)
