"""Synthetic geometry only. No recordings or cached USD data are read."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from coords03 import fk, SIDES
from plant09 import Plant, HZ, MAX_DELTA, ROT_WEIGHT, _controlled_step, xml


def pair(xyz, angles):
    return [xyz, Rotation.from_euler("xyz", angles).as_quat().tolist()]


def joint(axis, xyz, angles):
    rec = dict(a=pair(xyz, angles), b=pair([.01, -.005, .002], [.07, .02, -.04]))
    if axis is not None:
        rec.update(kind="PhysicsRevoluteJoint", axis=axis)
    else:
        rec.update(kind="PhysicsFixedJoint")
    return rec


def arms():
    chains = {}
    for s, side in zip((-1, 1), SIDES):
        chain = [joint(None, [.4*s, -.2, .1], [.1, .3, .25*s])]
        for i, axis in enumerate("ZYYXZX"):
            chain.append(joint(axis, [.09, .007, .02], [.05*s, -.07, .018]))
            if i == 2:
                chain.append(joint(None, [.03, .01, .02], [.15, -.20, .01]))
        chain.append(joint(None, [.04, .0, .08], [-.08, .0, -.3]))
        chains[side+"_arm"] = chain
    return chains


def expected(chains, q):
    both = np.stack([fk(chains[side+"_arm"], row[None])[0]
                     for side, row in zip(SIDES, q.reshape(2, 6))])
    return both[:, :3, 3], both[:, :3, :3]


def residual(state, p, r):
    _, x, a = state
    diff = Rotation.from_matrix(r @ a.transpose(0, 2, 1)).magnitude()
    return np.linalg.norm(x-p) + ROT_WEIGHT*np.linalg.norm(diff)


class DualPlant(unittest.TestCase):
    def setUp(self):
        self.chains = arms()
        self.plant = Plant(self.chains)
        self.q = np.random.default_rng(901).uniform(-.6, .6, 12)
        self.plant.reset(self.q)

    def check_fk(self, state):
        q, x, r = state
        p, a = expected(self.chains, q)
        np.testing.assert_allclose(x, p, atol=2e-10, rtol=0)
        np.testing.assert_allclose(r, a, atol=2e-10, rtol=0)

    def test_fk_half_end_and_clock(self):
        for q in (np.zeros(12), self.q, -2*self.q):
            self.plant.reset(q)
            self.check_fk(self.plant.observe())
            self.plant.step(*expected(self.chains, q+.03))
            self.check_fk(self.plant.half())
            self.check_fk(self.plant.observe())
            self.assertAlmostEqual(self.plant.d.time, 1/HZ)
            self.assertGreater(np.linalg.norm(self.plant.half()[0]-q), 1e-6)
            self.assertGreater(np.linalg.norm(self.plant.observe()[0]-self.plant.half()[0]), 1e-6)

    def test_tracking_and_side_isolation(self):
        goal = self.q.copy()
        goal[0] += .04
        p, r = expected(self.chains, goal)
        before = residual(self.plant.observe(), p, r)
        for _ in range(10):
            self.plant.step(p, r)
        after = self.plant.observe()
        self.assertLess(residual(after, p, r), .5*before)
        np.testing.assert_allclose(after[0][6:], self.q[6:], atol=1e-10, rtol=0)

    def test_limits_apply_to_reference(self):
        target = self.plant.observe()
        target[1][:, 1] += 10
        self.assertTrue(self.plant.step(target[1], target[2]))
        self.assertAlmostEqual(np.max(abs(self.plant.d.ctrl-self.q)), MAX_DELTA)
        jac = np.stack([np.eye(6), np.zeros((6, 6))])
        step, clipped = _controlled_step(jac, np.ones((2, 6)))
        self.assertTrue(clipped)
        np.testing.assert_allclose(step[0], MAX_DELTA)
        np.testing.assert_array_equal(step[1], np.zeros(6))

    def test_reset_and_copies(self):
        start = self.plant.observe()
        self.assertFalse(self.plant.step(*start[1:]))
        self.plant.half()[0][:] = 3
        self.plant.observe()[1][:] = 5
        np.testing.assert_allclose(self.plant.half()[0], self.q, atol=1e-12)
        self.check_fk(self.plant.observe())
        self.plant.reset(self.q)
        with self.assertRaises(RuntimeError):
            self.plant.half()
        self.assertEqual(self.plant.d.time, 0.)
        np.testing.assert_array_equal(self.plant.d.qvel, np.zeros(12))

    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.plant.reset(np.full(12, np.nan))
        _, p, r = self.plant.observe()
        r[0] *= -1
        with self.assertRaises(ValueError):
            self.plant.step(p, r)
        self.chains["right_arm"].pop(1)
        with self.assertRaises(ValueError):
            xml(self.chains)
