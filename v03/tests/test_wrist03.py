"""Synthetic wrist correspondences, no images or experiment files."""
from types import SimpleNamespace
import unittest
import numpy as np

import wrist03 as w


K = np.array([280., 285., 320., 240., -.008, .012, -.021, .008])


def experiment():
    rng = np.random.default_rng(103)
    n = 90
    pose = np.tile(np.eye(4), (n, 3, 1, 1))
    angle = rng.uniform(-.1, .1, (n, 3, 3))
    for i, (u, v) in enumerate([(0, 1), (1, 2), (2, 0)]):
        rot = np.tile(np.eye(3), (n, 3, 1, 1))
        rot[..., u, u] = rot[..., v, v] = np.cos(angle[..., i])
        rot[..., u, v] = np.sin(angle[..., i])
        rot[..., v, u] = -rot[..., u, v]
        pose[..., :3, :3] = pose[..., :3, :3] @ rot
    pose[:, 1, 0, 3] = .03
    pose[:, 2, 1, 3] = -.03
    hand = np.eye(4)
    hand[:3, 3] = [.004, -.003, .001]
    world = rng.uniform([-.2, -.2, .4], [.2, .2, .8], (n, 1, 3))
    cam = pose @ hand
    x = w.mv(cam[:, :, :3, :3].swapaxes(-2, -1), world - cam[:, :, :3, 3])
    return pose, hand, w.project(x, K)


class WristTest(unittest.TestCase):
    def test_fisheye(self):
        uv = np.array([[320., 240.], [20., 60.], [330., 355.], [633., 460.]])
        xyz = w.rays(uv, K)
        np.testing.assert_allclose(np.linalg.norm(xyz, axis=-1), 1.)
        np.testing.assert_allclose(w.project(xyz, K), uv, atol=1.e-9)

    def test_third_view_is_independent(self):
        pose, hand, pts = experiment()
        data = w.prepare(pose, pts, K)
        self.assertLess(np.max(np.abs(w.epipolar(data, hand))), 1.e-7)
        self.assertGreater(np.median(np.abs(w.epipolar(data, np.eye(4)))), .01)
        offset = pts.copy()
        offset[:, 2] += [3., 4.]
        shifted = w.prepare(pose, offset, K)
        np.testing.assert_array_equal(w.epipolar(data, hand), w.epipolar(shifted, hand))
        err, valid = w.reprojection(shifted, hand)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(err, 5., atol=1.e-7)

    def test_parallel_rays(self):
        pts = np.tile([320., 240.], (3, 3, 1))
        data = w.prepare(np.tile(np.eye(4), (3, 3, 1, 1)), pts, K)
        self.assertFalse(w.reprojection(data, np.eye(4))[1].any())

    def test_fit_recovers_offset(self):
        try:
            import scipy
        except ImportError:
            self.skipTest("SciPy unavailable")
        pose, hand, pts = experiment()
        adjusted, info = w.solve(w.prepare(pose, pts, K), np.eye(4))
        self.assertTrue(info["converged"])
        np.testing.assert_allclose(adjusted, hand, atol=1.e-6)

    def test_motion_selection(self):
        pose = np.tile(np.eye(4), (60, 1, 1))
        self.assertFalse(w.choose(pose, np.eye(4)))
        pose[:, 0, 3] = .01 * np.arange(60)
        windows = w.choose(pose, np.eye(4))
        self.assertEqual(len(windows), 5)
        self.assertTrue(np.all(np.diff(windows) == 2))
        rows = [SimpleNamespace(task="fruit", domain="real", number=i) for i in range(15)]
        self.assertEqual(w.select(rows, 4), w.select(rows[::-1], 4))
