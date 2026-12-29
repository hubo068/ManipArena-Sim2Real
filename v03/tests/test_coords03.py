import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from coords03 import align_proprioception, convert, fk, solve, tr
from study03 import Episode, allocate


class Coordinates(unittest.TestCase):
    def test_joint_anchor_and_axis(self):
        joint = dict(kind="PhysicsRevoluteJoint", axis="Z",
                     a=([1, 0, 0], [0, 0, 0, 1]), b=([0, 1, 0], [0, 0, 0, 1]))
        v = fk([joint], [[0.], [np.pi/2]])
        np.testing.assert_allclose(v[:, :3, 3], [[1, -1, 0], [2, 0, 0]], atol=1e-12)
        with self.assertRaises(ValueError):
            fk([joint], [[0., 0.]])

    def test_fit_and_inverse(self):
        rng = np.random.default_rng(39)
        p = rng.normal(size=(100, 3))
        r = Rotation.random(100, random_state=rng).as_matrix()
        axes = Rotation.from_rotvec([.3, .05, -.12]).as_matrix()
        d = np.array([0., -.02, .04])
        p0, r0 = p[0], r[0]
        pos = (p + r @ d - p0 - r0 @ d) @ axes.T
        ori = axes @ (r @ r0.T) @ axes.T
        a, b, _ = solve(p, r, p0, r0, pos, ori)
        np.testing.assert_allclose(a, axes, atol=1e-12)
        np.testing.assert_allclose(b, d, atol=1e-12)
        back = convert(pos, ori, p0, r0, a, b, inverse=True)
        for actual, expected in zip(back, (p, r)):
            np.testing.assert_allclose(actual, expected, atol=1e-12)
        with self.assertRaises(ValueError):
            convert(p, r, p0, r0, -axes, d)
        with self.assertRaises(ValueError):
            solve(p, r*0+r0, p0, r0, pos, ori)

    def test_lag_is_not_a_whole_row_shift(self):
        s = np.arange(140).reshape(5, 28)
        z = align_proprioception(s, "new")
        np.testing.assert_array_equal(z[:, :14], s[1:, :14])
        np.testing.assert_array_equal(z[:, [20, 27]], s[1:, [20, 27]])
        np.testing.assert_array_equal(z[:, 14:20], s[:-1, 14:20])
        np.testing.assert_array_equal(z[:, 21:27], s[:-1, 21:27])
        np.testing.assert_array_equal(align_proprioception(s, "real"), s)

    def test_split_is_whole_and_order_independent(self):
        records = [Episode("buttons", "new", i, i % 2, "early", np.zeros((7, 28))) for i in range(21)]
        f = lambda r: [(e.number, e.fold) for e in allocate(r)]
        self.assertEqual(f(records), f(records[::-1]))
        self.assertEqual(len({j for j, fold in f(records) if fold == "check"}), 4)
        with self.assertRaises(ValueError):
            allocate(records[:4])
