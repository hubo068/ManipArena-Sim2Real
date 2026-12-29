import unittest
import numpy as np
from numpy.testing import assert_allclose
from bridge06 import dense


def trajectory(n, velocity, quad=0.):
    t = np.arange(n)
    arr = np.zeros((n, 4, 14), dtype=np.float32)
    for i, h in enumerate((1, 5, 10, 20)):
        arr[:, i, 0] = velocity*h + quad*((t+h)**2-t**2)
    return arr.reshape(n, 56)


class DenseTest(unittest.TestCase):
    def test_boundaries_and_chunks(self):
        sizes = np.array([19, 20, 7, 2070, 2])
        y = np.vstack([trajectory(n, (i-2)/64) for i, n in enumerate(sizes)])
        z = dict(sizes=sizes, y=y)
        r = dense(z, y, y)
        self.assertEqual((r["n"], r["windows"], r["skipped"]), (2, 2052, 3))
        for stats in r["methods"].values():
            self.assertEqual(stats["curve"].shape, (2, 20))
            self.assertEqual(stats["kink"].shape, (2, 2))
            assert_allclose(stats["curve"], 0., atol=1e-10)
            assert_allclose(stats["kink"], 0., atol=1e-10)
        z = dict(sizes=[3, 16], y=y[:19])
        empty = dense(z, y[:19], y[:19])
        self.assertEqual((empty["n"], empty["skipped"], empty["windows"]), (0, 2, 0))

    def test_switch_geometry(self):
        y, v = trajectory(20, 0.), trajectory(20, 1/64)
        p = 2*v
        # Only the initial forecast can affect the sole eligible start.
        p[1:] = -1
        r = dense(dict(sizes=[20], y=y), p, v)["methods"]
        unit = 1000/64
        assert_allclose(r["model"]["curve"][0], 2*unit*np.arange(1, 21))
        assert_allclose(r["cv"]["curve"][0], unit*np.arange(1, 21))
        assert_allclose(r["hard"]["curve"][0, [0, 1, 4, 9, 19]], unit*np.array([1, 3.25, 10, 20, 40]))
        assert_allclose(r["blend"]["curve"][0, [0, 1, 4, 9, 19]], unit*np.array([1, 2.625, 7.5, 20, 40]))
        assert_allclose(r["hard"]["kink"][0], unit*np.array([1.25, .25]))
        assert_allclose(r["blend"]["kink"][0], unit*np.array([.625, .875]))

    def test_dense_truth_and_larger_arm(self):
        y = trajectory(21, 0., 1/256)
        r = dense(dict(sizes=[21], y=y), y, y)["methods"]["model"]
        assert_allclose(r["curve"][0, [0, 4, 9, 19]], 0., atol=1e-10)
        # Quadratic motion has a 3-unit interpolation residual at h=2.
        assert_allclose(r["curve"][0, 1], 3000/256)
        assert_allclose(r["kink"][0], np.array([3, 7])*1000/256)
        p = y.copy().reshape(-1, 4, 14)
        p[:, :, 1] = 4/256
        p[:, :, 7:9] = np.array([3, 4])/256
        p[:, :, 13] = 100
        a = dense(dict(sizes=[21], y=y), p.reshape(-1, 56), y)
        assert_allclose(a["methods"]["model"]["curve"][0, 0], 5000/256)

    def test_invalid_series(self):
        y = trajectory(20, .125)
        for sizes in ([19], [20.], [0, 20]):
            with self.assertRaises(ValueError):
                dense(dict(sizes=sizes, y=y), y, y)
        z = dict(sizes=[20], y=y)
        with self.assertRaises(ValueError):
            dense(z, y[:19], y)
        y[0, 14] += .25
        with self.assertRaises(ValueError):
            dense(z, y, y)
