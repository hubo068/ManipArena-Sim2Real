import unittest
import numpy as np
from curve07 import clock, slopes, sample, handoff
from stream08 import schedule, curves, follower, splice, fade, evaluate


class StreamTest(unittest.TestCase):
    def setUp(self):
        self.grid = clock(np.array([146, 101, 6]))
        self.p = np.random.default_rng(3).normal(size=(len(self.grid[0]), 5, 6))
        self.v = slopes(self.p)

    def test_ideal_reproduces_previous(self):
        _, local, _, row, u = self.grid
        q = schedule(self.grid, "ideal")
        np.testing.assert_array_equal(q["active"], row)
        for name, cmd, _, _ in curves(self.p, self.v, q):
            ref = sample(self.p, self.v, row, u/3., {"0": "linear", "2": "short", "5": "carry"}[name],
                         handoff(self.p, self.v, local))
            np.testing.assert_allclose(cmd, ref, atol=1e-12)

    def test_loss_and_delay(self):
        _, local, lengths, row, u = self.grid
        for name in ("late", "loss", "mixed"):
            q = schedule(self.grid, name)
            self.assertFalse((q["arrive"][q["k"]] >= 15*row+u).any())
            self.assertEqual(len(local)-len(q["take"]), 0 if name == "late" else 4)
            self.assertTrue(np.all(local[q["active"][lengths.cumsum()-lengths]] == 0))
            for method, cmd, p, v in curves(self.p, self.v, q):
                self.assertTrue(np.isfinite(cmd).all())
                if method != "0":
                    self.assertLess(p.max(), 1e-9)
                    self.assertLess(v.max(), 1e-8)

    def test_future_and_lost_packets_invisible(self):
        q = schedule(self.grid, "mixed")
        p = self.p.copy()
        p[9] += 100
        p[12:] -= 20
        before = (self.grid[3]*15+self.grid[4]) <= 180
        for a, b in zip(curves(self.p, self.v, q), curves(p, slopes(p), q)):
            np.testing.assert_array_equal(a[1][before], b[1][before])

    def test_overlap_matches_previous_residual(self):
        q = schedule(self.grid, "mixed")
        dp, dv = splice(self.p, self.v, q, 5)[:2]
        prev, curr = np.array([2]), np.array([3])
        a = q["arrive"]
        left, right = (a[curr]-30)/3, np.array([0.])
        for u, b, y, off in zip(evaluate(self.p, self.v, prev, left),
                                 fade(dp[prev], dv[prev], (a[curr]-a[prev])/3., 5),
                                 evaluate(self.p, self.v, curr, right), (dp[curr], dv[curr])):
            np.testing.assert_allclose(u+b, y+off)

    def test_lag_resets(self):
        y = follower(np.zeros((4, 6)), np.array([[3.]*6, [6.]*6]), [2, 2])
        np.testing.assert_allclose(y[:, 0], [2, 4/3, 4, 8/3])
