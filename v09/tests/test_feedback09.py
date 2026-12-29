import unittest
import numpy as np
from feedback09 import rollout, times, observe, SCHEMES
from loop09 import select, reference


class Slide:
    def reset(self, q):
        self.x = np.zeros((2, 3))
        self.r = np.repeat(np.eye(3)[None], 2, 0)

    def observe(self):
        return np.zeros(12), self.x.copy(), self.r.copy()

    def step(self, x, r):
        self.mid = self.x+.25*(x-self.x)
        self.x += .5*(x-self.x)
        self.r = r.copy()
        return False

    def half(self):
        return np.zeros(12), self.mid.copy(), self.r.copy()


class Feedback(unittest.TestCase):
    def test_timing(self):
        for name in SCHEMES:
            plan = times(name)
            self.assertEqual(plan[0], (0, 0))
            self.assertTrue(all(origin <= arrived and arrived % 2 == 0 for origin, arrived in plan))
        self.assertEqual(times("repair"), [(0, 0), (45, 50)])
        lengths = np.arange(21, 50)
        ix = select(lengths)
        self.assertTrue(np.all((ix >= lengths.cumsum()-lengths) & (ix+20 < lengths.cumsum())))
        x = np.zeros((21, 52))
        x[:, 0] = np.arange(21)*.003
        np.testing.assert_allclose(reference(x)[:, 0, 0], np.arange(1, 31)*.002)

    def test_only_logged_reads_later_rows(self):
        x = np.zeros((21, 52))
        x[1:, 0] = .8
        def collect(mode):
            seen = []
            def infer(z, start, name):
                seen.append(z.copy())
                y = np.zeros((4, 2, 7))
                y[:, :, 0] = .03
                return y.ravel()
            out = rollout(Slide(), x[0], np.zeros(2), infer, mode, [1, .5, 0, 0], 50,
                          x if mode == "logged" else None)
            return seen, out
        a, _ = collect("logged")
        b, v = collect("dq")
        self.assertEqual(a[1][0], .8)
        self.assertGreater(b[1][0], 0)
        # Second observation is at 15/60 s, its prior at 12/60 s.
        self.assertAlmostEqual(b[1][0], .5*(v[0][6, 0, 0]+v[0][7, 0, 0]), places=7)
        self.assertAlmostEqual(b[1][26], b[1][0]-v[0][5, 0, 0], places=7)
        self.assertEqual(len(collect("one")[0]), 1)
        a, out = collect("limit")
        self.assertEqual(len(a), 2)
        self.assertGreater(out[3], 0)
        self.assertLessEqual(np.max(np.abs(np.diff(out[1], axis=0))), .05/30+1e-9)

    def test_wrap(self):
        r = np.repeat(np.eye(3)[None], 2, 0)
        zero = np.zeros((2, 3))
        x = observe((-3.14*np.ones(12), zero, r, np.zeros(2)),
                    (3.14*np.ones(12), zero, r, np.zeros(2)))
        np.testing.assert_allclose(x[40:], 2*np.pi-6.28, atol=1e-7)
