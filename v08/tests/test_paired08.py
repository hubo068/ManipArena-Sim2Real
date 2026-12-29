"""Synthetic checks for paired, crossed bootstrap summaries."""
import json
import unittest
import numpy as np
from paired08 import paired


class Paired(unittest.TestCase):
    def test_cartesian_reference_across_chunks(self):
        # A small independent, literal Cartesian bootstrap, including duplicates.
        s, n, reps = 7, 241, 301
        rng = np.random.default_rng(81)
        a, b = rng.random((2, s, n))
        actual = paired(a, b, seed=40, reps=reps)
        rs, re = [np.random.default_rng(c) for c in np.random.SeedSequence(40).spawn(2)]
        rows = rs.integers(s, size=(reps, s))
        cols = re.integers(n, size=(reps, n))
        crossed, conditional = [], []
        for i, j in zip(rows, cols):
            crossed.append((a[np.ix_(i, j)]-b[np.ix_(i, j)]).mean())
            conditional.append((a[:, j]-b[:, j]).mean())
        for k, samples in (("ci", crossed), ("episode_ci", conditional)):
            np.testing.assert_allclose(actual[k], np.percentile(samples, [2.5, 97.5]))
        self.assertEqual(actual, paired(a, b, seed=40, reps=reps))
        self.assertEqual(json.loads(json.dumps(actual, allow_nan=False)), actual)

    def test_summary_ties_and_loo(self):
        a = [[1, 3, 2, 2], [0, 4, 2, 2], [2, 2, 2, 2]]
        b = np.full((3, 4), 2)
        b[1, 1] = 3
        r = paired(a, b)
        self.assertAlmostEqual(r["a"], 2)
        self.assertAlmostEqual(r["b"], 2+1/12)
        self.assertAlmostEqual(r["diff"], -1/12)
        self.assertEqual(r["seeds"], [0., -.25, 0.])
        self.assertEqual(r["seed_win"], 1)
        self.assertEqual(r["win"], 25.)
        self.assertEqual(r["loo"], [-.125, 0.])
        self.assertEqual(paired(b, b)["ci"], [0., 0.])

    def test_seed_variation_and_pairing(self):
        a = np.arange(10).reshape(10, 1)
        b = np.full_like(a, 4)
        r = paired(a, b)
        self.assertEqual(r["episode_ci"], [.5, .5])
        self.assertLess(r["ci"][0], 0)
        self.assertGreater(r["ci"][1], 0)
        swapped = paired(b, a)
        np.testing.assert_allclose(swapped["ci"], -np.array(r["ci"])[::-1])
        fixed = paired(a, a+2)
        np.testing.assert_allclose(fixed["ci"], [-2., -2.])
        self.assertEqual(fixed["win"], 100.)

    def test_invalid_inputs(self):
        good = np.ones((7, 2))
        for bad in (good.T, good[:1], good[:, :0], -good, good*np.nan, good*np.inf,
                    good.astype(complex), good.ravel(), good.astype(bool)):
            with self.assertRaises(ValueError):
                paired(good, bad)
        for opts in (dict(seed=True), dict(seed=-1), dict(reps=0), dict(reps=3.1)):
            with self.assertRaises(ValueError):
                paired(good, good, **opts)
