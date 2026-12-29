import unittest
import numpy as np
from sampler09 import weighted, stats
from evaluate09 import block_masks


class Sampling(unittest.TestCase):
    def test_reproducible_and_conditioned_on_motion(self):
        desc = (np.tile(np.arange(3), 40), np.repeat([1, 100], 60), 3)
        u = np.random.default_rng(1).integers(0, 120, size=(100, 256))
        a = weighted(u, 7, "rare", desc, 64)
        b = weighted(u, 7, "placebo", desc, 64)
        np.testing.assert_array_equal(a, weighted(u, 7, "rare", desc, 64))
        for x in (a, b):
            np.testing.assert_array_equal(x[:, :-64], u[:, :-64])
            np.testing.assert_array_equal(desc[0][x], desc[0][u])
        self.assertGreater(stats(a, desc)["rare_pct"], stats(b, desc)["rare_pct"]+5)

    def test_episode_transition(self):
        x = np.array([False, True, True, True, True, False])
        m = block_masks(dict(tail=x, slow=x, mid=~x, fast=x & False), np.array([3, 3]))
        np.testing.assert_array_equal(np.flatnonzero(m["onset"]), [1, 3])
        np.testing.assert_array_equal(np.flatnonzero(m["sustained"]), [2, 4])
        np.testing.assert_array_equal(m["first"] ^ m["second"], x)
