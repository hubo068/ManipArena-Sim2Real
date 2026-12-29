"""Synthetic packet, trajectory boundary, budget and abnormal input checks."""
import unittest
import numpy as np
from base07 import CFG, conditions, obs
from train05 import plan, model
from curve07 import clock, anchors, slopes, sample, handoff, jumps, METHODS, KNOTS
from replay07 import packet_scores, fixed
from button07 import adapt
from fallback07 import use_mask


class Design(unittest.TestCase):
    def setUp(self):
        sizes = np.array([36, 21])
        n = sizes.sum()
        t = np.arange(n)-np.repeat(np.cumsum(sizes)-sizes, sizes)
        x = np.zeros((n, 52), "f")
        x[:, 7] = t*.01+np.repeat([.2, 2.], sizes)
        x[:, 33] = .01
        self.z = dict(x=x, sizes=sizes, start=np.zeros((n, 2), "f"))
        self.s = dict(xm=np.zeros(52, "f"), xs=np.ones(52, "f"), rm=np.zeros(2, "f"),
                      rs=np.ones(2, "f"))

    def test_budget_and_dq(self):
        self.assertEqual(33, 3*sum(len(conditions(t)) for t in CFG["tasks"]))
        self.assertEqual(sum(p.numel() for p in model(4).parameters()), 19832)
        self.assertEqual(plan(2, 10).shape, (2400, 256))
        self.z["x"][:, 14:26] = 1
        self.z["x"][:, 40:] = 1
        a = obs(self.z, self.s, "fruit", "dq")
        self.assertFalse(a[:, 14:26].any())
        self.assertTrue((a[:, 40:] == 1).all())
        self.assertFalse(obs(self.z, self.s, "fruit", "ee")[:, 40:].any())

    def test_phase_and_constant_motion(self):
        sched = clock(self.z["sizes"])
        ix, local, lengths, row, units = sched
        np.testing.assert_array_equal(lengths, [52, 30])
        np.testing.assert_array_equal(units[:15], [2,4,6,8,10,12,14,1,3,5,7,9,11,13,15])
        self.assertEqual(units[52], 2)
        self.assertEqual(ix[7], 36)
        p = np.zeros((len(ix), 56), "f")
        p[:, [7, 21, 35, 49]] = [.01, .05, .10, .20]
        for q in packet_scores(self.z, p, sched).values():
            self.assertLess(q["mean"], .001)
            self.assertLess(q["vel_jump"], .001)
            self.assertLess(q["d2_error"], .002)
        for q in fixed(self.z, p, sched).values():
            self.assertLess(q.max(), .002)

    def test_cubic_knots_and_two_sided_tangents(self):
        a = np.random.default_rng(1).normal(size=(3, 5, 6))
        v = slopes(a)
        corr = handoff(a, v, np.array([0, 1, 0]))
        dp, dv = jumps(a, v, np.array([0, 1, 0]), "carry", corr)
        self.assertLess(max(dp.max(), dv.max()), 1e-8)
        for m in ("hermite", "carry", "short"):
            def at(t):
                return sample(a, v, np.arange(3), np.full(3, t), m, corr)
            if m != "hermite":
                np.testing.assert_allclose(at(0.)[1], a[0, 2])
                np.testing.assert_allclose(at(0.)[2], a[2, 0])
            for j in (1, 2, 3):
                t, eps = KNOTS[j], 1e-7
                p = at(t)
                if m == "hermite" or j >= 2:
                    np.testing.assert_allclose(p, a[:, j])
                np.testing.assert_allclose((p-at(t-eps))/eps, (at(t+eps)-p)/eps, atol=1e-5)

    def test_short_fade(self):
        a = np.random.default_rng(7).normal(size=(2, 5, 6))
        v = slopes(a)
        corr = handoff(a, v, np.array([0, 1]))
        def at(t, m="short"):
            return sample(a, v, np.arange(2), np.full(2, t), m, corr)
        eps = 1e-7
        np.testing.assert_allclose(at(2), at(2, "hermite"))
        np.testing.assert_allclose((at(2)-at(2-eps))/eps, (at(2+eps)-at(2))/eps, atol=1e-5)
        np.testing.assert_allclose(((at(eps)-at(0))/eps)[1], v[0, 2], atol=1e-5)

    def test_fallback_is_causal(self):
        v, _ = adapt(self.z, "guard", "step")
        g = use_mask(v)
        self.assertFalse(g[8])
        self.assertTrue(g[9])
        self.assertFalse(g[36])
        self.z["x"][15:, [6, 13]] = .7
        b, _ = adapt(self.z, "guard", "step")
        np.testing.assert_array_equal(g[:15], use_mask(b)[:15])
