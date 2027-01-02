"""No device, models or physical trajectories in these fixtures."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flow
from plant27 import _commands, _refresh, _injection, measure, ORIGIN, EDGES


class Feedback(unittest.TestCase):
    def test_half_tick_latency_and_hold(self):
        p = np.zeros((16, 5, 2, 7))
        p[..., 0] = np.arange(1, 6)[:, None]*.003
        p[..., 5] = np.arange(1, 6)[:, None]*.03
        ages = []
        for i,t in enumerate(ORIGIN):
            a = np.arange(EDGES[i]+2, EDGES[i+1]+1, 2)-t
            d, r = _commands(p, a)
            ages.extend(a)
            self.assertTrue(np.allclose(d[0, :, 0, 0], np.minimum(a,15)*.001))
            self.assertTrue(np.allclose(r[0, :, 1, 1, 0], np.sin(np.minimum(a,15)*.01)))
        self.assertEqual(ages, ([2,4,6,8,10,12,14,16]+[3,5,7,9,11,13,15])*2)

    def test_feedback_is_historical(self):
        x = np.zeros((16, 344), dtype=np.float32)
        x[:, 6] = .7
        x[:, 96:] = 2.
        q = np.zeros((16, 61, 12))
        q[:, 15, 0] = .3
        p = np.zeros((16, 61, 2, 3))
        p[..., 0] = np.arange(61)[:, None]*.001
        r = np.broadcast_to(np.eye(3), (16, 61, 2, 3, 3)).copy()
        for a in (q, p, r):
            a[:, 16:] = np.nan
        y = _refresh(x, q, p, r, 15)
        h = y[:, 26:96].reshape(16, 5, 2, 7)
        self.assertTrue(np.isfinite(y).all() and np.array_equal(y[:, 96:], x[:, 96:]))
        self.assertTrue(np.allclose(y[:,14], .3) and np.allclose(y[:, 7], .06))
        self.assertTrue(np.allclose(h[:, :, 0, 0], [-.12, -.09, -.06, -.03, 0.]))
        self.assertTrue(np.allclose(h[:, :, 0, 6], .7))

    def test_perturbation_and_error_definitions(self):
        pulse = _injection(1)
        self.assertEqual(np.count_nonzero(pulse), 16*4*2)
        self.assertTrue(np.array_equal(pulse[0], -pulse[1]))
        self.assertTrue((pulse[0, 11:15, :, 0]==.020).all())
        pos = np.zeros((16, 2, 30, 2, 3))
        pos[:, 0, :, :, 0] = .001
        pos[:, 1, -10:, :, 0] = .005
        z = dict(pos=pos, demo=pos[:, 0], cmd=np.zeros_like(pos), ik=np.zeros(pos.shape[:3]))
        s = measure(z)
        self.assertAlmostEqual(s["command_mm"], 1.)
        self.assertEqual(s["demonstration_mm"], 0.)
        self.assertAlmostEqual(s["recovery_mm"], 4.)
        self.assertAlmostEqual(s["pulse_demonstration_mm"], 2.)
        self.assertAlmostEqual(s["peak_mm"], 4.)
