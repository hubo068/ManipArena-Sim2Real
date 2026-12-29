"""Synthetic tests only. Run with the experiment src directory on PYTHONPATH."""
import json
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from clock03 import resample_packet, run


def states(n=11):
    s = np.zeros((n, 28))
    i = np.arange(n)
    s[:, 0] = i*.01
    s[:, 7] = i*.02
    s[:, 6] = i*.1
    s[:, 13] = i*.2
    s[:, 12] = np.deg2rad((179+2*i+180) % 360-180)
    return s


def episode(s, **kwargs):
    spec = dict(task="blocks", domain="new", segment="early", fold="check", s=s)
    spec.update(kwargs)
    return SimpleNamespace(**spec)


class TestClock03(unittest.TestCase):
    def test_global_phase(self):
        s = states(101)[:, :14]
        stamps, outputs = [], []
        for index in range(20):
            k = index*5
            t, y = resample_packet(s[k], s[k+1:k+6], index)
            self.assertEqual(len(t), 7+index % 2)
            self.assertTrue(t[0] > 0 and t[-1] <= .25)
            stamps.extend(t + index/4)
            outputs.extend(y)
        np.testing.assert_allclose(stamps, np.arange(1, 151)/30., atol=1e-14)
        np.testing.assert_allclose(np.array(outputs)[:, 7], np.array(stamps)*.4)
        np.testing.assert_allclose(np.array(outputs)[:, 13], np.array(stamps)*4.)
        self.assertGreater(abs(outputs[0][12]), 3.)  # +/- pi branch, short rotation

    def test_geodesic_and_hold(self):
        s = np.random.default_rng(17).normal(size=(6, 14))
        for phase in (0, 1):
            t, y = resample_packet(s[0], s[1:], phase, jaw_mode="hold")
            for arm in (0, 7):
                r = slice(arm+3, arm+6)
                ref = Slerp(np.arange(6)/20, Rotation.from_euler("xyz", s[:, r]))(t)
                err = (ref.inv()*Rotation.from_euler("xyz", y[:, r])).magnitude()
                np.testing.assert_allclose(err, 0., atol=1e-12)
                np.testing.assert_equal(y[:, arm+6], s[np.floor(t*20).astype(int), arm+6])

    def test_baselines_and_folds(self):
        report = run([episode(states(13)), episode(states(6), segment="late"),
                      episode(None, fold="fit")])
        json.dumps(report, allow_nan=False)
        all_new = report["groups"]["blocks_new"]
        self.assertEqual((all_new["episodes"], all_new["packets"], all_new["ticks"],
                          all_new["tail_steps"]), (2, 3, 22, 2))
        self.assertEqual(all_new["stale1"]["n"], all_new["stale3"]["n"])
        self.assertEqual(all_new["roundtrip"]["n"], 7)
        np.testing.assert_allclose(all_new["direct5"]["p95"], [100/3, 10/3, 1/3], atol=1e-10)
        np.testing.assert_allclose(all_new["stale3"]["p95"], [40, 4, .4], atol=1e-10)
        np.testing.assert_allclose(all_new["midpoint_hold"]["p95"], [20, 2, .2], atol=1e-10)
        np.testing.assert_allclose(all_new["midpoint"]["p95"], 0., atol=1e-10)
        np.testing.assert_allclose(all_new["roundtrip"]["p95"], 0., atol=1e-10)
        self.assertAlmostEqual(all_new["roundtrip_hold_jaw"]["p95"][2], .1)

    def test_odd_samples_are_withheld(self):
        s = np.zeros((11, 28))
        s[1::2, 0] = .09
        group = run([episode(s, domain="real", segment="all")])["groups"]["blocks_real"]
        self.assertAlmostEqual(group["midpoint"]["median"][0], 90.)
        self.assertAlmostEqual(group["roundtrip"]["median"][0], 30.)

    def test_invalid_packets(self):
        s = states(6)[:, :14]
        for index in (-1, True, 0.2):
            with self.assertRaises(ValueError):
                resample_packet(s[0], s[1:], index)
        with self.assertRaises(ValueError):
            resample_packet(s[0], s[1:-1], 0)
        s[-1, 6] = np.nan
        with self.assertRaises(ValueError):
            resample_packet(s[0], s[1:], 0)
        with self.assertRaises(ValueError):
            run([episode(states(5))])


if __name__ == "__main__":
    unittest.main()
