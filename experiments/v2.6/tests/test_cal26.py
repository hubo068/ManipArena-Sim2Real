"""No-training fixtures for the 8+16 internal trajectory split and rejection accounting."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from cal26 import evaluate, _verify


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.y = np.zeros((384, 3, 6), np.float32)
        self.mask = np.zeros_like(self.y, dtype=bool)
        self.sem = dict(real_check_y=self.y, real_check_mask=self.mask)
        self.out = dict(E_prob=np.full((384, 3, 3), .5), E_delta=np.zeros_like(self.y))

    def test_split_and_temperature(self):
        # Fit sees a single confidently wrong reading on the last calibration row.
        self.mask[127:129, 2, :2] = True
        self.y[128, 2, 0] = 8/320
        self.out["E_prob"][:, 2, 0] = .99
        self.out["E_delta"][128, 2, 0] = 8/320
        previous = evaluate(self.sem, [self.out], "E")
        row = previous["1000"]
        self.assertEqual((row["n"], row["moving"], row["cal_n"]), (1, 1, 1))
        self.assertEqual(row["temperatures"], [8])
        self.assertEqual(row["accept"], 1.)
        self.assertEqual(row["cal_accept"], 0.)
        self.assertEqual(row["cal_reject"], 8.)
        self.assertEqual(row["constant"], .25)
        self.assertAlmostEqual(row["cal_prob"], 1./(1.+99**(-1./8)))
        # Replacing evaluation labels changes errors but cannot affect fitting.
        self.y[128, 2, 0] = 0
        current = evaluate(self.sem, [self.out], "E")
        self.assertEqual(current["1000"]["temperatures"], [8])
        self.assertEqual(current["1000"]["cal_reject"], 0.)
        self.assertEqual(current["moving"]["n"], 0)
        self.assertIsNone(current["moving"]["cal_soft"])

    def test_per_seed_and_per_horizon(self):
        self.mask[[0, 383], :, 2:4] = True
        self.y[0, 0, 2] = .1
        self.out["E_prob"][:, :2, 1] = .98
        other = dict(self.out, E_prob=1.-self.out["E_prob"])
        rows = evaluate(self.sem, [self.out, other], "E")
        self.assertEqual(rows["100"]["temperatures"], [1, 8])
        self.assertEqual(rows["500"]["temperatures"], [8, 1])
        self.assertEqual(rows["1000"]["temperatures"], [1, 1])
        self.assertEqual(rows["100"]["n"], 1)
        self.assertEqual(rows["100"]["cal_n"], 1)
        self.assertAlmostEqual(rows["100"]["brier"], (.98**2+.02**2)/2)
        self.assertEqual(rows["100"]["accuracy"], .5)

    def test_boundary_and_abstention_denominator(self):
        self.mask[128, 2, :] = True
        self.out["E_prob"][128, 2] = [.75, .74, .5]
        self.out["E_delta"][128, 2, ::2] = .125
        rows = evaluate(self.sem, [self.out], "E")
        s = rows["still"]
        self.assertEqual(s["temperatures"], [1])
        self.assertEqual(s["n"], 3)
        self.assertEqual(s["accept"], 1/3)
        self.assertEqual(s["conditional"], 40.)
        self.assertEqual(s["reject"], 10.)
        self.assertEqual(s["cal_reject"], 10.)
        self.assertAlmostEqual(s["soft"], (.75+.74+.5)*40/3)
        s["reject"] = 30.
        with self.assertRaises(ValueError):
            _verify(self.sem, [self.out], "E", rows)

    def test_masks_empty_and_saturation(self):
        rows = evaluate(self.sem, [self.out], "E")
        self.assertEqual(set(rows), {"100", "500", "1000", "moving", "still"})
        for row in rows.values():
            self.assertEqual(row["n"], 0)
            self.assertIsNone(row["brier"])
            self.assertEqual(row["temperatures"], [1])
        self.mask[128, 1, :4] = True
        self.out["E_prob"][128, 1] = [0., 1., .8]
        row = evaluate(self.sem, [self.out], "E")["500"]
        self.assertEqual(row["n"], 2)
        self.assertAlmostEqual(row["cal_brier"], ((1.-1.e-6)**2+1.e-12)/2)

    def test_malformed(self):
        self.assertRaises(ValueError, evaluate, self.sem, [], "E")
        self.assertRaises(ValueError, evaluate, self.sem, [self.out], "Z")
        for v in (np.nan, -.1, 1.1):
            bad = dict(self.out, E_prob=np.full((384,3,3), v))
            self.assertRaises(ValueError, evaluate, self.sem, [bad], "E")
        wrong = dict(self.out, E_delta=self.y[:128])
        self.assertRaises(ValueError, evaluate, self.sem, [wrong], "E")
        self.mask[0, 0, 0] = True
        self.assertRaises(ValueError, evaluate, self.sem, [self.out], "E")
