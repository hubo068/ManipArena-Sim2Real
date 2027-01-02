"""Sparse one-second relations, no network updates or data access."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flow
from reject27 import evaluate, summarize, _slope


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.y = np.zeros((384, 3, 6), np.float32)
        self.mask = np.zeros_like(self.y, dtype=bool)
        self.sem = dict(real_check_y=self.y, real_check_mask=self.mask)
        self.p = np.full((384, 3, 3), .75)
        self.d = np.zeros_like(self.y, dtype=float)
        self.out = dict(E_prob=self.p, E_delta=self.d)
        self.d[:, 2, ::2] = 32/320

    def test_boundary_and_denominators(self):
        # No calibration pairs => gain .5. At q=.75 the 32 px vector gives
        # exactly 8 px. Lower confidence stays in the score as zero displacement.
        self.mask[128, 2, :4] = True
        self.p[128, 2, 1] = .74
        self.y[128, 2, :4:2] = [8/320, 4/320]
        self.mask[383, 2, 4:] = True
        rows = evaluate(self.out, self.sem, "E")
        self.assertTrue(all(a.shape == (16,) for a in rows.values()))
        self.assertEqual(rows["still_n"][-1], 1)
        table = summarize([rows, rows])
        self.assertEqual([table[k]["n"] for k in ("still", "moving", "all")], [2, 1, 3])
        self.assertEqual(table["moving"]["guard"], 0.)
        self.assertEqual(table["still"]["guard"], 6.)
        self.assertEqual(table["all"]["guard_accept"], 2/3)
        self.assertEqual(table["all"]["cal_reject"], (16+4+24)/3)
        other = dict(rows, moving_n=rows["moving_n"]+1)
        self.assertRaises(ValueError, summarize, [rows, other])

    def test_suffix_cannot_change_calibration(self):
        self.mask[127:129, 2, :2] = True
        self.y[127, 2, 0] = 16/320
        before = summarize([evaluate(self.out, self.sem, "E")])["all"]
        # Only offset 127 informs the slope (.5 + .25) / (1 + .25).
        self.assertAlmostEqual(before["guard"], .6*16.)
        self.y[128, 2, 0] = -32/320
        after = summarize([evaluate(self.out, self.sem, "E")])["all"]
        self.assertAlmostEqual(after["guard"], before["guard"]+32.)
        self.assertEqual(before["guard_accept"], after["guard_accept"])

    def test_influence_cap_and_no_reversal(self):
        v = np.array([[32., 0.], [1.e6, 0.]])
        y = v.copy()
        y[1] *= -1.
        self.assertAlmostEqual(_slope(v, y), .5/3.)
        self.assertEqual(_slope(v, -v), 0.)

    def test_missing_and_invalid(self):
        rows = evaluate(self.out, self.sem, "E")
        self.assertIsNone(summarize([rows])["moving"]["guard"])
        self.mask[5, 2, 0] = True
        self.assertRaises(ValueError, evaluate, self.out, self.sem, "E")
        self.mask.fill(False)
        self.p[0, 2, 1] = np.nan
        self.assertRaises(ValueError, evaluate, self.out, self.sem, "E")
