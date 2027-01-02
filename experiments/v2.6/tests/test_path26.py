"""Synthetic checks for horizon substitutions and demonstration-only scoring."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import path26 as path


class CloneArray(np.ndarray):
    def clone(self):
        return self.copy()


class TransferTests(unittest.TestCase):
    def test_calibration_exclusion(self):
        values = np.arange(384., dtype=np.float64)[:, None]
        values[:128] = np.nan
        np.testing.assert_array_equal(path._eval_rows(values, (1,))[:, 0], np.arange(128, 384))
        values[128] = np.nan
        self.assertRaises(ValueError, path._eval_rows, values, (1,))
        self.assertRaises(ValueError, path._eval_rows, values[1:], (1,))

    def test_worst_arm_then_average(self):
        p = np.zeros((256, 5, 2, 7))
        target = p.copy()
        p[17, 0, 0, :2] = (.003, .004)
        p[17, 0, 1, 0] = .002
        p[17, 1, 1, 2] = .010
        p[..., 3:] = 1.
        expected = np.zeros((16, 16))
        expected[1, 1] = 3.
        np.testing.assert_allclose(path.distance(p, target), expected)
        self.assertRaises(ValueError, path.distance, p[:255], target)
        p[3, 0, 0, 0] = np.nan
        self.assertRaises(ValueError, path.distance, p, target)

    def test_replace_only_selected_horizon(self):
        original = np.arange(4*3*2*7.).reshape(4, 3, 2, 7).view(CloneArray)
        donor = original + 1000
        before = original.copy()
        changed = list(path.interventions(original, donor))
        self.assertEqual([k for k, _, _ in changed],
                         ["zero100","swap100","zero500","zero1000","swap1000"])
        for key,j,v in changed:
            self.assertEqual(int(key[4:]), path.HORIZONS[j])
            for h in range(3):
                expect = original[:, h] if j != h else (donor[:, h] if key.startswith("swap") else 0)
                np.testing.assert_array_equal(v[:, h], expect)
        np.testing.assert_array_equal(original, before)

    def test_packet_can_be_insensitive_to_improved_goal(self):
        packet = np.zeros((256, 5, 2, 7))
        goal = np.zeros((256, 3, 2, 7)).view(CloneArray)
        goal[:, 2, 0, 0] = .05
        donor = goal*0.
        change = {key:(j, packet, g[:, j:j+1]) for key,j,g in path.interventions(goal, donor)}
        raw = dict.fromkeys(path.DONOR, (packet, goal, change))
        result = path.summarize(raw, packet, donor)
        for row in result.values():
            self.assertEqual(len(row), 15)
            np.testing.assert_allclose(row["swap1000_goal_change"], -50.)
            np.testing.assert_allclose(row["swap1000_goal_move"], 50.)
            np.testing.assert_allclose(row["swap1000_move"], 0.)
            np.testing.assert_allclose(row["swap1000_change"], 0.)
        change.pop("zero500")
        self.assertRaises(ValueError, path.summarize, raw, packet, donor)
