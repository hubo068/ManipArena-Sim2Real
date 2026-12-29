"""Synthetic tests for signed jaw events and offset isolation."""
import json
import unittest
import numpy as np
from stress06 import jaw_events, perturb


class Stress(unittest.TestCase):
    def setUp(self):
        self.z = dict(x=np.arange(260, dtype="f").reshape(5, 52) / 100,
                      start=np.repeat(np.array([[.2, .3], [.5, .6], [.7, .8]], "f"), [2, 2, 1], 0),
                      y=np.zeros((5, 56), dtype="f"), sizes=np.array([2, 2, 1]))

    def test_reference_only_and_shared_bias(self):
        z = self.z
        orig = {k: v.copy() for k, v in z.items()}
        current = z["x"][:, [6, 13]]
        for kind in ("reference", "bias"):
            a = perturb(z, kind, -.1)
            delta = -.1 if kind == "bias" else 0.
            self.assertIsNot(a, z)
            self.assertIs(a["y"], z["y"])
            self.assertIs(a["sizes"], z["sizes"])
            np.testing.assert_allclose(a["start"], z["start"] - .1)
            expected = z["x"].copy()
            expected[:, [6, 13]] += delta
            np.testing.assert_array_equal(a["x"], expected)
            np.testing.assert_allclose(a["x"][:, [6, 13]] - a["start"],
                                       current - z["start"] + delta + .1, atol=2e-7)
            for k in z:
                np.testing.assert_array_equal(z[k], orig[k])

    def test_signed_counts_and_threshold_ties(self):
        z = self.z
        pred = np.ones_like(z["y"])  # Other horizons and non-jaw columns must not matter.
        z["y"][:, [34, 41]] = [[.25, -.25], [.4, .249], [0, 0], [0, 0], [-.3, 0]]
        pred[:, [34, 41]] = [[.25, .25], [0, 0], [0, -.25], [.249, 0], [-.25, 0]]
        result = jaw_events(pred, z)
        self.assertEqual(result, dict(tp=2, fp=2, fn=2, active=4, wrong_direction=1,
                                      events_episodes=2, precision=.5, recall=.5, f1=.5))
        json.dumps(result, allow_nan=False)

    def test_empty_and_one_sided(self):
        z = self.z
        pred = np.zeros_like(z["y"])
        for group, p in ((z, pred), (dict(y=pred[:0], sizes=[]), pred[:0])):
            row = jaw_events(p, group)
            self.assertEqual(row["events_episodes"], 0)
            for k in ("precision", "recall", "f1"):
                self.assertIsNone(row[k])
        pred[2, 41] = -.25
        row = jaw_events(pred, z)
        self.assertEqual(row["precision"], 0.)
        self.assertIsNone(row["recall"])
        self.assertEqual(row["f1"], 0.)
        row = jaw_events(z["y"], dict(z, y=pred))
        self.assertIsNone(row["precision"])
        self.assertEqual(row["recall"], 0.)
        self.assertEqual(row["events_episodes"], 1)

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            perturb(self.z, "target")
        with self.assertRaises(ValueError):
            jaw_events(self.z["y"], self.z, 0)
        with self.assertRaises(ValueError):
            jaw_events(self.z["y"], dict(self.z, sizes=[3, 1]))
