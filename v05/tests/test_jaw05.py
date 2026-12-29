import json
import unittest

import numpy as np

from jaw05 import profile


def windows(raw, sizes, initial, delta=None):
    x = np.zeros((len(raw), 52), dtype=np.float32)
    x[:, [6, 13]] = raw
    if delta is not None:
        x[:, [32, 39]] = delta
    return dict(x=x, start=np.repeat(initial, sizes, axis=0), sizes=np.array(sizes))


class JawProfileTest(unittest.TestCase):
    def test_shift_and_history(self):
        fit = windows([[0, 2], [1, 3]], [2], [[0, 2]], [[0, 0], [1, 1]])
        check = windows([[4, 1], [5, 2]], [2], [[4, 1]], [[0, 0], [1, 2]])
        result = profile(fit, check)
        json.dumps(result, allow_nan=False)
        raw = result["raw"]
        self.assertEqual(raw["fit"]["p50"], [0.5, 2.5])
        self.assertEqual(raw["z"]["p95"], [4.95, 1.95])
        self.assertEqual(raw["side_pct"], [100, 50])
        self.assertEqual(raw["window_pct"], 100)
        self.assertEqual(raw["w1"], [4, 1])
        self.assertEqual(result["relative"]["w1"], [0, 0])
        self.assertEqual(result["relative"]["window_pct"], 0)
        self.assertEqual(result["delta"]["w1"], [0, 0.5])
        self.assertEqual(result["delta"]["side_pct"], [0, 50])

    def test_unequal_lengths_and_inclusive_support(self):
        fit = windows([[0, 8], [2, 9]], [2], [[0, 8]])
        check = windows([[3, 7], [0, 8], [2, 9], [2, 8]], [1, 3], [[3, 7], [0, 8]])
        raw = profile(fit, check)["raw"]
        self.assertEqual(raw["window_pct"], 25)
        self.assertEqual(raw["episode_pct"], 50)
        self.assertEqual(raw["side_pct"], [25, 25])
        self.assertEqual(raw["w1"], [0.75, 0.5])
        self.assertEqual(profile(fit, fit)["delta"]["w1"], [0, 0])

    def test_invalid_inputs(self):
        good = windows([[0, 0], [1, 1]], [2], [[0, 0]])
        for bad in (dict(sizes=[1]), dict(sizes=[0, 2]), dict(sizes=[2.0]),
                    dict(start=[[0, 0], [1, 1]]), dict(start=[[0, 0]]),
                    dict(x=np.zeros((2, 51))), dict(x=np.full((2, 52), np.nan))):
            with self.subTest(fields=list(bad)), self.assertRaises(ValueError):
                profile(good, {**good, **bad})


if __name__ == "__main__":
    unittest.main()
