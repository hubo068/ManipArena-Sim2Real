import unittest
import numpy as np
from aperture03 import width, stable, fit, summarize


class Aperture(unittest.TestCase):
    def test_dark_pairs(self):
        rgb = np.full((480, 640, 3), 200, np.uint8)
        self.assertIsNone(width(rgb))
        rgb[390:, 160:270] = 50
        rgb[390:, 380:490] = 45
        self.assertEqual(width(rgb), 110)
        rgb[390:, 160:270] = [80, 0, 10]
        self.assertIsNone(width(rgb))

    def test_stable_mask_and_model(self):
        samples = stable(np.r_[np.zeros(8), np.ones(7)*2.])
        self.assertEqual(samples, {2, 3, 4, 5, 10, 11, 12})
        x = np.arange(5)
        data = np.stack([x, 9 + 36*x], axis=1)
        m = fit(data)
        self.assertLess(summarize(data, m)["p95"], 1.e-5)
        with self.assertRaises(ValueError):
            fit(data[:1])
