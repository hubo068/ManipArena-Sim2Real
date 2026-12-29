"""Synthetic input translation leaves the history and other channels intact."""
import unittest
import numpy as np
from probe06 import move


class Translation(unittest.TestCase):
    def test_axis_identity_and_direction(self):
        x = np.zeros((4, 52), dtype=np.float32)
        gap = np.arange(1., 13., dtype=np.float32)
        y = move(x, gap, [7, 11], 1)
        expected = np.zeros_like(x)
        expected[:, 21] = 8
        expected[:, 25] = 12
        np.testing.assert_array_equal(y, expected)
        np.testing.assert_array_equal(move(y, gap, [7, 11], -1), x)
        self.assertFalse(x.any())
