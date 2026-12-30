"""Synthetic causal-input, label isolation and actuator coverage checks."""
import unittest
import numpy as np
import torch
from torch import nn
from head10 import (XYZ, FIVE, TWENTY, make, origins, design, examples, correct)


class HeadTest(unittest.TestCase):
    def test_shapes_pairing_and_mask(self):
        a, b = make(42), make(42)
        self.assertEqual(sum(p.numel() for p in a.parameters()), 8902)
        for x, y in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(x, y)
        x = np.ones((3, 52), np.float32)
        d = np.full((3, 6), .05, np.float32)
        g = np.full_like(d, -.15)
        phase = np.arange(1, 4)
        f = design(x, d, g, phase, True)
        self.assertEqual(f.dtype, np.float32)
        np.testing.assert_array_equal(f[:, :58], 1.)
        np.testing.assert_array_equal(f[:, 58:64], -1.)
        np.testing.assert_array_equal(f[:, 64:], np.eye(3))
        f[:, 58:64] = 0
        np.testing.assert_array_equal(design(x, d, 999*g, phase, False), f)
        with self.assertRaises(ValueError):
            design(x, d, g, phase-1, True)

    def test_episode_bounds_and_repeatability(self):
        sizes = np.array([7, 18, 2, 16, 15, 25])
        first, phase, noise = origins(sizes, 42)
        self.assertEqual(len(first), 14)
        np.testing.assert_array_equal(first, [7, 8, 9, 27, *range(58, 68)])
        episode = np.repeat(np.arange(len(sizes)), sizes)
        np.testing.assert_array_equal(episode[first], episode[first+15])
        np.testing.assert_array_equal(episode[first], episode[first+5*phase])
        for a, b in zip((first, phase, noise), origins(sizes, 42)):
            np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            origins([15], 42)

    def test_goal_from_model_only(self):
        n = 80
        x = np.zeros((n, 52), np.float32)
        x[:, XYZ] = np.arange(n)[:, None]*.004
        x[:, 26+XYZ] = .004
        y = np.zeros((n, 56), np.float32)
        y[:, FIVE] = .09
        y[:, TWENTY] = 10.
        fit = dict(x=x, y=y, start=np.zeros((n, 2), np.float32), sizes=np.array([40, 40]))
        s = dict(xm=np.zeros(52, np.float32), xs=np.ones(52, np.float32),
                 ym=np.zeros(56, np.float32), ys=np.ones(56, np.float32))
        model = nn.Linear(52, 56).eval()
        with torch.no_grad():
            model.weight.zero_()
            model.bias.zero_()
            model.bias[FIVE.tolist()] = .02
            model.bias[TWENTY.tolist()] = .10
        old = x.copy()
        f, target = examples(fit, 12, "blocks", s, model)
        i, phase, noise = origins(fit["sizes"], 12)
        j = i+5*phase
        np.testing.assert_array_equal(x, old)
        np.testing.assert_allclose(f[:, XYZ], old[j][:, XYZ]+noise, atol=1e-7)
        np.testing.assert_allclose(f[:, 26+XYZ], .004)
        np.testing.assert_allclose(f[:, 58:64]*.15, old[i][:, XYZ]+.1-f[:, XYZ], atol=1e-7)
        np.testing.assert_allclose(target*.05, .09-noise-.02, atol=1e-7)
        other, shifted = examples(dict(fit, y=y+.05), 12, "blocks", s, model)
        np.testing.assert_array_equal(other, f)
        np.testing.assert_allclose(shifted-target, 1., atol=1e-6)

    def test_only_five_xyz_and_separate_norms(self):
        head = nn.Linear(67, 6)
        with torch.no_grad():
            head.weight.zero_()
            head.bias.copy_(torch.tensor([3., 4., 0., 0., 0., -.5]))
        p = np.zeros(56, np.float32)
        updated = correct(head, np.zeros((1, 52)), p, np.zeros(6), 1, True)
        np.testing.assert_array_equal(p, 0.)
        np.testing.assert_array_equal(np.delete(updated, FIVE), 0.)
        np.testing.assert_allclose(updated[FIVE], [.03, .04, 0., 0., 0., -.025], atol=1e-7)
        with self.assertRaises(ValueError):
            correct(head, np.zeros((1, 52)), p, np.zeros(6), 4, False)
