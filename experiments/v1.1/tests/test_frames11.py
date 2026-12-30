"""Synthetic checks, requiring no demonstration, training or control rollout."""
import contextlib
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import frames11 as f


class Video(unittest.TestCase):
    def test_rgb_contrast_and_order(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        image[:120, :160, 0] = 255
        image[-120:, -160:, 2] = 255
        image[:120, 160:240] = 255
        z = f.features(image).reshape(6, 8, 4)
        np.testing.assert_allclose(z[0, 0], [1, 0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(z[0, 1], [.5, .5, .5, .5], atol=1e-6)
        np.testing.assert_allclose(z[-1, -1], [0, 0, 1, 0], atol=1e-6)
        self.assertFalse(z[1:5].any())

    def test_absolute_timestamps_no_future(self):
        def stream(pts):
            st = SimpleNamespace(average_rate=20, start_time=0, frames=5, codec=SimpleNamespace(name="h264"))

            def frame(k):
                def pixels(format):
                    self.assertEqual(k, 2, "only policy-visible pixels may be converted")
                    return np.zeros((720,1280,3), np.uint8)
                return SimpleNamespace(pts=k, time_base=Fraction(1,20), to_ndarray=pixels)

            return contextlib.nullcontext(SimpleNamespace(streams=SimpleNamespace(video=[st]),
                          decode=lambda stream: (frame(k) for k in pts)))

        for pts in ([0, 1, 3], [0, 1, 1, 2], [0, 1]):
            with patch.object(f.av, "open", return_value=stream(pts)):
                with self.assertRaises(ValueError):
                    f.decode(b"mock", np.array([2]), 5)
        with patch.object(f.av, "open", return_value=stream([0, 1, 2, None])):
            self.assertEqual(f.decode(b"mock", np.array([2]), 5).shape, (1,192))

    def test_probe_no_writes(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp).resolve()/"unused.npz"
            with patch.object(f, "decode", return_value=np.zeros((1,192), np.float32)):
                f.piece(p, b"video", np.array([2]), 5, "unit", True)
            self.assertFalse(p.exists())

    def test_resume_only_identical_inputs(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp).resolve()/"unit.npz"
            with patch.object(f, "decode", return_value=np.zeros((1,192), np.float32)) as decode:
                for seq, expected in (([2],1),([2],1),([3],2)):
                    f.piece(p, b"video", np.array(seq), 6, "unit", False)
                    self.assertEqual(decode.call_count, expected)
                self.assertEqual(len(list(p.parent.glob("*.invalid"))), 1)
                f.piece(p, b"other", np.array([3]), 6, "unit", False)
                self.assertEqual(decode.call_count, 3)

    def test_disallowed_subset(self):
        with self.assertRaises(ValueError):
            f.extract(Path.cwd(), "blocks", "real_test", True)
