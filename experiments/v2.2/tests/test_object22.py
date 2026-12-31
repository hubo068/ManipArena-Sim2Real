"""Causal tracking, local identity, and supervision-only relationship labels."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import object22 as obj


def fixture(*points):
    rows = np.zeros((4, 8), np.float32)
    for k, (x, y, rgb) in enumerate(points):
        rows[k, :7] = (1, x, y, .01, *rgb)
    return rows


def tracks(*rows):
    frames = np.zeros((len(rows), 90, 160, 3), np.uint8)
    with patch.object(obj, "_detect", side_effect=rows):
        z = obj.extract(frames)
    return z["object"], z["ids"]


R, G = (1, 0, 0), (0, 1, 0)


class TestObject22(unittest.TestCase):
    def test_slot_rank_change_and_relation(self):
        a = fixture((.1, .4, R), (.6, .4, G))
        b = fixture((.55, .5, G), (.2, .4, R))
        f, ids = tracks(a, b)
        self.assertEqual(ids.dtype, np.int32)
        self.assertEqual(f.dtype, np.float32)
        np.testing.assert_array_equal(ids, [[0, 1, -1, -1], [1, 0, -1, -1]])
        np.testing.assert_array_equal(f[:, :, 7], [[0]*4, [1, 1, 0, 0]])
        value, mask = obj.future(f, ids, 0, 1)
        self.assertEqual((value.dtype, mask.dtype), (np.float32, np.float32))
        np.testing.assert_allclose(value, [.1, 0, -.05, .1, 0, 0, 0, 0, -.15, .1], atol=1e-7)
        np.testing.assert_array_equal(mask, [1]*4 + [0]*4 + [1]*2)

    def test_reappearance_and_missing_relation(self):
        a = fixture((.4, .5, R), (.7, .2, G))
        b = fixture((.7, .2, G))
        f, ids = tracks(a, b, a)
        np.testing.assert_array_equal(ids[:, :2], [[0, 1], [1, -1], [2, 1]])
        value, mask = obj.future(f, ids, 0, 2)
        self.assertFalse(value.any())
        np.testing.assert_array_equal(mask, [0, 0, 1, 1] + [0]*6)
        ids[2, 0] = ids[0, 0]  # even corrupt reuse after a gap must not create a label
        np.testing.assert_array_equal(obj.future(f, ids, 0, 2)[1], mask)

    def test_causal_prefix_and_reset(self):
        a, b = fixture((.3, .2, R)), fixture((.38, .25, R))
        left = tracks(a, b)
        right = tracks(a, b, fixture(), b)
        for l, r in zip(left, right):
            np.testing.assert_array_equal(l, r[:2])
        self.assertEqual(right[1][-1, 0], 1)
        self.assertFalse(right[0][-1, :, 7].any())
        self.assertFalse(tracks(b)[0][0, :, 7].any())

    def test_one_to_one_and_gates(self):
        a = fixture((.2, .2, R))
        b = fixture((.23, .2, R), (.22, .2, R))
        c = fixture((.23, .2, G), (.52, .2, R))
        f, ids = tracks(a, b, c)
        np.testing.assert_array_equal(ids[:, :2], [[0, -1], [1, 0], [2, 3]])
        self.assertFalse(obj.future(f, ids, 0, 2)[1].any())

    def test_guardrails(self):
        self.assertRaises(ValueError, obj.extract, np.zeros((2, 90, 160, 3)))
        self.assertRaises(ValueError, obj.extract, np.zeros((2, 160, 90, 3), np.uint8))
        a = fixture((.3, .3, G), (.8, .2, R))
        f, ids = tracks(a, a)
        for i, j in ((0, 0), (-1, 0), (0, 2), (1, 0)):
            self.assertRaises(ValueError, obj.future, f, ids, i, j)
        ids[1, 1] = ids[1, 0]
        self.assertRaises(ValueError, obj.future, f, ids, 0, 1)
        ids[1, 1] = -1
        self.assertRaises(ValueError, obj.future, f, ids, 0, 1)

    def test_rgb_components(self):
        import cv2
        cv2.setNumThreads(1)
        x = np.full((4, 90, 160, 3), 100, np.uint8)
        x[0, 20:32, 40:52] = [255, 0, 0]
        x[1, 20:32, 47:59] = [255, 0, 0]
        x[3] = x[0]
        res = obj.extract(x)
        f, ids = res["object"], res["ids"]
        np.testing.assert_array_equal(ids[:, 0], [0, 0, -1, 1])
        np.testing.assert_array_equal(f[:, 0, 7], [0, 1, 0, 0])
        np.testing.assert_allclose(f[0, 0], [1, 45.5/160, 25.5/90, 140/14400, 1, 0, 0, 0])
        self.assertFalse(f[:, 1:].any())
        self.assertFalse(obj.future(f, ids, 0, 3)[1].any())
        for name, view in obj.extract(x[:2]).items():
            np.testing.assert_array_equal(res[name][:2], view)


if __name__ == "__main__":
    unittest.main()
