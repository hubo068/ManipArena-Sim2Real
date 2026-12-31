"""Synthetic front-camera tracks; never use held-out episodes for tests."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/d/"src") for d in ("v2.3", "v2.2")]
from object22 import future
from reliable23 import audit, summarize


def fixture(left=40, right=100, n=11):
    frames = np.zeros((n, 90, 160, 3), np.uint8)
    obj = np.zeros((n, 4, 8), np.float32)
    ids = np.full((n, 4), -1, np.int32)
    ids[:, :2] = [0, 1]
    obj[:, :2, :3] = [[1, left/160., .5], [1, right/160., .5]]
    return (dict(faceImg=frames, t=np.array([0])),
            dict(objects=obj, ids=ids))


def labels(c, z):
    pairs = [future(z["objects"], z["ids"], i, i+h)
             for i in c["t"]//2 for h in (1, 5, 10)]
    z["rel"], z["mask"] = [np.stack(x).reshape(-1, 3, 10) for x in zip(*pairs)]
    return c, z


class Reliable23(unittest.TestCase):
    def test_rank_changes_and_pixel_axes(self):
        c, z = fixture()
        z["objects"][1:, 1, 1:3] += [3/160., 4/90.]
        for k in ("objects", "ids"):
            z[k][1:, :2] = z[k][1:, [1, 0]]
        result = summarize([labels(c, z)])
        self.assertEqual(result["strict"], [1, 1, 1])
        self.assertEqual(result["strict_moving"], [1, 1, 1])
        np.testing.assert_allclose(result["motion_px"], [5]*3, atol=1e-5)
        self.assertEqual(result["motion_px"], result["strict_motion_px"])

    def test_competitor_in_either_frame(self):
        for t in (0, 1):
            c, z = fixture()
            z["objects"][t, 2, :3] = [1, 41/160., .5]
            z["ids"][t, 2] = 8
            out = summarize([labels(c, z)])
            self.assertEqual(out["ambiguous"], [1]*3)
            self.assertEqual(out["strict"], [0]*3)

    def test_patch_threshold_and_reason_priority(self):
        c, z = fixture()
        c["faceImg"][1:] = 20
        c["faceImg"][3:, 41:50, 36:45] = 250
        z["objects"][8, 0, 1] = 3/160.
        out = summarize([labels(c, z)])
        self.assertEqual(out["strict"], [1, 0, 0])
        self.assertEqual(out["appearance"], [0, 1, 0])
        self.assertEqual(out["border"], [0, 0, 1])
        self.assertEqual(out["strict_motion_px"], [0., None, None])
        json.dumps(out, allow_nan=False)

    def test_hole_and_overlapping_windows(self):
        c, z = fixture(n=15)
        c["t"] = np.array([0, 8])
        z["objects"][2, 1] = 0
        z["ids"][2, 1] = -1
        episode = labels(c, z)
        self.assertEqual(summarize([episode])["pairs"], [2, 1, 1])
        out = summarize(iter([episode, labels(*fixture(left=2))]))
        self.assertEqual(out["windows"], 3)
        self.assertEqual(out["strict"], [2, 1, 1])
        self.assertEqual(out["border"], [1, 1, 1])
        self.assertEqual(out["pairs"], [3, 2, 2])

    def test_invalid_metadata_or_pair_target(self):
        for field, where, value in (("ids", (0, 1), 0), ("mask", (0, 2, 8), 0),
                                    ("rel", (0, 1, 9), .01)):
            c, z = labels(*fixture())
            z[field][where] = value
            with self.assertRaises(ValueError):
                audit(c, z)
        c, z = labels(*fixture())
        c["t"][0] = 1
        self.assertRaises(ValueError, audit, c, z)
        self.assertRaises(ValueError, summarize, [])

    def test_no_visible_components(self):
        c, z = fixture()
        z["objects"].fill(0)
        z["ids"].fill(-1)
        out = summarize([labels(c, z)])
        self.assertEqual(out["pairs"], [0]*3)
        self.assertEqual(out["motion_px"], [None]*3)
        self.assertEqual(out["strict"], [0]*3)


if __name__ == "__main__":
    unittest.main()
