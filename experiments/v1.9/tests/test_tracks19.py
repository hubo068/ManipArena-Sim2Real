"""Synthetic historical frame, correspondence, cohort and digest checks."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE/"src"),*[str(HERE.parent/v/"src") for v in ("v1.3","v1.2","v1.1")]]
import tracks19 as t


def scene():
    x = np.zeros((3,12,16),"f")
    x[:,:2,:10] = np.asarray([[1,.1,.5,.03,.05,.001,.8,.9,.2,.1],
                              [1,.8,.4,.04,.04,.001,.8,.2,.9,.1]],"f")
    x[1,0,1] += .03
    x[2,0,1] += .06
    x[1,:2] = x[1,[1,0]]
    return x


class Tracks(unittest.TestCase):
    def test_motion_and_occlusion(self):
        x = scene()
        static,motion,links = t.features(x)
        np.testing.assert_array_equal(links[:,:2],[[1,0],[1,0]])
        np.testing.assert_allclose(motion,[1,.015,0,.015,0,.03,1,.03,0,.03,0,.06],atol=1e-7)
        self.assertEqual((static.dtype,motion.dtype), (np.float32,np.float32))
        x[1] = 0
        frozen,missing,indices = t.features(x)
        np.testing.assert_array_equal(frozen,static)
        self.assertFalse(missing.any())
        self.assertTrue((indices==-1).all())
        x[2] = 0
        self.assertFalse(t.features(x)[0].any())

    def test_one_to_one_rejection(self):
        before = scene()[0]
        after = before.copy()
        after[2] = after[0]
        np.testing.assert_array_equal(t.match(before,after)[:3],[0,1,-1])
        for k in (1,5,7):
            a = after.copy()
            a[0,k] = {1:.35,5:.004,7:.1}[k]
            np.testing.assert_array_equal(t.match(before,a)[:3],[-1,1,0])

    def test_causal_time(self):
        ix = np.array([2,4,5,12])
        triple = t.clock(ix,13)
        np.testing.assert_array_equal(triple,[[0,1,2],[2,3,4],[3,4,5],[10,11,12]])
        for unsafe in ([2,2],[5,3],[1,2],[2,13]):
            with self.assertRaises(ValueError):
                t.clock(np.array(unsafe),13)
        with self.assertRaises(ValueError):
            t.features(np.concatenate([scene(),scene()[:1]]))
        x = scene()
        x[1,3,1] = .2
        with self.assertRaises(ValueError):
            t.features(x)

    def test_episode_digest(self):
        with TemporaryDirectory() as folder:
            file = Path(folder).resolve()/"proof.npz"
            original = dict(token="original",tracks=scene())
            stamp = t.checksum(original)
            np.savez(file,**original,checksum=stamp)
            self.assertEqual(t.checksum(t.read(file)),stamp)
            np.savez(file,tracks=scene(),token="changed",checksum=stamp)
            with self.assertRaises(ValueError):
                t.read(file)

    def test_summary_denominators(self):
        tracks = np.stack([scene() for _ in range(32)])
        tracks[0] = 0
        tracks[1,0] = 0
        links = np.stack([t.features(x)[2] for x in tracks])
        z = dict(tracks=tracks,links=links,episode=np.arange(len(tracks)))
        info = t.summary("fruit","new_fit",z)
        self.assertEqual((info["empty"],info["untracked"],info["proposals"],
                          info["matched"],info["full"]),(1,2,62,62,60))
        self.assertEqual(info["fruit_n"],0)
        z["boxes"] = np.zeros((32,3,12,4),"f")
        info = t.summary("fruit","real_check",z)
        self.assertEqual((info["fruit_n"],info["fruit_hits"],info["background_hits"]),(31,0,0))
