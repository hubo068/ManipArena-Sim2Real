"""Small synthetic counterexamples. No archive, optimization or physical branch."""
import io
import unittest
import av
import numpy as np
from base12 import masks, SOURCES
from frames12 import proposals, decode, temporal
from train12 import design, scale, fit_or_reload, plan, fingerprint, model


def movie(last):
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as output:
        s = output.add_stream("libx264", rate=20)
        s.width, s.height, s.pix_fmt = 1280,720,"yuv420p"
        s.thread_count = 1
        s.options = {"crf":"0", "preset":"ultrafast", "g":"1"}
        for i, value in enumerate((0,50,100,last)):
            a = np.zeros((720,1280,3),dtype="uint8")
            a[30:250,30:250,0] = value
            frame = av.VideoFrame.from_ndarray(a, format="rgb24")
            frame.pts = i
            for packet in s.encode(frame):
                output.mux(packet)
        for packet in s.encode():
            output.mux(packet)
    return buf.getvalue()


class Inputs(unittest.TestCase):
    def test_actual_clock_and_future_intervention(self):
        a, b = movie(0), movie(255)
        q = np.array([2])
        obs = decode(a,q,4)
        self.assertEqual(obs.shape, (1,3,192))
        np.testing.assert_array_equal(obs,decode(b,q,4))
        self.assertFalse(np.array_equal(decode(a,q+1,4),decode(b,q+1,4)))
        for i in (0,1):
            with self.assertRaises(ValueError):
                decode(a,np.array([i]),4)

    def test_two_historical_frames(self):
        x = np.zeros((3,192),dtype="f")
        baseline = temporal(x)
        for i in (0,1):
            z = x.copy()
            z[i,0] = 1
            self.assertLess(temporal(z)[3],0)
            self.assertFalse(np.array_equal(temporal(z),baseline))
            np.testing.assert_array_equal(z[2], x[2])

    def test_candidate_geometry_and_absence(self):
        a = np.zeros((90,160,3), "uint8")
        self.assertFalse(proposals(a).any())
        a[20:35,5:15,0] = 255
        a[40:70,80:130,1] = 255
        z = proposals(a).reshape(12,16)
        self.assertEqual(z[:,0].sum(), 2)
        self.assertGreater(z[0,1], z[1,1])
        self.assertGreater(z[0,5], z[1,5])
        self.assertGreater(z[0,8], .98)
        self.assertFalse(z[2:].any())

    def test_isolation_and_observation_only(self):
        ep = np.repeat(np.arange(96),64)
        hi, low = masks(ep)
        self.assertTrue(hi.sum() == 4096 and low.sum() == 2048)
        self.assertFalse(set(ep[hi]) & set(ep[low]))
        ep[-1] = 1
        with self.assertRaises(ValueError):
            masks(ep)
        rng = np.random.default_rng(5)
        n = len(ep)
        z = dict(image=rng.random((n,3,192),dtype="f"), x=np.zeros((n,52), "f"),
                 d=np.zeros((n,6),"f"), y=rng.random((n,6)))
        copy = {k:v.copy() for k,v in z.items()}
        copy["image"][low] = 1
        copy["y"] = copy["y"][::-1]
        for key in SOURCES:
            sc = scale(z,hi,key)
            np.testing.assert_array_equal(sc, scale(copy,hi,key))
            a = design(z,sc,key)
            np.testing.assert_array_equal(a[hi],design(copy,sc,key)[hi])
            self.assertLessEqual(np.abs(a[:,58:]).max(),3)

    def test_frozen_orders(self):
        self.assertEqual(fingerprint(model(261270)),fingerprint(model(261270)))
        self.assertEqual(plan(261270,4096)[:800].shape, (800,256))
        self.assertEqual(plan(261270,18432)[:1200].shape, (1200,256))
        with self.assertRaises(ValueError):
            from pathlib import Path
            fit_or_reload(Path("."), "synthetic", "single", 261270, np.zeros((1,250)),
                          np.zeros((1,6)), np.zeros((1,1)), {}, True)
