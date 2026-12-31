"""Semantic and causal counterexamples, with no optimizer steps or private files."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))


class Chain(unittest.TestCase):
    def test_same_real_stream(self):
        from fit22 import schedule
        real = schedule(261270,0,400)
        self.assertEqual(real.shape,(400,256))
        self.assertTrue(np.array_equal(real[:200],schedule(261270,0,200)))
        self.assertFalse(np.array_equal(real[:200],schedule(261270,1,200)))
        self.assertEqual(len(np.unique(real[:1])),192)

    def test_masks(self):
        from fit22 import torch,intervention
        v = torch.ones(1,344)
        for k,n in (("no_wrist",144),("no_vision",248),("no_history",70)):
            x = intervention(v,k)
            self.assertEqual(int(x.sum()),344-n)
            self.assertTrue(torch.equal(v[:,:26],x[:,:26]))
        self.assertEqual(int(v.sum()),344)
        self.assertRaises(ValueError,intervention,v,"unknown")

    def test_trajectory_clocks(self):
        from data22 import inputs
        t = np.array([6,8])
        data = dict(t=t,x=np.zeros((12,28)),action=np.zeros((12,14)),wrist_at=np.array([4,6,8]),
                    faceImg=np.zeros((6,90,160,3),np.uint8),
                    leftImg=np.zeros((3,90,120,3),np.uint8),rightImg=np.zeros((3,90,120,3),np.uint8))
        data["x"][:,14] = np.arange(12)
        tracks = {"object":np.zeros((6,4,8))}
        np.testing.assert_array_equal(inputs(data,True,tracks)["q"][:,0],t-1)
        np.testing.assert_array_equal(inputs(data,False,tracks)["q"][:,0],t)
        data["action"][5,0] = 1
        self.assertRaises(ValueError,inputs,data,True,tracks)

    def test_packet_separation(self):
        from score22 import evaluate,N
        truth = dict(sg=np.zeros((N,3,2,7)),packet=np.zeros((N,5,2,7)))
        out = {"A_"+k+"_sg":truth["sg"].copy() for k in ("full","no_wrist","no_vision","no_history")}
        out["A_full_sg"][:,2,1,0] = .02
        out["A_full_sg"][:,2,0,3] = 2*np.pi-.1
        out["A_full_packet"] = truth["packet"].copy()
        out["A_full_packet"][:,0,1,0] = .05
        for replay in (False,True):
            m = evaluate(truth,out,"A",replay)
            np.testing.assert_allclose(m["goal"],20.)
            np.testing.assert_allclose(m["packet"],10.)
            np.testing.assert_allclose(m["angle"],.1)
            np.testing.assert_allclose(m["left"],0.)
        out["A_full_sg"][2,2,1,0] = np.nan
        self.assertRaises(ValueError,evaluate,truth,out,"A",True)
