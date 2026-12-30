"""Failure cases for labels, ranking, monotonic calibration and paired regions."""
import unittest
import numpy as np
import torch
from train18 import gains,loss,Platt
from attribution18 import modify,score


class FitChecks(unittest.TestCase):
    def test_rank(self):
        d = np.zeros((3,6))
        v,y = d.copy(),d.copy()
        v[:,0] = .04
        y[0,0],y[2,3] = .02,.08
        np.testing.assert_allclose(gains(d,v,y).ravel(),[.01,-.01,0])
        labels = torch.tensor([[.01],[.005]])
        logits = torch.tensor([[2.],[1.]])
        self.assertLess(loss("rank",logits,labels),loss("rank",logits.flip(0),labels))
        self.assertTrue(torch.equal(loss("rank",logits,torch.ones_like(logits)),
                                    loss("platt",logits,torch.ones_like(logits))))

    def test_calibration(self):
        x = torch.tensor([[-2.],[1.],[2.]])
        m = Platt(0)
        with torch.no_grad():
            m.coef.copy_(torch.tensor([-.75,.55]))
        self.assertTrue((torch.diff(m(x).flatten())>0).all())
        self.assertNotEqual(float(m(x).detach()[1,0]),1.)

    def test_equal_area_and_complement(self):
        x = np.zeros((3,720,1280,3),np.uint8)
        a,b,c = [modify(x,["pear",100,60,80,120],k) for k in ("object","background","swap")]
        self.assertFalse(np.any(a*b))
        self.assertTrue(np.array_equal(b>0,c>0))
        self.assertEqual(np.count_nonzero(a),3*3*32*32)
        self.assertEqual(np.count_nonzero(a),np.count_nonzero(b))
        self.assertFalse(x.any())
        for point in (["pear",3,8,100,100],["pear",30,20,35,24]):
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                modify(x,point,"object")

    def test_pixel_bootstrap(self):
        z = {}
        for dom in ("sim","real"):
            z[dom+"_pred"]=np.random.default_rng(1).normal(size=(7,4,31,6))
            z[dom+"_truth"]=np.zeros((31,6))
        a,b = score(z),score(z,True)
        for dom in a:
            np.testing.assert_allclose(a[dom]["contrast"]["ci"],b[dom]["contrast"]["ci"])
            self.assertAlmostEqual(a[dom]["contrast"]["diff"],
                a[dom]["edits"]["object"]["mean"]-a[dom]["edits"]["background"]["mean"])
