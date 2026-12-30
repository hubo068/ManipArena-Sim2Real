"""Paired inputs, strict-label tie handling, pixels and causal interventions."""
import unittest
import numpy as np
import torch
from attribution17 import masked,domain
from pixels17 import intervene,candidate
from frames12 import proposals
from attribution15 import baselines
from train17 import choose,direction,loss
from base17 import bounds


class AcceptanceChecks(unittest.TestCase):
    def test_ties_and_worst_arm_switch(self):
        d = np.zeros((6,6))
        v = np.zeros_like(d)
        v[:,0]=.04
        y=np.zeros_like(v)
        y[:,0]=[.03,-.02,.001,0.,.015,.005]
        y[4,3]=.06
        np.testing.assert_array_equal(direction(d,v,y).ravel(),[1,0,0,0,0,0])
        a,g=choose(d[:3],v[:3],np.array([.4,.5,.6]))
        np.testing.assert_array_equal(a,[0,0,.25])
        np.testing.assert_array_equal(g,a[:,None]*v[:3])
        # Scoring labels cannot change the deployed decision.
        direction(d,v,y[::-1])
        np.testing.assert_array_equal(g,choose(d[:3],v[:3],np.array([.4,.5,.6]))[1])

    def test_pixels(self):
        x=np.full((720,1280,3),200,np.uint8)
        x[80:160,80:200]=[220,40,0]
        (base,region,bg,gray,light),area=intervene(x)
        np.testing.assert_array_equal(base,x)
        mask=candidate(x).astype(bool)
        self.assertAlmostEqual(area,float(proposals(x).reshape(12,16)[:,5].sum()),places=6)
        self.assertTrue(0<area<1)
        for v,k in ((region,mask),(bg,~mask)):
            np.testing.assert_array_equal(v[k],127)
            np.testing.assert_array_equal(v[~k],base[~k])
        np.testing.assert_array_equal(gray[:,:,0],gray[:,:,2])
        np.testing.assert_array_equal(light[0,0],140)
        self.assertEqual(intervene(gray)[1],0)

    def test_horizon(self):
        state = np.zeros((2,52))
        state[:,33] = .002
        state[:,7] = .125
        now,forecast = baselines(state)
        self.assertAlmostEqual(now[0,3],.125)
        self.assertAlmostEqual(forecast[0,3],.165)
        bounds(np.array([0,21,22]),np.array([21,22]))
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            bounds(np.array([1]),np.array([21,22]))

    def test_visual_only(self):
        z = np.arange(750).reshape(3,250)
        for name in ("shuffle","blank"):
            a = masked(z,name)
            np.testing.assert_array_equal(a[:,:58],z[:,:58])
            np.testing.assert_array_equal(a[:,58:],0 if name=="blank" else z[[2,0,1],58:])
        self.assertEqual(z[0,58],58)

    def test_shared_seed_and_independent_domains(self):
        x = np.arange(7.)[:,None]
        d = domain(x+np.ones((7,5)),x+np.zeros((7,9)))
        np.testing.assert_allclose(d["ci"],[1,1])
        z = x+np.arange(5.)
        r = domain(z,z)
        self.assertLess(r["ci"][0],0)
        self.assertGreater(r["ci"][1],0)

    def test_paired_loss_and_soft_gradient(self):
        a=torch.full((4,2,6),.02,requires_grad=True)
        b=torch.zeros_like(a)
        self.assertTrue(torch.equal(loss("matched",a,b,b),loss("kine",a,b,b)))
        loss("kine",a,b,b).backward()
        self.assertTrue(torch.isfinite(a.grad).all() and a.grad.abs().sum()>0)
        c=torch.zeros((3,1),requires_grad=True)
        loss("accept",c,torch.tensor([[1.],[.5],[0.]])).backward()
        self.assertTrue(c.grad[0]<0 and c.grad[1]==0 and c.grad[2]>0)
