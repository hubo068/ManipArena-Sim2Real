"""Exercise signed finite labels, image contrast, and unchanged fitting objective."""
import unittest
import numpy as np
import torch
from attribution16 import masked,domain,isolated
from attribution15 import baselines
from train16 import choose,direction,loss
from base16 import bounds


class FiniteChecks(unittest.TestCase):
    def test_signed_neutral_and_worst_arm_switch(self):
        d = np.zeros((6,6))
        v = np.zeros_like(d)
        v[:,0]=.04
        y=np.zeros_like(v)
        y[:,0]=[.03,-.02,.001,0.,.015,.005]
        y[4,3]=.06
        np.testing.assert_array_equal(direction(d,v,y).ravel(),[1,0,.5,.5,.5,.5])
        a,g=choose(d[:3],v[:3],np.array([.4,.5,.6]))
        np.testing.assert_array_equal(a,[-.25,0,.25])
        np.testing.assert_array_equal(g,a[:,None]*v[:3])
        # Scoring labels cannot change the deployed decision.
        direction(d,v,y[::-1])
        np.testing.assert_array_equal(g,choose(d[:3],v[:3],np.array([.4,.5,.6]))[1])

    def test_innovation_cancels_common_bias(self):
        d=np.zeros((9,6))
        a,b=np.random.default_rng(123).normal(size=(2,9,6))
        np.testing.assert_allclose(isolated(d,a+b,b),.25*a,atol=1e-14)
        np.testing.assert_array_equal(isolated(d,a,a),d)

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
        self.assertTrue(torch.equal(loss("pair",a,b,b),loss("kine",a,b,b)))
        loss("kine",a,b,b).backward()
        self.assertTrue(torch.isfinite(a.grad).all() and a.grad.abs().sum()>0)
        c=torch.zeros((3,1),requires_grad=True)
        loss("finite",c,torch.tensor([[1.],[.5],[0.]])).backward()
        self.assertTrue(c.grad[0]<0 and c.grad[1]==0 and c.grad[2]>0)
