"""Objective, activation, covariate and domain checks without hardware."""
import unittest
import numpy as np
import torch
from attribution15 import masked, domain, baselines
from train15 import choose,direction,projected,loss
from base15 import bounds
from control13 import _clip


class AttributionChecks(unittest.TestCase):
    def test_tied_and_worst_arm(self):
        d = np.zeros((3,6))
        v = np.array([[1.,0,0,0,-1,0]]*3)
        target = np.array([[1.,0,0,0,1,0],[1.,0,0,0,2,0],[0,1,0,0,0,0]])
        np.testing.assert_array_equal(direction(d,v,target).ravel(),[1,0,0])
        a,y = choose(d,v,np.array([.4,.5,.6]))
        np.testing.assert_array_equal(a,[-.25,0,.25])
        np.testing.assert_array_equal(y,a[:,None]*v)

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

    def test_projected_forward(self):
        rng = np.random.default_rng(52)
        a,b = (rng.normal(size=(36,2,6)) for _ in range(2))
        actual = projected(torch.tensor(a),torch.tensor(b)).numpy()
        np.testing.assert_allclose(actual+b,_clip((a+b)*.05)/.05,atol=1e-12)
        v = np.zeros((1,2,6))
        v[0,0,[0,3]] = [2.,.3]
        t = torch.tensor(v)
        np.testing.assert_allclose(projected(t,t*0).numpy()[0,0],[1,0,0,.3,0,0])

    def test_loss_and_gradients(self):
        a = torch.full((4,2,6),.02,requires_grad=True)
        b = torch.zeros_like(a)
        self.assertTrue(torch.allclose(loss("pair",a,b,b),loss("project",a,b,b)))
        loss("project",a,b,b).backward()
        self.assertTrue(torch.isfinite(a.grad).all() and a.grad.abs().sum()>0)
        self.assertLess(loss("project",a*100,b,b),loss("pair",a*100,b,b))
        c = torch.tensor([[-1.],[1.]],requires_grad=True)
        loss("direction",c,torch.tensor([[1.],[0.]])).backward()
        self.assertTrue(c.grad[0]<0 and c.grad[1]>0)
