"""Interventions on label timing, gain selection and paired error gradients."""
import unittest
import numpy as np
import torch

from base14 import bounds
from train14 import labels, choose, loss, model


class GainAudit(unittest.TestCase):
    def test_endpoint_at_boundary(self):
        z = np.array([21,32])
        bounds(np.array([0,21,32]), z)
        for invalid in (-1,1,20,33,53):
            with self.assertRaises((RuntimeError, ValueError, AssertionError)):
                bounds(np.array([invalid]),z)

    def test_error_and_units(self):
        d = np.zeros((1,6))
        v = np.array([[.04,0,0,0,.03,0]])
        np.testing.assert_allclose(labels(d,v,v), [[.2,.4,.6,.8]])
        np.testing.assert_allclose(labels(d,v,d), [[-.2,-.4,-.6,-.8]])
        # The worse arm can switch as the interpolation weight changes.
        np.testing.assert_allclose(labels(d,v,np.array([[.04,0,0,0,0,0]])), [[.2,.4,.35,.2]])

    def test_tie_and_abstention(self):
        d = np.zeros((3,6))
        v = d+.01
        pred = np.array([[0,-1,-2,-3],[1,2,2,1],[1,0,0,5]],dtype=float)
        a,g = choose(d,v,pred)
        np.testing.assert_equal(a,[0,.5,1])
        np.testing.assert_equal(g,v*a[:,None])
        pred[0,1] = np.nan
        with self.assertRaises((RuntimeError, ValueError, AssertionError)):
            choose(d,v,pred)

    def test_future_does_not_select(self):
        d = np.zeros((4,6))
        v = np.ones_like(d)*.005
        x = torch.arange(48).reshape(4,12).float()
        m = model(261270)
        self.assertEqual(sum(z.numel() for z in m.parameters()),52)
        before = choose(d,v,m(x).detach().numpy())
        self.assertTrue((labels(d,v,d) != labels(d,v,v)).all())
        after = choose(d,v,m(x).detach().numpy())
        for a,b in zip(before,after):
            np.testing.assert_array_equal(a,b)

    def test_paired_gradients(self):
        y = torch.arange(24).reshape(2,2,6).float()/24
        q = y + .25
        self.assertAlmostEqual(loss("track",q,y).item(),loss("recover",q,y).item())
        q[:,1] -= .5
        q.requires_grad_()
        extra = loss("recover",q,y)-loss("track",q,y)
        self.assertAlmostEqual(extra.item(),.125)
        extra.backward()
        self.assertTrue(torch.all(q.grad[:,0]>0))
        self.assertTrue(torch.allclose(q.grad[:,0],-q.grad[:,1]))

    def test_gain_gradient(self):
        a = torch.zeros(1,4,requires_grad=True)
        loss("gain",a,torch.tensor([[1.,0.,-1.,0.]])).backward()
        torch.testing.assert_close(a.grad,torch.tensor([[-.5,0.,.5,0.]]))
