"""Synthetic, CPU-only checks of the confidence feature, label and fold contracts."""
import unittest
import numpy as np
import torch
from base13 import roles
from train13 import (signals, events, normalize, reference, generate, confidence,
                     materialize, fingerprint)
from pathlib import Path


class Trust(unittest.TestCase):
    def test_disjoint_episodes(self):
        ids = np.repeat(np.arange(96),64)
        masks = roles(ids)
        expected = ((0,1,3,4),(2,),(5,))
        for mask, folds in zip(masks, expected):
            np.testing.assert_array_equal(mask,np.isin(ids%6,folds))
        ids[-1] = 0
        with self.assertRaises(ValueError):
            roles(ids)

    def test_consensus_and_symmetry(self):
        n=3
        anchor = np.zeros((n,6))
        models = np.zeros((n,3,6))
        models[:,0,2] = .03
        d = np.tile([0,0,.05,0,0,0],(n,1))
        clip = np.ones((n,3))
        raw,v = signals(d,anchor,models,clip,np.zeros(n))
        flip,v2 = signals(d,anchor,models[:,::-1],clip,np.zeros(n))
        np.testing.assert_allclose(v,v2)
        np.testing.assert_allclose(raw,flip)
        np.testing.assert_allclose(raw[0,:8],[.05,0,.01,0,np.sqrt(.0002),0,1,0])
        self.assertEqual(v[0,2],.01)
        models[:,1,3] = np.nan
        with self.assertRaises(ValueError):
            signals(d,anchor,models,clip,np.zeros(n))

    def test_label_strict_and_larger_arm(self):
        a = np.zeros((1024,6))
        v = a.copy()
        t = a.copy()
        v[:,0], v[:,4] = .01,.02
        t[:200,0] = .01
        t[200:400] = v[200:400]
        t[400:] = v[400:]/2
        y = events(a,v,t)
        self.assertEqual(y.sum(),200)
        self.assertTrue(y[200:400].all() and not y[400:].any())

    def test_fit_only_and_no_truth_in_prediction(self):
        x=np.random.default_rng(13).normal(size=(1024,12))
        sc=reference(x)
        with self.assertRaises(ValueError):
            reference(np.vstack([x,x]))
        z=normalize(x,sc)
        d=np.zeros((1024,6))
        v=np.full_like(d,.005)
        model=confidence(7)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.zero_()
        p,g=generate(model,z,d,v)
        self.assertTrue((p==.5).all())
        np.testing.assert_array_equal(g[:,2],v/2)
        events(d,v,x[:,:6])
        np.testing.assert_array_equal(generate(model,z,d,v)[1],g)

    def test_budget_guard_before_first_step(self):
        self.assertEqual(fingerprint(confidence(42)),fingerprint(confidence(42)))
        with self.assertRaises(ValueError):
            materialize(Path("."),"synthetic","confidence",42,np.zeros((1024,11),"f"),
                        np.ones((1024,1),"f"),{},"pilot")
