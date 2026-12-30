"""Synthetic control checks for three response phases and scalar-gate isolation."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

import numpy as np

EX = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(EX/v/"src") for v in ("v1.8","v1.7","v1.6","v1.5","v1.3","v1.1")]
import control18 as c

spec = importlib.util.spec_from_file_location("fixture16", EX/"v1.6/tests/test_control16.py")
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


class TestPolicy(fixture.Policy):
    def __init__(self,key,scale):
        super().__init__(scale)
        self.head = SimpleNamespace(key=key,gains=[])

    def __call__(self,x,start,phase,goal,mode):
        if phase:
            self.head.gains.append(phase/4.)
        return super().__call__(x,start,phase,goal,mode)


class Control18(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(main=dict(x=np.zeros(52), start=np.zeros(2), row=i), sign=s)
                     for i,s in enumerate((1,-1))]
        old = {m:fixture.Policy(i+1) for i,m in enumerate(c.control16.METHODS)}
        trace = c.control16.crossed(fixture.simulate,fixture.Plant(),old,self.rows)
        old["matched"] = fixture.Policy(4)
        self.archive = c.control17.crossed(fixture.simulate,fixture.Plant(),old,self.rows,trace)
        self.policies = {m:old[m] for m in ("linear_goal","kine")}
        self.policies.update({k:TestPolicy(k,j+4) for j,k in enumerate(c.METHODS[2:])})

    def run_grid(self):
        return c.crossed(fixture.simulate,fixture.Plant(),self.policies,self.rows,self.archive)

    def test_grid(self):
        with patch.object(c,"execute",wraps=c.execute) as run:
            data = self.run_grid()
        self.assertEqual(run.call_count,64)
        reuse = np.zeros((2,6,6),bool)
        reuse[:,:2,:2] = True
        np.testing.assert_array_equal(data["reused"],reuse)
        for name in ("cmd","pos","qvel","ik","caps","timer_ms","drive","injection"):
            expected = self.archive[name][np.ix_([0,1],[0,2],[6,8])]
            np.testing.assert_array_equal(data[name][:,:2,:2],expected)
        np.testing.assert_array_equal(data["gain"][:,0],0)
        np.testing.assert_array_equal(data["gain"][:,1],1)
        np.testing.assert_array_equal(data["gain"][:,2:],np.tile([.25,.5,.75],(2,4,6,1)))
        for i,j,k in np.ndindex(reuse.shape):
            cmd = np.full((30,2,3),.145)
            cmd[8:] = .01*(1 if j==0 else j+2)
            injection = np.zeros_like(cmd)
            if k%2:
                injection[4:20,0,1] = (.020- .040*i)*np.sin(np.arange(1,17)*np.pi/8)
                injection[:,1] = -injection[:,0]
            drive = np.zeros_like(cmd)
            for t in range(30):
                beta = .65+.3*np.sin(2*np.pi*((t+1)/15+(k//2)/3))
                drive[t] = beta*cmd[t]+(1-beta)*drive[t-1]
            for key,v in (("cmd",cmd),("drive",drive),("injection",injection),("pos",drive+injection)):
                np.testing.assert_allclose(data[key][i,j,k],v,atol=1e-14,rtol=0)

    def test_selection(self):
        for task,n,old,new in (("blocks",72,32,18),("fruit",129,56,31),("buttons",107,47,26)):
            ix,sub = c.selection(task,n)
            np.testing.assert_array_equal(sub,np.floor((np.arange(new)+.5)*old/new))
            np.testing.assert_array_equal(ix,np.floor((sub+.5)*n/old))

    def test_fail_closed(self):
        self.archive["reused"][1,2,6] = False
        with self.assertRaisesRegex(ValueError,"axes"):
            self.run_grid()
        self.archive["reused"][1,2,6] = True
        self.policies["no_joint"].head.key = "adaptive"
        with self.assertRaisesRegex(ValueError,"misrouting"):
            self.run_grid()
        self.policies["no_joint"].head.key = "no_joint"
        self.archive["drive"][0,0,6,4,1,2] += .0001
        with self.assertRaisesRegex(ValueError,"recurrence"):
            self.run_grid()

    def test_training_joint_restore(self):
        rng = np.random.default_rng(14)
        n = 1024
        fit = dict(x=rng.normal(0.,.1,(n+20,52)).astype("f"),sizes=np.array([n+20]))
        scales = dict(xm=np.ones(52,"f"), xs=np.full(52,.5,"f"))
        x = rng.normal(size=(3072,2,68)).astype("f")
        x[...,14:26] = 0.
        with patch.object(c.control16,"examples",return_value=(x.copy(),None,None)):
            out,_,_ = c.examples(fit,17,"blocks",scales,None,np.arange(n),None)
        idx = (np.arange(n)[:,None]+[5,10,15]).ravel()
        q = fit["x"][idx,14:26]
        shifted = (q + c.control16.history(n,17)[0]).astype("f")
        np.testing.assert_array_equal(out[:,0,14:26],(q-1)*2)
        np.testing.assert_array_equal(out[:,1,14:26],(shifted-1)*2)
        out[...,14:26] = 0.
        np.testing.assert_array_equal(x,out)
        scales["xs"][18] = 0
        with self.assertRaisesRegex(ValueError,"scales"):
            c.joint_features(q,scales)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"Torch on experiment host")
    def test_gate_and_frozen_path(self):
        import torch
        self.assertEqual(sum(p.numel() for p in c.gate(42).parameters()),2241)
        x = torch.ones(3,2,68)
        for k,slots in (("adaptive",[]),("no_pose",[3,4,5,10,11,12]),
                        ("no_joint",list(range(14,26))),("no_history",list(range(26,52)))):
            expected = x.clone()
            expected[...,slots] = 0.
            self.assertTrue(torch.equal(c.mask(x,k),expected))
            self.assertTrue(torch.all(x==1))
        scales = dict(xm=np.zeros(52,"f"),xs=np.ones(52,"f"))
        seen = []
        inp = torch.zeros((1,68))
        def teacher(z):
            self.assertTrue(torch.equal(z,inp))
            return torch.ones((1,6))
        def scalar(z):
            seen.append(z.clone())
            return z[:,14:15]
        for key in c.METHODS[2:]:
            head = c.Gated(teacher,scalar,key,scales)
            head.q = np.ones(12,"f")
            got = head(inp)
            self.assertTrue(torch.all(seen[-1][:,14:26]==(0 if key=="no_joint" else 1)))
            expected = .5 if key=="no_joint" else 1/(1+np.exp(-1))
            np.testing.assert_allclose(got.numpy(),expected,atol=1e-7)
            with self.assertRaisesRegex(ValueError,"causal"):
                head(inp)


if __name__=="__main__":
    unittest.main()
