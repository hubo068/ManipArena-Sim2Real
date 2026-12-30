"""Independent drive reconstruction and synthetic 72-cell control sweep."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

import numpy as np

EX = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(EX/v/"src") for v in ("v1.9","v1.8","v1.7","v1.6","v1.5","v1.3","v1.1")]
import control19 as c

spec = importlib.util.spec_from_file_location("fixture16", EX/"v1.6/tests/test_control16.py")
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


class Policy(fixture.Policy):
    def __init__(self,key,scale):
        super().__init__(scale)
        self.head = SimpleNamespace(key=key,gains=[],value=.625)

    def __call__(self,x,start,phase,goal,mode):
        if phase:
            gain = self.head.value if self.head.key == "fixed" else phase/4
            self.head.gains.append(gain)
        return super().__call__(x,start,phase,goal,mode)


class Control19(unittest.TestCase):
    def test_gain(self):
        x = np.zeros((1,68),np.float32)
        expected = np.arange(6,dtype=np.float32).reshape(1,6)
        fixed = c.Fixed(lambda z:expected,.625)
        np.testing.assert_array_equal(fixed(x),.625*expected)
        self.assertEqual(fixed.gains,[.625])
        for v in (0.,1.,float("nan"),-1.,1.1,"0.5",True):
            with self.assertRaisesRegex(ValueError,"fixed gain"):
                c.Fixed(None,v)
        x[:,25] = 1.
        with self.assertRaisesRegex(ValueError,"altered"):
            fixed(x)

    def test_selection(self):
        def mid(n,k):
            return ((np.arange(k)+.5)*n/k).astype(int)
        for task,n,a,b,k in (("blocks",72,32,18,11),("fruit",129,56,31,18),
                             ("buttons",107,47,26,15)):
            ix,sub = c.selection(task,n)
            np.testing.assert_array_equal(sub,mid(b,k))
            np.testing.assert_array_equal(ix,mid(n,a)[mid(a,b)][sub])
            self.assertEqual(len(set(ix)),k)

    def build(self):
        rows = [dict(main=dict(x=np.zeros(52), start=np.zeros(2), row=i), sign=s)
                for i,s in enumerate((1,-1))]
        old = {m:fixture.Policy(i+1) for i,m in enumerate(c.prior18.control16.METHODS)}
        trace = c.prior18.control16.crossed(fixture.simulate,fixture.Plant(),old,rows)
        old["matched"] = fixture.Policy(4)
        prior = c.prior18.control17.crossed(fixture.simulate,fixture.Plant(),old,rows,trace)
        policies = {m:old[m] for m in ("linear_goal","kine")}
        policies.update({k:Policy(k,j+4) for j,k in enumerate(c.prior18.METHODS[2:])})
        archive = c.prior18.crossed(fixture.simulate,fixture.Plant(),policies,rows,prior)
        new = {m:policies[m] for m in c.METHODS[:3]}
        new["fixed"] = Policy("fixed",5)
        return fixture.simulate, fixture.Plant(), new, rows, archive

    def test_grid(self):
        args = self.build()
        with patch.object(c,"execute",wraps=c.execute) as run:
            data = c.crossed(*args)
        self.assertEqual(run.call_count,108)
        reuse = np.zeros((2,4,18),bool)
        reuse[:,:3,:6] = True
        np.testing.assert_array_equal(data["reused"],reuse)
        for name in ("cmd","pos","qvel","ik","caps","timer_ms","drive","injection","gain"):
            np.testing.assert_array_equal(data[name][:,:3,:6],args[-1][name][:,:3])
        np.testing.assert_array_equal(data["gain"][:,0],0)
        np.testing.assert_array_equal(data["gain"][:,1],1)
        np.testing.assert_array_equal(data["gain"][:,2],np.tile([.25,.5,.75],(2,18,1)))
        np.testing.assert_array_equal(data["gain"][:,3],.625)
        for i,j,k in np.ndindex(reuse.shape):
            cmd = np.full((30,2,3),.145)
            cmd[8:] = .01*(1 if j==0 else j+2)
            injection = np.zeros_like(cmd)
            if k%2:
                injection[4:20,0,1] = (.020-.040*i)*np.sin(np.arange(1,17)*np.pi/8)
                injection[:,1] = -injection[:,0]
            drive = np.zeros_like(cmd)
            period = (15,10,30)[k//6]
            for t in range(30):
                beta = .65+.3*np.sin(2*np.pi*((t+1)/period+(k%6//2)/3))
                drive[t] = beta*cmd[t]+(1-beta)*drive[t-1]
            for key,v in (("cmd",cmd),("drive",drive),("injection",injection),("pos",drive+injection)):
                np.testing.assert_allclose(data[key][i,j,k],v,atol=1e-14,rtol=0)

    def test_fail_closed(self):
        args = self.build()
        with self.assertRaisesRegex(ValueError,"unregistered"):
            c.Pulse(args[1],"unlisted",1)
        args[-1]["real_rows"][1] = 0
        with self.assertRaisesRegex(ValueError,"origin"):
            c.crossed(*args)
        args[-1]["real_rows"][1] = 1
        args[-1]["drive"][1,2,5,20,0,0] += 1.e-4
        with self.assertRaisesRegex(ValueError,"recurrence"):
            c.crossed(*args)


if __name__=="__main__":
    unittest.main()
