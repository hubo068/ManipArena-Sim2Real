"""Synthetic response clocks, 24 frozen D branches and 54 routed alternatives."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

import numpy as np

EX = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(EX/v/"src") for v in ("v2.0","v1.9","v1.8","v1.7","v1.6","v1.5","v1.3","v1.1")]
import control20 as c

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


def simulate(plant, x, start, callback, mode, disturbance):
    # Synthetic 5-step handoff. Supply live feedback after each packet.
    if disturbance or x[26+np.asarray(c.XYZ)].any():
        raise AssertionError("initial hold")
    plant.reset(x[14:26])
    p0 = callback(x,start,0,None,mode)
    np.testing.assert_array_equal(p0,0.)
    goal = x[c.XYZ].astype(float)+p0[42:][c.XYZ]
    now = x.copy()
    cmd,obs = [], []
    for p, length in enumerate((8,7,8,7)):
        proposed = p0 if not p else callback(now,start,p,goal,mode)
        xyz = now[c.XYZ]+.5*proposed[14+np.asarray(c.XYZ)]
        for _ in range(length):
            cmd.append(xyz.reshape(2,3))
            obs.append(plant.step(cmd[-1],None))
        if p:
            now[c.XYZ] = obs[-1].ravel()
    return np.stack(obs),np.stack(cmd),0,goal


class Control20(unittest.TestCase):
    def build(self):
        rows = [dict(main=dict(x=np.zeros(52), start=np.zeros(2), row=i), sign=s)
                for i,s in enumerate((1,-1))]
        prior = c.prior19.prior18
        old = {m:fixture.Policy(i+1) for i,m in enumerate(prior.control16.METHODS)}
        trace = prior.control16.crossed(fixture.simulate,fixture.Plant(),old,rows)
        old["matched"] = fixture.Policy(4)
        trace17 = prior.control17.crossed(fixture.simulate,fixture.Plant(),old,rows,trace)
        policies = {m:old[m] for m in ("linear_goal","kine")}
        policies.update({k:Policy(k,j+4) for j,k in enumerate(prior.METHODS[2:])})
        archive = prior.crossed(fixture.simulate,fixture.Plant(),policies,rows,trace17)
        new = {m:policies[m] for m in c.prior19.METHODS[:3]}
        new["fixed"] = Policy("fixed",5)
        prev = c.prior19.crossed(fixture.simulate,fixture.Plant(),new,rows,archive)
        goals = dict(d=prev["d_goal"].copy())
        for k, name in enumerate(c.SOURCES):
            goals[name] = .005*(k+1)+np.arange(12).reshape(2,6)*.0001
        for r in rows:
            r["main"]["x"][26+np.asarray(c.XYZ)] = .03
        return simulate, fixture.Plant(), rows, prev, goals

    def test_grid(self):
        self.assertEqual(c.METHODS, (
            "d_linear","d_kine","d_adaptive","d_fixed","A_linear","B_linear","C_linear",
            "D_linear","E_linear","F_linear","A_state_linear","A_grid_linear","E_state_linear"))
        args = self.build()
        with patch.object(c,"execute",wraps=c.execute) as run:
            data = c.crossed(*args)
        self.assertEqual(run.call_count,108)
        reuse = np.zeros((2,13,6),bool)
        reuse[:,:4] = True
        np.testing.assert_array_equal(data["reused"],reuse)
        for name in ("cmd","pos","qvel","ik","caps","timer_ms","drive","injection","gain"):
            np.testing.assert_array_equal(data[name][:,:4],args[-2][name][:,:,:6])
        np.testing.assert_array_equal(data["gain"][:,4:],0)
        np.testing.assert_array_equal(data["cmd"][:,4:,:,:8],0)
        for j,source in enumerate(c.SOURCES,4):
            for i in range(2):
                initial = args[2][i]["main"]["x"]
                self.assertTrue(np.all(initial[26+np.asarray(c.XYZ)]==.03))
                at15 = data["cmd"][i,j,:,14].reshape(6,6)
                np.testing.assert_allclose(at15,np.tile(args[-1][source][i]/6,(6,1)),
                                           rtol=0,atol=1.e-12)

    def test_proposal(self):
        net = c.Linear()
        x = np.zeros(52,dtype=np.float32)
        x[c.XYZ] = np.arange(6)
        np.testing.assert_array_equal(net(x,None,0,None,"linear_goal"),0.)
        for p in (1,2,3):
            target = np.r_[.3,.4,0.,0.,0.,-.03]+x[c.XYZ]
            packet = net(x,None,p,target,"linear_goal")
            expected = np.zeros(56)
            expected[[14,15,23]] = [.03,.04,-.03/(4-p)]
            np.testing.assert_allclose(packet,expected,atol=1e-14)
        self.assertEqual(net.caps,3)

    def test_goals_and_references(self):
        _,_,rows,_,goals = self.build()
        archive = {"real_"+k:v for k,v in goals.items()}
        archive["real_rows"] = np.arange(len(rows))
        archive["real_truth"] = np.full((2,6),np.nan)
        selected = c.endpoints(archive,rows,[1,0])
        self.assertEqual(set(selected),set(goals))
        for name,value in goals.items():
            np.testing.assert_array_equal(selected[name],value[::-1])
        archive["real_rows"] = np.array([1,0])
        with self.assertRaisesRegex(ValueError,"origin"):
            c.endpoints(archive,rows,[0])
        archive["real_rows"] = np.arange(len(rows))
        archive["real_A_grid"][0,0] = np.nan
        with self.assertRaisesRegex(ValueError,"A_grid"):
            c.endpoints(archive,rows,[0])

    def test_target_isolation(self):
        args = self.build()
        a = c.crossed(*args)
        args[-1]["A_grid"][0] *= -1
        b = c.crossed(*args)
        for key in ("pos","cmd"):
            np.testing.assert_array_equal(a[key][1],b[key][1])
            others = np.arange(13)!=11
            np.testing.assert_array_equal(a[key][0,others],b[key][0,others])
            np.testing.assert_array_equal(a[key][0,11,:,:8],b[key][0,11,:,:8])
            self.assertTrue(np.all(a[key][0,11,:,14]!=b[key][0,11,:,14]))

    def test_fail_closed(self):
        args = self.build()
        args[-1]["d"][1,0] += .001
        with self.assertRaisesRegex(ValueError,"batch D"):
            c.crossed(*args)
        args[-1]["d"] = args[-2]["d_goal"].copy()
        args[-2]["real_rows"][1] = 0
        with self.assertRaisesRegex(ValueError,"origin"):
            c.crossed(*args)
        args[-2]["real_rows"][1] = 1
        args[-2]["drive"][1,2,5,20,0,0] += 1.e-4
        with self.assertRaisesRegex(ValueError,"recurrence"):
            c.crossed(*args)


if __name__=="__main__":
    unittest.main()
