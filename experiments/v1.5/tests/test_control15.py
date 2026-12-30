"""Synthetic paired observations and logged plant interventions."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

import numpy as np

EX = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(EX/v/"src") for v in ("v1.5", "v1.3", "v1.1")]
import control15 as c


class Plant:
    _mj = SimpleNamespace(mj_forward=lambda m,d: None)
    m = object()

    def reset(self, _):
        self.d = SimpleNamespace(time=0., qvel=np.zeros(12))

    def step(self, cmd, rot):
        self.d.time += 1./30.
        self.d.qvel += 1.
        return cmd

    def observe(self):
        pass

    def half(self):
        pass


class Policy:
    code = 0.

    def __init__(self, scale):
        self.scale = scale

    def __call__(self, x, start, phase, goal, mode):
        self.timer.append(.15)
        if mode != ("linear_goal" if self.scale == 1 else "guided"):
            raise AssertionError("routing")
        if phase == 0:
            return np.full(6, .01)
        return goal*self.scale


def simulate(plant, x, start, callback, mode, disturbance, warm=False):
    if disturbance != 0:
        raise AssertionError("duplicate pulse")
    plant.reset(x[14:26])
    if warm:
        plant.d.qvel[:] = 20*x[40:52].astype(float)
    goal = callback(x, start, 0, None, mode)
    cmd = np.full((30, 2, 3), .145)
    for j, (lo, hi) in enumerate(((8, 15), (15, 23), (23, 30)), 1):
        cmd[lo:hi] = callback(x, start, j, goal, mode).reshape(2, 3)
    return np.stack([plant.step(a, None) for a in cmd]), cmd, 0, goal


def design(x, d, gap, phase, enabled):
    return np.column_stack([x, d/.05, gap/.15, np.eye(3)[phase-1]]).astype("f")


class Control15(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(main=dict(x=np.zeros(52), start=np.zeros(2), row=i), sign=s)
                     for i, s in enumerate((1, -1))]
        for row in self.rows:
            row["main"]["x"][40:52] = np.arange(12)*.023*row["sign"]
        self.policies = {m: Policy(i+1) for i, m in enumerate(("linear_goal","pair","project"))}

    def test_grid_clock_and_axis(self):
        out = c.crossed(simulate, Plant(), self.policies, self.rows)
        self.assertEqual(c.CASES, ("clean", "y20", "wave", "warm", "warm_y20", "warm_wave"))
        self.assertEqual(out["pos"].shape, (2, 3, 6, 30, 2, 3))
        np.testing.assert_array_equal(out["sign"], [1,-1])
        np.testing.assert_array_equal(out["real_rows"], [0,1])
        np.testing.assert_array_equal(out["d_goal"], np.full((2, 6), .01))
        expected = np.zeros_like(out["pos"])
        self.assertEqual(out["qvel"].shape,(2,3,6,12))
        for i,j,k in np.ndindex(2,3,6):
            s = self.rows[i]["sign"]
            if k%3 == 1:
                expected[i,j,k,4:8,0,1] = .020*s
            elif k%3 == 2:
                expected[i,j,k,4:20,0,1] = .020*s*np.sin(np.arange(1,17)*np.pi/8)
            expected[i,j,k,:,1] = -expected[i,j,k,:,0]
            vel = np.asarray(self.rows[i]["main"]["x"],"f")[40:52].astype(float)
            np.testing.assert_array_equal(out["qvel"][i,j,k],vel*(20 if k>=3 else 0))
            self.assertTrue(np.all(out["cmd"][i,j,k,:8] == .145))
            self.assertTrue(np.all(out["cmd"][i,j,k,8:] == .01*(j+1)))
        np.testing.assert_allclose(out["injection"], expected, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(out["pos"]-out["cmd"], out["injection"])

    def test_fail_closed(self):
        for case,sign in (("x10", 1), ("y20", 0)):
            with self.assertRaises(ValueError):
                c.Pulse(Plant(), case, sign)
        with self.assertRaisesRegex(ValueError, "branches"):
            c.crossed(simulate, Plant(), {}, self.rows)
        def wrong(*args,**kwargs):
            pos, cmd, ik, d = simulate(*args,**kwargs)
            cmd[0] = cmd[-1]
            return pos, cmd, ik, d
        with self.assertRaisesRegex(ValueError, "early command"):
            c.crossed(wrong, Plant(), self.policies, self.rows)
        self.policies["project"].code = .3
        with self.assertRaisesRegex(ValueError, "confidence"):
            c.crossed(simulate, Plant(), self.policies, self.rows)

    def test_repeated_reset(self):
        p = c.Pulse(Plant(), "y20", 1)
        for _ in range(2):
            p.reset(None)
            values = np.zeros((2,3))
            for t in range(30):
                step = p.step(values, None)
                self.assertEqual(step[0,1], .02 if 4 <= t < 8 else 0.)
            self.assertFalse(values.any())

    def test_archived_y20_adapter(self):
        # Use the actual V1.0 input adapter with no simulation dependencies.
        spec = importlib.util.spec_from_file_location("historical", EX/"v1.0/src/control10.py")
        old = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, feedback09=SimpleNamespace(XYZ=None, rollout=None)):
            spec.loader.exec_module(old)
        commands = np.random.default_rng(261270).normal(size=(30,2,3))
        for sign in (-1, 1):
            for mode, pulse in (("clean", 0), ("y20", sign)):
                reference = old._Execution(Plant(), None, pulse, False)
                wrapped = old._Execution(c.Pulse(Plant(), mode, sign), None, 0, False)
                reference.reset(None)
                wrapped.reset(None)
                for value in commands:
                    np.testing.assert_array_equal(reference.step(value, None), wrapped.step(value, None))

    def test_initial_velocity_readback(self):
        spec = importlib.util.spec_from_file_location("historical", EX/"v1.0/src/control10.py")
        old = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, feedback09=SimpleNamespace(XYZ=None, rollout=None)):
            spec.loader.exec_module(old)
        x = np.asarray(self.rows[1]["main"]["x"],"f")
        pulse = c.Pulse(Plant(), "warm_wave", -1)
        wrapped = old._Execution(pulse, x, 0, True)
        wrapped.reset(None)
        wrapped.step(np.zeros((2,3)),None)
        np.testing.assert_array_equal(pulse.qvel,20*x[40:52].astype(float))
        def cold(*args,**kwargs):
            return simulate(*args)
        with self.assertRaisesRegex(ValueError, "incorrect initial speed"):
            c.crossed(cold, Plant(), self.policies, self.rows)

    def test_paired_labels(self):
        n = 1024
        h = SimpleNamespace(XYZ=np.array([0,1,2,7,8,9]), FIVE=np.array([14,15,16,21,22,23]),
                            feature=lambda obs,*_: obs["x"], design=design,
                            predict=lambda _, x, s: np.zeros((len(x),56), "f"))
        fit = dict(x=np.zeros((n+20,52),"f"),y=np.zeros((n+20,56),"f"),
                   sizes=np.array([n+20]),start=np.zeros((n+20,2),"f"))
        d = np.zeros((n,6))
        d[:, 0] = np.linspace(0., .04, n)
        args = (fit, 261270, "fruit", {}, None)
        with patch.dict(sys.modules, head10=h):
            a, y, linear = c.examples(*args, np.arange(n), d)
            fit["y"][:,14] = .05
            b, z, second = c.examples(*args, np.arange(n), d)
            with self.assertRaisesRegex(ValueError, "episode boundary"):
                c.examples(*args, np.arange(n)+1, d)
        self.assertEqual((a.shape, y.shape), ((3072,2,68), (3072,2,6)))
        self.assertEqual((a.dtype, y.dtype), (np.float32, np.float32))
        self.assertFalse(fit["x"].any() or a[:,:,67].any())
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(linear,second)
        self.assertEqual(linear.dtype,np.float32)
        np.testing.assert_allclose(z[:,:,0]-y[:,:,0],1.,atol=1.e-6)
        rng = np.random.default_rng([261270,15])
        amp = rng.normal(0.,.012,(n,6)).repeat(3,0)
        phi = rng.uniform(0.,2*np.pi,(n,1)).repeat(3,0)
        angles = phi + np.tile([5,10,15],n)[:,None]*np.pi/8
        shift = (amp*np.sin(angles)).astype("f")
        previous = amp*np.sin(angles-np.pi/8)
        np.testing.assert_allclose(a[:,1][:,h.XYZ],shift,atol=1.e-8)
        np.testing.assert_allclose(a[:,1][:,h.XYZ+26],shift-previous,atol=1.e-8)
        self.assertFalse(a[:,:,:52][:,:,[*range(14,26),*range(40,52)]].any())
        phase = np.tile(np.array([1,2,3]), n)
        for col, delta in enumerate((np.zeros_like(shift),shift)):
            gap = d.repeat(3,axis=0)-delta
            np.testing.assert_allclose(a[:,col,58:64],gap/.15,atol=1.e-6)
            corr = (gap/(4-phase[:,None])).reshape(-1,2,3)
            corr /= np.maximum(1., np.linalg.norm(corr,axis=2,keepdims=True)/.05)
            np.testing.assert_allclose(linear[:,col],corr.reshape(-1,6)/.05,atol=1.e-6)
            np.testing.assert_allclose(y[:,col],(-delta-corr.reshape(-1,6))/.05,atol=1.e-6)


if __name__ == "__main__":
    unittest.main()
