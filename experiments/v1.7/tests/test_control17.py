"""V1.7 grid, replay and exact Cartesian matching on synthetic fixtures."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

import numpy as np

EX = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(EX/v/"src") for v in ("v1.7", "v1.6", "v1.5", "v1.3", "v1.1")]
import control17 as c
import control16 as archive

spec = importlib.util.spec_from_file_location("fixture16", EX/"v1.6/tests/test_control16.py")
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


class Control17(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(main=dict(x=np.zeros(52), start=np.zeros(2), row=i), sign=s)
                     for i, s in enumerate((1, -1))]
        self.policies = {m: fixture.Policy(i+1) for i, m in enumerate(archive.METHODS)}
        self.previous = archive.crossed(fixture.simulate, fixture.Plant(), self.policies, self.rows)
        self.policies["matched"] = fixture.Policy(4)

    def test_archive_and_clock(self):
        self.assertEqual(c.METHODS, ("linear_goal", "pair", "kine", "matched"))
        self.assertEqual(c.CASES, ("clean", "y20", "wave", "lag", "lag_y20", "lag_wave",
                                   "slew", "slew_y20", "slew_wave"))
        with patch.object(c, "execute", wraps=c.execute) as call:
            out = c.crossed(fixture.simulate, fixture.Plant(), self.policies, self.rows, self.previous)
        self.assertEqual(call.call_count, 36)
        expected = np.zeros((2, 4, 9), bool)
        old_cases = [0,1,2,6,7,8]
        expected[:, :3, old_cases] = True
        np.testing.assert_array_equal(expected, out["reused"])
        self.assertEqual(expected.dtype, out["reused"].dtype)
        for name, value in self.previous.items():
            got = out[name]
            if name not in ("sign", "real_rows", "start_xyz", "d_goal"):
                got = got[:, :3, old_cases]
            np.testing.assert_array_equal(got, value)
        self.assertFalse(out["qvel"].any())
        for i, j, k in np.ndindex(expected.shape):
            rate, pulse = divmod(k, 3)
            inj = np.zeros((30,2,3))
            sign = 1-2*i
            if pulse == 1:
                inj[4:8,0,1] = .020*sign
            elif pulse == 2:
                inj[4:20,0,1] = .020*sign*np.sin(np.arange(1,17)*np.pi/8)
            inj[:,1] = -inj[:,0]
            cmd = np.full_like(inj, .145)
            cmd[8:] = .01*(j+1)
            drive = np.empty_like(cmd)
            prev = np.zeros((2,3))
            for tick in range(30):
                beta = (1., .65, .65+.3*np.sin((tick+1)*2*np.pi/15.))[rate]
                prev = drive[tick] = prev*(1-beta)+beta*cmd[tick]
            for name, ref in (("drive",drive), ("cmd",cmd), ("pos",drive+inj), ("injection",inj)):
                np.testing.assert_allclose(out[name][i,j,k], ref, atol=1e-14, rtol=0)

    def test_reject_mismatch_before_rollout(self):
        for field in ("sign", "real_rows", "start_xyz", "qvel", "drive"):
            previous = dict(self.previous)
            previous[field] = previous[field].copy()
            previous[field].flat[0] = np.nan if field == "drive" else 4
            with self.subTest(field=field), patch.object(c,"execute") as call:
                with self.assertRaisesRegex(ValueError, "V1.6"):
                    c.crossed(fixture.simulate, fixture.Plant(), self.policies, self.rows, previous)
                call.assert_not_called()

    def test_reject_drift(self):
        for field, msg in (("cmd", "early command"), ("pos","early motion"),
                           ("d_goal","first D prediction")):
            previous = dict(self.previous)
            previous[field] = previous[field].copy()
            previous[field].flat[0] += .01
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, msg):
                c.crossed(fixture.simulate, fixture.Plant(), self.policies, self.rows, previous)

    def test_cartesian_projection(self):
        rng = np.random.default_rng(12)
        clean, full = rng.normal(size=(2,7,52)).astype("f")
        with patch.object(archive,"augment",return_value=full):
            got = c.matched(clean, None, None, None)
        keys = [0,1,2,7,8,9,26,27,28,33,34,35]
        expected = clean.copy()
        expected[:,keys] = full[:,keys]
        np.testing.assert_array_equal(got, expected)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "SciPy on experiment host")
    def test_exact_fk_matching_and_common_future(self):
        n = 1024
        five = np.array([14,15,16,21,22,23])

        def predict(_, x, scales):
            y = np.zeros((len(x), 56), "f")
            y[:,five] = x[:,14:20]*.08
            return y

        h = SimpleNamespace(XYZ=np.array([0,1,2,7,8,9]), FIVE=five,
                            feature=lambda obs,*_: obs["x"], design=fixture.design,
                            predict=predict)
        rng = np.random.default_rng(12)
        fit = dict(x=rng.normal(0.,.01,(n+20,52)).astype("f"),
                   y=rng.normal(0.,.01,(n+20,56)).astype("f"),
                   sizes=np.array([n+20]),start=np.zeros((n+20,2),"f"))
        snapshot = fit["x"].copy()
        args = (fit, 261270, "fruit", {}, None, np.arange(n), np.zeros((n,6)))
        with patch.dict(sys.modules, head10=h, coords03=fixture.GEOMETRY):
            a, y, lin = c.examples(*args)
            b, z, base = archive.examples(*args)
        np.testing.assert_array_equal(snapshot, fit["x"])
        for lhs, rhs in zip((a, y, lin), (b, z, base)):
            np.testing.assert_array_equal(lhs[:,0], rhs[:,0])
        xyz = np.r_[h.XYZ,h.XYZ+26]
        rest = np.setdiff1d(np.arange(52), xyz)
        np.testing.assert_array_equal(a[:,:,xyz], b[:,:,xyz])
        np.testing.assert_array_equal(a[:,1,rest], a[:,0,rest])
        self.assertFalse(np.array_equal(a[:,1,rest], b[:,1,rest]))
        self.assertFalse(np.array_equal(a[:,1,52:58], b[:,1,52:58]))
        self.assertFalse(np.array_equal(lin[:,1], base[:,1]))
        for design, label, linear in ((a,y,lin), (b,z,base)):
            absolute = (label+linear+design[:,:,52:58])*.05 + design[:,:,h.XYZ]
            np.testing.assert_allclose(absolute[:,0], absolute[:,1], atol=1.e-7, rtol=0)


if __name__ == "__main__":
    unittest.main()
