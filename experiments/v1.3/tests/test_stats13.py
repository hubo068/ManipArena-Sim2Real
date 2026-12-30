"""Synthetic V1.3 probes. No model fitting, recording access or simulation."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import stats13 as s


def trial(task):
    n = s.REAL[task]
    p = np.zeros((n, 2, 2, 30, 2, 3))
    c = np.zeros_like(p)
    signs = np.random.default_rng([261280, n]).choice([-1, 1], n)
    p[..., 0, 0] = .003
    p[..., 0, 2] = .004
    p[:, :, 1, 7, :, 1] = signs[:, None, None]*np.array([.02, -.02])
    p[:, :, 1, 20:, 1, 1] = signs[:, None, None]*-.012
    c[..., 0, 2] = .004
    take = s.selection(task)
    grid = (len(take), 3, 3, 2)

    def expand(x):
        return np.broadcast_to(x[take, :1][:, None], (*grid, 30, 2, 3)).copy()

    loop = dict(pos=expand(p), cmd=expand(c), baseline_pos=p[0], baseline_cmd=c[0],
                d_goal=np.zeros((len(take), 6)), sign=signs[take], real_rows=take, p=np.full(len(take), .4),
                goals=np.zeros((len(take), 3, 6)), ik=np.zeros(grid, int),
                caps=np.zeros(grid, int), timer_ms=np.ones((*grid, 4)))
    return loop, p, c, np.zeros((n, 30, 2, 3))


class TestStats13(unittest.TestCase):
    def test_registry_and_signs(self):
        keys = s.expected_ids()
        self.assertEqual(len(set(keys)), 34902)
        self.assertEqual(len(keys), 34902)
        self.assertEqual(sum("_loop_" in k for k in keys), 17010)
        for task, n in s.REAL.items():
            k = s.LOOP[task]
            take = (2*np.arange(k)+1)*n//(2*k)
            np.testing.assert_array_equal(s.selection(task), take)
            frozen = np.random.default_rng([261280, n]).choice([-1, 1], n)
            np.testing.assert_array_equal(s.signs(task), frozen[take])
            self.assertNotIn(f"{task}_261270_loop_000_d_linear_goal_clean", keys)
            self.assertIn(f"{task}_261276_loop_{take[-1]:03d}_fused_adaptive_pulse", keys)

    def test_grid_origins_units_and_causality(self):
        task = "blocks"
        loop, _, _, ref = trial(task)
        orig = dict(real=np.arange(s.REAL[task]), sim=np.arange(s.SIM[task]))
        goals = {d+"_rows": v for d, v in orig.items()}
        goals.update({d+"_"+src: np.zeros((len(v), 6)) for d, v in orig.items() for src in s.SOURCES})
        goals["prior"] = np.array(.25)
        for d in orig:
            goals[d+"_p"] = np.full(len(orig[d]),.4)
        s.check_origins(task, goals, loop, orig)
        goals["sim_fused"][0,1] += .001
        with self.assertRaisesRegex(ValueError,"fusion"):
            s.check_origins(task,goals,loop,orig)
        goals["sim_fused"][0,1] -= .001
        loop["p"][0] = .5
        with self.assertRaisesRegex(ValueError,"confidence pairing"):
            s.check_origins(task,goals,loop,orig)
        loop["p"][0] = .4
        loop["sign"][0] *= -1
        with self.assertRaisesRegex(ValueError, "sign"):
            s.check_origins(task, goals, loop, orig)
        loop["sign"][0] *= -1
        loop["goals"][0, 0, 1] += .001
        with self.assertRaisesRegex(ValueError, "pairing"):
            s.check_origins(task, goals, loop, orig)
        goals["sim_visual"][0, 0] = .051
        with self.assertRaisesRegex(ValueError, "cap"):
            s.check_origins(task, goals, loop, orig)
        truth = ref[s.selection(task)]
        z = s.outcomes(task, loop, truth, 1)
        for key, clean, pulse in (("end", 5, 12), ("arrival", 0, 20), ("residual", 0, 12)):
            np.testing.assert_allclose(z[key][..., 0], clean)
            np.testing.assert_allclose(z[key][..., 1], pulse)
        np.testing.assert_allclose(z["follow"][..., 0], 3)
        np.testing.assert_allclose(z["mean"][..., 1], (5*19+425**.5+12*10)/30)
        loop["pos"][1, 1, 2, 1, 3, 1, 2] += .03
        with self.assertRaisesRegex(ValueError, "before disturbance"):
            s.outcomes(task, loop, truth, 1)
        loop["cmd"][2, 2, 1, 1, 7, 0, 1] += .005
        with self.assertRaisesRegex(ValueError, "before feedback"):
            s.outcomes(task, loop, truth, 2)

    def test_registry_projection_and_tampering(self):
        task, seed = "blocks", s.SEEDS[0]
        with patch.dict(s.REAL, blocks=4), patch.dict(s.SIM, blocks=3), patch.dict(s.LOOP, blocks=2):
            goals = dict(real=np.arange(16).reshape(4, 4), sim=np.arange(16, 28).reshape(3, 4))
            for z in goals.values():
                z[:,3] = 1
            scores = np.arange(28, 64).reshape(2, 3, 3, 2)
            trials = {src: dict(mean=scores[:, j]) for j, src in enumerate(s.SOURCES)}
            rows = [dict(id=key, status="ok", score=i, run_id=s.RUN, input_sha256="synthetic")
                    for i, key in enumerate(s.ids(task, seed))]

            for row in rows:
                if row["id"].endswith("_brier"):
                    row["score"] = 1

            def audit():
                content = "".join(map(s.dump, rows)).encode()
                path = Mock()
                path.read_bytes.return_value = content
                exp = dict(input_sha256="synthetic", min_score=0, max_score=100)
                self.assertEqual(s.audit_rows(path, exp, task, seed, goals, trials), content)

            audit()
            rows[-1]["score"] -= 1
            with self.assertRaisesRegex(ValueError, "independent"):
                audit()
            rows[-1] = rows[-2]
            with self.assertRaisesRegex(ValueError, "membership"):
                audit()
            rows.pop()
            with self.assertRaisesRegex(ValueError, "membership"):
                audit()

    def test_direct_d_linear_reproduction(self):
        from contextlib import nullcontext
        task = "fruit"
        loop, p, c, ref = trial(task)
        old = np.zeros((len(p),18,2,30,2,3))
        old[:,[0,1],0] = p[:,0]
        old[:,[0,1],1] = c[:,0]
        modes = [(case,"linear_goal") for case in s.CASES]
        with patch.object(s.previous,"archive"), patch.object(
                np, "load", side_effect=lambda *a,**k:nullcontext(dict(traces=old))):
            s.archive(task,261270,{},modes,ref,loop)
            loop["cmd"][-1,0,0,1,-1,0,2] += .002
            with self.assertRaisesRegex(ValueError,"D linear replay"):
                s.archive(task,261270,{},modes,ref,loop)

    def test_calibration(self):
        p = np.tile([0,.2,.4,.6,.8,1],(7,1))
        y = np.tile([0,0,0,1,1,1],(7,1))
        cal = s.calibration(p,y,np.full((7,1),.5))
        self.assertEqual([r["n"] for r in cal["bins"]],[7,7,7,7,14])
        self.assertEqual(cal["prior_brier"],.25)
        self.assertAlmostEqual(cal["brier"],.4/6)
        self.assertAlmostEqual(cal["ece"],.2)
        with self.assertRaisesRegex(ValueError,"calibration"):
            s.calibration(p+1,y,np.full((7,1),.5))

    def test_blind_adaptive_paired(self):
        probs = {d: np.full((7, n),.4) for d,n in (("real",5),("sim",4))}
        goals = {d: np.zeros((*p.shape,4)) for d,p in probs.items()}
        for d,x in goals.items():
            x[:,:,1] = 5.
            x[:,:,2] = 2.
            x[:,:,3] = .16
        arrays = {src: {key: np.full((7, 3, 3, 2), 5.) for key in ("mean","residual")}
                  for src in s.SOURCES}
        arrays["fused"]["mean"][:,:,2,0] -= 2
        arrays["fused"]["mean"][:,:,1,0] += 1
        arrays["fused"]["residual"][:,:,2,1] += 3
        out, cal = s.infer(goals,arrays,probs,np.full((7,1),.3))
        self.assertEqual(len(out),32)
        self.assertGreater(out["reliability"]["ci"][0],0)
        self.assertEqual(cal["real"]["bins"][0]["mean_p"], None)
        self.assertEqual(out["fusion"]["diff"],2)
        self.assertEqual(out["visual"]["diff"],-3)
        self.assertEqual(out["adaptation"]["diff"],-3)
        self.assertEqual(out["recovery"]["worse"],3)
        self.assertEqual(out["tracking"]["seed_win"],7)
        np.testing.assert_allclose(json.loads(s.dump(out))["recovery"]["ci"],[3.,3.],
                                   atol=1e-12,rtol=0.)


if __name__ == "__main__":
    unittest.main()
