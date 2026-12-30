"""Only synthetic traces. Tests never inspect experiments or train models."""
from contextlib import nullcontext
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import stats15 as s


def trial(task):
    take = s.selection(task)
    grid = (len(take), 3, 6)
    p = np.zeros((*grid, 30, 2, 3))
    c = np.zeros_like(p)
    injection = np.zeros_like(p)
    signs = s.signs(task)
    for index in range(4,20):
        a = signs[:,None]*.020*np.sin(2*np.pi*(index-3)/16)
        for group in (0,3):
            injection[:,:,group+2,index,0,1] = a
            if index < 8:
                injection[:,:,group+1,index,0,1] = signs[:,None]*.020
    injection[...,1,1] = -injection[...,0,1]
    p += injection
    p[..., 0, 0] += .003
    p[..., 0, 2] += .004
    p[:, :, (1,2,4,5), 20:, 1, 1] = .012
    p[:, :, 3:, :, 1, 1] += .007
    c[..., 0, 2] = .004
    loop = dict(pos=p, cmd=c, injection=injection, d_goal=np.zeros((len(take), 6)),
                sign=signs, real_rows=take, ik=np.zeros(grid, int),
                caps=np.zeros(grid, int), timer_ms=np.ones((*grid, 4)))
    loop["qvel"] = np.zeros((*grid,12))
    loop["qvel"][:,:,3:] = 2.
    return loop, np.zeros((len(take), 30, 2, 3))


class TestStats15(unittest.TestCase):
    def test_verify_all_eleven_sources(self):
        # Exercise the first projection itself, not only the independent audit.
        outputs = {}
        def writer(path, *args, **kwargs):
            outputs[path.name] = StringIO()
            return nullcontext(outputs[path.name])

        def reference(task, dom, second):
            n = (s.REAL if dom == "real" else s.SIM)[task]
            return np.zeros((n,30,2,3))

        def raw(work,task,seed):
            goals = {}
            for dom,n in (("real",s.REAL[task]),("sim",s.SIM[task])):
                for j,key in enumerate(s.SOURCES):
                    goal = np.zeros((n,6))
                    goal[:,5] = (np.arange(n)*11+j)*.001
                    goals[dom+"_"+key] = goal
            return goals,dict(pos=np.zeros((s.LOOP[task],3,6,30,2,3)))

        exp = dict(input_sha256="synthetic", min_score=0, max_score=10000)
        with patch.object(s,"contract",return_value=exp), patch.object(s,"reference",reference), \
                patch.object(s,"raw",raw), patch.object(Path,"open",writer), \
                patch.object(s,"sha",return_value="synthetic"), patch.object(s,"save"):
            s.verify(Path.cwd())
        rows = [json.loads(line) for line in outputs["scored.jsonl"].getvalue().splitlines()]
        self.assertEqual([r["id"] for r in rows],s.expected_ids())
        self.assertEqual(len(rows),66213)
        self.assertEqual(len(outputs),22)
        wanted = []
        for task in s.REAL:
            unit = [*range(s.REAL[task]*11),*range(s.SIM[task]*11)]+[0]*int(s.LOOP[task]*18)
            wanted.extend(unit*7)
        np.testing.assert_allclose([r["score"] for r in rows],wanted,rtol=0,atol=1e-10)

    def test_registry_and_signs(self):
        keys = s.expected_ids()
        self.assertEqual(len(set(keys)), 66213)
        self.assertEqual(len(keys), 66213)
        self.assertEqual(sum("_loop_" in k for k in keys), 17010)
        for task, n in s.REAL.items():
            k = s.LOOP[task]
            take = (2*np.arange(k)+1)*n//(2*k)
            np.testing.assert_array_equal(s.selection(task), take)
            frozen = np.random.default_rng([261280, n]).choice([-1, 1], n)
            np.testing.assert_array_equal(s.signs(task), frozen[take])
            self.assertNotIn(f"{task}_261270_loop_000_linear_goal_clean", keys)
            self.assertIn(f"{task}_261276_loop_{take[-1]:03d}_project_warm_wave", keys)

    def test_origins_ties_and_fallback(self):
        task = "blocks"
        loop, _ = trial(task)
        orig = dict(real=np.arange(s.REAL[task]), sim=np.arange(s.SIM[task]))
        goals, states = {}, {}
        for dom, ix in orig.items():
            goals[dom+"_rows"] = ix
            d = np.zeros((len(ix), 6))
            for name in s.SOURCES:
                goals[dom+"_"+name] = d.copy()
            states[dom] = np.zeros((len(ix),52))
            states[dom][:,40:] = .1
            states[dom][:,26] = .002
            goals[dom+"_velocity"][:,0] = .04
            goals[dom+"_prob"] = np.resize([.4,.6,.5],len(ix))
            alpha = np.resize([-.25,.25,0.],len(ix))
            goals[dom+"_alpha"] = alpha
            goals[dom+"_visual"] = d+.01
            goals[dom+"_quarter"] = d+.0025
            goals[dom+"_direction"] = d+alpha[:,None]*.01
        s.check_origins(task,goals,loop,orig,states)
        for key, phrase in (("real_alpha", "decision"), ("sim_hold", "current"),
                            ("sim_velocity", "velocity"), ("real_quarter", "quarter"),
                            ("real_direction", "signed"), ("real_visual", "cap")):
            before = goals[key].copy()
            goals[key][1] += .25
            with self.assertRaisesRegex(ValueError, phrase):
                s.check_origins(task,goals,loop,orig,states)
            goals[key] = before
        with self.assertRaisesRegex(ValueError, "velocity"):
            loop["qvel"][0,1,4,0] = 0
            s.check_origins(task,goals,loop,orig,states)
        with self.assertRaisesRegex(ValueError, "sign"):
            loop["sign"][0] *= -1
            s.check_origins(task,goals,loop,orig,states)

    def test_clock_units_and_interventions(self):
        loop, truth = trial("buttons")
        z = s.outcomes("buttons", loop, truth)
        for key, clean, pulse in (("end", 5, 12), ("arrival", 0, 20), ("residual", 0, 12)):
            np.testing.assert_allclose(z[key][..., 0], clean)
            np.testing.assert_allclose(z[key][..., 1], pulse)
        np.testing.assert_allclose(z["arrival"][..., 3], 0)
        np.testing.assert_allclose(z["arrival"][..., 5], 20)
        np.testing.assert_allclose(z["residual"][..., 3], 0)
        np.testing.assert_allclose(z["residual"][..., 5], 12)
        np.testing.assert_allclose(z["end"][..., 5], 19)
        np.testing.assert_allclose(z["follow"][..., 0], 3)
        np.testing.assert_allclose(z["mean"][..., 1], (5*16+4*425**.5+12*10)/30)
        for key, t, msg in (("pos", 3, "before disturbance"), ("cmd", 7, "before feedback"),
                            ("injection", 8, "perturbation"), ("injection", 5, "perturbation")):
            before = loop[key].copy()
            # A shared pre-pulse deviation cannot be attributed to the controller.
            loop[key][2, :, 2, t, 1, 1] -= .01
            with self.assertRaisesRegex(ValueError, msg):
                s.outcomes("buttons", loop, truth)
            loop[key] = before

    def test_shard_projection_and_corruption(self):
        task, seed = "blocks", s.SEEDS[0]
        with patch.dict(s.REAL, blocks=4), patch.dict(s.SIM, blocks=3), patch.dict(s.LOOP, blocks=2):
            goals = dict(real=np.arange(44).reshape(4, 11), sim=np.arange(44, 77).reshape(3, 11))
            trials = dict(mean=np.arange(77,113).reshape(2, 3, 6))
            rows = [dict(id=key, status="ok", score=i, run_id=s.RUN, input_sha256="synthetic")
                    for i, key in enumerate(s.ids(task, seed))]

            def audit():
                content = "".join(map(s.dump, rows)).encode()
                path = Mock()
                path.read_bytes.return_value = content
                exp = dict(input_sha256="synthetic", min_score=0, max_score=150)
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

    def test_direction_label_worse_arm_and_tie(self):
        obs = np.zeros((4,6))
        v = obs.copy()
        v[:,0] = 1.
        v[:,3] = -1.
        ref = np.zeros((4,2,3))
        ref[:,0,0] = [1,1,0,-1]
        ref[:,1,0] = [1,2,-2,-1]
        label = s.direction_label(dict(real_d=obs,real_visual=v),"real",ref)
        np.testing.assert_array_equal(label,[True,False,True,False])
        z = np.zeros((1,4,11))
        z[...,0] = 1
        z[...,-1] = [1,1,0,2]
        g = s.direction_stats(z,np.array([[0,-.25,.25,0]]),
                              np.array([[.5,.75,1.,0.]]),label[None])
        self.assertEqual(g["hist"], [1,2,1])
        self.assertEqual(g["accuracy"], .75)
        self.assertEqual(g["positive"], .5)
        self.assertEqual(g["brier"], (.25+.75**2)/4)
        self.assertEqual(g["wins"], 1)

    def test_paired_means_within_trajectory(self):
        goals = {d: np.zeros((7, n, 11)) for d, n in (("real", 5), ("sim", 4))}
        for values in goals.values():
            values[..., 1] = 5.
            values[..., 8] = 1.
            values[..., 6] = 3.
            values[..., 10] = 2.
        arrays = {key: np.full((7, 3, 3, 6), 5.) for key in ("mean", "residual")}
        arrays["mean"][:, :, 2, 0] -= 2
        arrays["mean"][:, :, 1, 3] += 1
        arrays["residual"][:, :, 2] += np.arange(6)
        arrays["residual"][:, :, 1, 0] += 5
        pairs = json.loads(s.dump(s.infer(goals, arrays)))
        self.assertEqual(len(pairs), 28)
        self.assertEqual(pairs["direction_d"]["diff"], 2)
        self.assertEqual(pairs["sim_d_velocity"]["diff"], -3)
        self.assertEqual(pairs["b_shuffle"]["diff"], 4)
        self.assertEqual(pairs["tracking_pair"]["diff"], -1.5)
        self.assertEqual(pairs["tracking"]["seed_win"], 7)
        self.assertEqual(pairs["projection_warm_wave"]["diff"], 5)
        self.assertEqual(pairs["recovery"]["worse"], 3)
        np.testing.assert_allclose(pairs["projection"]["ci"], [3., 3.], atol=1e-12, rtol=0.)


if __name__ == "__main__":
    unittest.main()
