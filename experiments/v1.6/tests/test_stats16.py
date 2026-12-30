"""Synthetic only: exercise both scoring passes without training or private data."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import stats16 as s


def sample(task, seed=s.SEEDS[0]):
    take = s.selection(task)
    grid = len(take), 3, 6
    p = np.zeros((*grid, 30, 2, 3))
    pulse = np.zeros_like(p)
    signs = s.signs(task)
    for k in range(4,20):
        for j in (0,3):
            pulse[:,:,j+2,k,0,1] = signs[:,None]*.02*np.sin((k-3)*np.pi/8)
            if k < 8:
                pulse[:,:,j+1,k,0,1] = signs[:,None]*.02
    pulse[...,1,1] = -pulse[...,0,1]
    p += pulse
    p[...,0,0] = .003
    p[:, :, 3:, :, 0, 0] += .01
    p[:, :, (1,2,4,5), 20:, 0, 0] += .012
    c = np.zeros_like(p)
    c[...,0,2] = .004
    c[:,:,(1,2,4,5),20:,1,1] = .017
    drive = c.copy()
    prev = np.zeros((len(take),1,1,2,3))
    for k in range(30):
        beta = .65+.3*np.sin((k+1)*2*np.pi/15)
        prev = prev+beta*(c[:,:,3:,k]-prev)
        drive[:,:,3:,k] = prev
    goals = {}
    for dom,n in (("real",s.REAL[task]), ("sim",s.SIM[task])):
        x = np.zeros((n,6))
        x[:,0] = .001*np.arange(n)
        v = x.copy()
        v[:,0] += .012
        p0 = np.resize([.4,.6,.5], n)
        a = np.resize([-.25,.25,0.],n)
        branch = dict(rows=np.arange(n), d=x, visual=v, blank=x, shuffle=x,
                      quarter=x+.25*(v-x), direction=x-.25*(v-x), finite=x+a[:,None]*(v-x),
                      innovation=x+.25*(v-x), alpha=a, prob=p0)
        for k in s.HEADS:
            branch[k] = v.copy()
            branch["zero_"+k] = x.copy()
        goals.update({dom+"_"+k:q for k,q in branch.items()})
    loop = dict(pos=p, cmd=c, drive=drive, injection=pulse, start_xyz=np.zeros((len(take),2,3)),
                d_goal=goals["real_d"][take], sign=signs, real_rows=take,
                qvel=np.zeros((*grid,12)), ik=np.zeros(grid, int), caps=np.zeros(grid, int),
                timer_ms=np.ones((*grid,4)))
    return goals, loop


def reference(task, dom, second, origins=None):
    n = (s.REAL if dom == "real" else s.SIM)[task]
    if origins is not None:
        origins[dom] = np.arange(n)
    return np.zeros((n,30,2,3))


def starts(task, origins):
    return {k:np.zeros((len(v),52)) for k,v in origins.items()}


class TestStats16(unittest.TestCase):
    def test_full_projection_then_recompute(self):
        # The old five-column reshape bug would fail the first pass here.
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            work = Path(temp).resolve()
            ids = s.expected_ids()
            self.assertEqual(len(set(ids)), 79632)
            self.assertEqual(sum("_loop_" in k for k in ids),17010)
            self.assertEqual(sum(k.split("_",3)[2] == "goal" for k in ids),62622)
            src = work/"input.jsonl"
            src.write_bytes(b"synthetic")
            cfg, history = (work/f for f in ("v10.json","summary.json"))
            s.save(cfg,dict(tasks=s.REAL,seeds=s.SEEDS,cases={}))
            s.save(history,dict(tasks={task:{} for task in s.REAL}))
            s.save(work/"cohort.json",dict(experiment=dict(
                run_id=s.RUN, expected_ids=ids, input_sha256=s.sha(src), min_score=0, max_score=10000)))
            with patch.object(s,"reference",reference), patch.object(s,"starts",starts), \
                 patch.object(s,"archive"), patch.object(s,"check_baselines"), \
                 patch.object(s,"pinned",side_effect=lambda p,h:work/p.name), \
                 patch.object(s,"raw",lambda w,t,k:sample(t,k)):
                s.verify(work)
                self.assertEqual(len(s.read(work/"shards.json")["shards"]),21)
                s.science(work)
                result = s.read(work/"science.json")
                self.assertEqual(result["score_sha256"],s.sha(work/"scored.jsonl"))
                self.assertEqual(set(result["statistics"]),set(s.PRIMARY))
                self.assertEqual(len(result["decisions"]),8)
                for task, item in result["tasks"].items():
                    self.assertEqual(len(item["paired"]),42)
                    self.assertAlmostEqual(item["paired"]["visual_blank"]["diff"],12)
                    self.assertAlmostEqual(item["paired"]["sim_innovation_d"]["diff"],3)
                    self.assertAlmostEqual(item["image_domain"]["diff"],0)
                    self.assertAlmostEqual(item["sets"]["kine"]["slew_wave"]["drift"],17)
                    self.assertAlmostEqual(item["sets"]["pair"]["wave"]["residual"],12)
                bad = work/"rows_blocks_261270.jsonl"
                bad.rename(work/"quarantined.jsonl")
                with self.assertRaises(FileNotFoundError):
                    s.science(work)

    def test_independent_shard_rejects_duplicates_and_missing_rows(self):
        task,seed = "blocks",s.SEEDS[0]
        n,m,k = s.REAL[task],s.SIM[task],s.LOOP[task]
        exp = dict(input_sha256="synthetic", min_score=0, max_score=10000)
        rows = [dict(id=key, status="ok", score=i, run_id=s.RUN, input_sha256="synthetic")
                for i,key in enumerate(s.ids(task,seed))]
        z = np.arange(len(rows))
        goals = dict(real=z[:14*n].reshape(n,14),sim=z[14*n:14*(n+m)].reshape(m,14))
        trials = dict(mean=z[14*(n+m):].reshape(k,3,6))
        def audit():
            path = Mock()
            path.read_bytes.return_value = "".join(map(s.dump,rows)).encode()
            s.audit_rows(path,exp,task,seed,goals,trials)
        audit()
        rows[-1]["score"] -= 1
        with self.assertRaisesRegex(ValueError,"independent"):
            audit()
        rows[-1] = rows[-2]
        with self.assertRaisesRegex(ValueError,"membership"):
            audit()
        rows.pop()
        with self.assertRaisesRegex(ValueError,"membership"):
            audit()

    def test_drive_clock_and_command_distance(self):
        task = "buttons"
        _, loop = sample(task)
        ref = reference(task,"real",True)[s.selection(task)]
        v = s.outcomes(task,loop,ref)
        np.testing.assert_allclose(v["drift"][0,0], [0,17,17,0,17,17])
        np.testing.assert_allclose(v["residual"][0,0], [0,12,12,0,12,12])
        np.testing.assert_allclose(v["follow"][0,0,0], 5)
        np.testing.assert_allclose(v["arrival"][0,0], [0,20,20,0,20,20])
        for key, msg in (("drive","filter"), ("injection","perturbation")):
            loop[key][0,1,4,12,0,0] += .001
            with self.assertRaisesRegex(ValueError,msg):
                s.outcomes(task,loop,ref)
            loop[key][0,1,4,12,0,0] -= .001

    def test_features_and_decisions(self):
        task = "fruit"
        g,l = sample(task)
        ix = dict(real=g["real_rows"],sim=g["sim_rows"])
        def audit():
            s.check_origins(task,g,l,ix,starts(task,ix))
        audit()
        for key,msg in (("real_alpha","decision"),("sim_finite","finite choice"),
                        ("sim_zero_multi","head average"),("real_innovation","image contribution")):
            g[key][2] += .001
            with self.assertRaisesRegex(ValueError,msg):
                audit()
            g[key][2] -= .001
        l["start_xyz"][1] = .01
        with self.assertRaisesRegex(ValueError,"filter origin"):
            audit()

    def test_finite_hold_negative_and_ties(self):
        d = np.zeros((5,6))
        v = d.copy()
        v[:,0] = .03125
        ref = np.zeros((5,2,3))
        ref[:,0,0] = [.015625,-.015625,.00390625,0,.015625]
        ref[-1,1,0] = .1
        y = s.direction_label(dict(real_d=d,real_visual=v),"real",ref)
        np.testing.assert_array_equal(y,[1,0,.5,.5,.5])
        z = s.direction_stats(np.ones((1,5,14)),((y-.5)/2)[None],y[None],y[None])
        self.assertEqual(z["hist"],[1,3,1])
        self.assertEqual(z["neutral"],.6)
        self.assertEqual(z["accuracy"],1.)
        self.assertEqual(z["brier"],0.)

    def test_case_weights(self):
        goals = {d:np.zeros((7,n,14)) for d,n in (("real",6),("sim",5))}
        values = {k:np.zeros((7,4,3,6)) for k in ("mean","drift","residual")}
        values["mean"][:,:,1,3] = 2
        values["residual"][:,:,2] = np.arange(6)
        values["drift"][:,:,1,5] = 8
        h = s.infer(goals,values)
        self.assertEqual(h["tracking_pair"]["diff"],-1)
        self.assertEqual(h["recovery"]["diff"],3)
        self.assertEqual(h["drift_pair"]["diff"],-2)
        self.assertEqual(h["drift_pair_slew_wave"]["diff"],-8)
        self.assertEqual(h["recovery_pair_y20"]["diff"],1)


if __name__ == "__main__":
    unittest.main()
