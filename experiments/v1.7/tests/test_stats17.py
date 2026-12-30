"""Synthetic only: exercise both scoring passes without training or private data."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import stats17 as s


def sample(task, seed=s.SEEDS[0]):
    take = s.selection(task)
    grid = len(take), 4, 9
    p = np.zeros((*grid, 30, 2, 3))
    pulse = np.zeros_like(p)
    signs = s.signs(task)
    for k in range(4,20):
        for j in (0,3,6):
            pulse[:,:,j+2,k,0,1] = signs[:,None]*.02*np.sin((k-3)*np.pi/8)
            if k < 8:
                pulse[:,:,j+1,k,0,1] = signs[:,None]*.02
    pulse[...,1,1] = -pulse[...,0,1]
    p += pulse
    p[...,0,0] = .003
    p[:, :, 3:6, :, 0, 0] += .01
    p[:, :, 6:, :, 0, 0] += .03
    p[:, :, (1,2,4,5,7,8), 20:, 0, 0] += .012
    c = np.zeros_like(p)
    c[...,0,2] = .004
    c[:,:,(1,2,4,5,7,8),20:,1,1] = .017
    drive = c.copy()
    for j,amp in ((3,0.),(6,.3)):
        prev = np.zeros((len(take),1,1,2,3))
        for k in range(30):
            beta = .65+amp*np.sin((k+1)*2*np.pi/15)
            prev = prev+beta*(c[:,:,j:j+3,k]-prev)
            drive[:,:,j:j+3,k] = prev
    reused = np.zeros(grid,bool)
    reused[:,:3,:3] = reused[:,:3,6:] = True
    goals = {}
    for dom,n in (("real",s.REAL[task]), ("sim",s.SIM[task])):
        x = np.zeros((n,6))
        x[:,0] = .001*np.arange(n)
        v = x.copy()
        v[:,0] += .012
        p0 = np.resize([.4,.6,.5], n)
        a = np.resize([0.,.25,0.],n)
        branch = dict(rows=np.arange(n), d=x, visual=v, blank=x, quarter=x+.25*(v-x),
                      finite=x-.25*(v-x), reject=x+a[:,None]*(v-x), alpha=a, prob=p0,
                      region=v.copy(), background=x.copy(), gray=x.copy(), light=x.copy())
        goals.update({dom+"_"+k:q for k,q in branch.items()})
    loop = dict(pos=p, cmd=c, drive=drive, injection=pulse, start_xyz=np.zeros((len(take),2,3)),
                d_goal=goals["real_d"][take], sign=signs, real_rows=take,
                qvel=np.zeros((*grid,12)), ik=np.zeros(grid, int), caps=np.zeros(grid, int),
                timer_ms=np.ones((*grid,4)), reused=reused,
                baseline_cmd=c[0,:2,:2], baseline_pos=p[0,:2,:2])
    return goals, loop


def reference(task, dom, second, origins=None):
    n = (s.REAL if dom == "real" else s.SIM)[task]
    if origins is not None:
        origins[dom] = np.arange(n)
    return np.zeros((n,30,2,3))


def starts(task, origins):
    return {k:np.zeros((len(v),52)) for k,v in origins.items()}


class TestStats17(unittest.TestCase):
    def test_full_projection_then_recompute(self):
        # The old five-column reshape bug would fail the first pass here.
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            work = Path(temp).resolve()
            ids = s.expected_ids()
            self.assertEqual(len(set(ids)), 78750)
            self.assertEqual(sum("_loop_" in k for k in ids),34020)
            self.assertEqual(sum(k.split("_",3)[2] == "goal" for k in ids),44730)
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
                import report17 as report
                tasks = result["tasks"]
                training = dict(heads=63,steps=100800,mask={
                    t:{d:dict(n=3*v[d+"_n"],empty=0,mean=.2) for d in ("real","sim")}
                    for t,v in tasks.items()})
                records = {k:dict(parameters=size, steps=steps, loss=[.1]*(steps//400))
                           for k,steps,size in (("accept",800,13),("kine",2000,8966),
                                                ("matched",2000,8966))}
                models = {(t,i):dict(models=records) for t in tasks for i in result["seeds"]}
                body = report.study(result,training)
                extra = report.appendix(result,training,models)
                report.audit_figures("".join(report.figure(tasks,k) for k in report.PRIMARY),tasks)
                if find_spec("markdown_it") is not None:
                    page = report.render(body,extra,tasks)
                    report.audit_figures(page,tasks)
                    report.audit_tables(page,[body,extra])
                for task, item in result["tasks"].items():
                    self.assertEqual(len(item["paired"]),31)
                    self.assertAlmostEqual(item["paired"]["visual_blank"]["diff"],12)
                    self.assertLess(item["paired"]["sim_reject_quarter"]["diff"],0)
                    self.assertAlmostEqual(item["domain"]["diff"],0)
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
        goals = dict(real=z[:10*n].reshape(n,10),sim=z[10*n:10*(n+m)].reshape(m,10))
        trials = dict(mean=z[10*(n+m):].reshape(k,4,9))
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
        np.testing.assert_allclose(v["drift"][0,0], [0,17,17,0,17,17,0,17,17])
        np.testing.assert_allclose(v["residual"][0,0], [0,12,12,0,12,12,0,12,12])
        np.testing.assert_allclose(v["follow"][0,0,0], 5)
        np.testing.assert_allclose(v["arrival"][0,0], [0,20,20,0,20,20,0,20,20])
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
        for key,msg in (("real_alpha","decision"),("sim_reject","reject choice"),
                        ("real_quarter","fixed weight")):
            g[key][2] += .001
            with self.assertRaisesRegex(ValueError,msg):
                audit()
            g[key][2] -= .001
        l["start_xyz"][1] = .01
        with self.assertRaisesRegex(ValueError,"filter origin"):
            audit()

    def test_reject_harm_not_tie(self):
        p = np.array([[.6,.9,.59,.1,.8]])
        e = np.ones((1,5,10))
        e[...,s.SOURCES.index("quarter")] = [0,2,0,2,1]
        e[...,s.SOURCES.index("reject")] = [0,2,1,1,1]
        z = s.gate_stats(e,.25*(p>=.6),p)
        self.assertEqual([z[k] for k in ("n","accepted","good","bad","good_accepted","bad_accepted")],
                         [5,3,2,2,1,1])
        self.assertAlmostEqual(z["brier"],np.mean((p-[1,0,1,0,0])**2))

    def test_historical_reuse(self):
        task, seed = "blocks", s.SEEDS[0]
        goals, loop = sample(task)
        prior = {key: x[:,:3,[0,1,2,6,7,8]] if key in (
            "cmd","drive","pos","injection","ik","qvel","caps","timer_ms") else x
                 for key,x in loop.items() if key != "reused"}
        with TemporaryDirectory() as temp, patch.object(s,"PREV",Path(temp).resolve()):
            np.savez(s.PREV/f"loop_{task}_{seed}.npz",**prior)
            np.savez(s.PREV/f"goals_{task}_{seed}.npz",**goals)
            s.check_baselines(task,seed,goals,loop)
            loop["reused"][0,3,7] = True
            with self.assertRaisesRegex(ValueError,"reuse mask"):
                s.check_baselines(task,seed,goals,loop)
            loop["reused"][0,3,7] = False
            loop["timer_ms"][0,2,6,0] += .1
            with self.assertRaisesRegex(ValueError,"timer_ms"):
                s.check_baselines(task,seed,goals,loop)

    def test_case_weights(self):
        goals = {d:np.zeros((7,n,10)) for d,n in (("real",6),("sim",5))}
        values = {k:np.zeros((7,4,4,9)) for k in ("mean","drift","residual")}
        values["mean"][:,:,1,3] = 3
        values["residual"][:,:,2] = np.arange(9)
        values["residual"][:,:,3,7] = 8
        values["drift"][:,:,1,5] = 12
        values["drift"][:,:,3,8] = 6
        h = s.infer(goals,values)
        self.assertEqual(h["tracking_pair"]["diff"],-1)
        self.assertEqual(h["recovery"]["diff"],4.5)
        self.assertEqual(h["drift_pair"]["diff"],-2)
        self.assertEqual(h["drift_matched"]["diff"],-1)
        self.assertEqual(h["lag"]["diff"],3)
        self.assertEqual(h["variable"]["diff"],-1)
        self.assertEqual(h["variable_cmd"]["diff"],-3)

    def test_independent_domain_sign(self):
        x = {d:np.zeros((7,n,10)) for d,n in (("real",6),("sim",5))}
        x["sim"][...,s.SOURCES.index("region")] = 2
        x["real"][...,s.SOURCES.index("region")] = 4
        result = s.domain(x,"region","visual")
        np.testing.assert_allclose(result["ci"],[-2,-2])
        np.testing.assert_allclose(result["seeds"],np.full(7,-2))


if __name__ == "__main__":
    unittest.main()
