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
import stats18 as s


def sample(task, seed=s.SEEDS[0]):
    take = s.selection(task)
    grid = len(take), 6, 6
    p = np.zeros((*grid, 30, 2, 3))
    pulse = np.zeros_like(p)
    signs = s.signs(task)
    for k in range(4,20):
        pulse[:,:,1::2,k,0,1] = signs[:,None,None]*.02*np.sin((k-3)*np.pi/8)
    pulse[...,1,1] = -pulse[...,0,1]
    p += pulse
    p[...,0,0] = .003
    p[:, :, 2:4, :, 0, 0] += .01
    p[:, :, 4:, :, 0, 0] += .03
    p[:, :, 1::2, 20:, 0, 0] += .012
    c = np.zeros_like(p)
    c[...,0,2] = .004
    c[:,:,1::2,20:,1,1] = .017
    drive = c.copy()
    for j in range(3):
        prev = np.zeros((len(take),1,1,2,3))
        for k in range(30):
            beta = .65+.30*np.sin((k+1)*2*np.pi/15+np.deg2rad(120*j))
            prev = prev+beta*(c[:,:,2*j:2*j+2,k]-prev)
            drive[:,:,2*j:2*j+2,k] = prev
    reused = np.zeros(grid,bool)
    reused[:,:2,:2] = True
    gain = np.full((*grid,3),.35)
    gain[:,0],gain[:,1] = 0.,1.
    goals = {}
    for dom,n in (("real",s.REAL[task]), ("sim",s.SIM[task])):
        x = np.zeros((n,6))
        x[:,0] = .001*np.arange(n)
        v = x.copy()
        v[:,0] += np.resize([-.012,.012],n)
        q = x+.25*(v-x)
        branch = dict(rows=np.arange(n), d=x, visual=v, blank=x, quarter=q)
        for name, suffix in s.FORECAST.items():
            p0 = np.resize([.4,.6,.5],n)
            if name == "calibrated":
                p0 += .1
            branch[name] = np.where(p0[:,None] >= .6,q,x)
            branch[suffix[1:]] = p0
        goals.update({dom+"_"+k:q for k,q in branch.items()})
    loop = dict(pos=p, cmd=c, drive=drive, injection=pulse, start_xyz=np.zeros((len(take),2,3)),
                d_goal=goals["real_d"][take], sign=signs, real_rows=take,
                qvel=np.zeros((*grid,12)), ik=np.zeros(grid, int), caps=np.zeros(grid, int),
                timer_ms=np.ones((*grid,4)), reused=reused, gain=gain,
                baseline_cmd=c[0,:2,:2], baseline_pos=p[0,:2,:2])
    return goals, loop


def reference(task, dom, second, origins=None):
    n = (s.REAL if dom == "real" else s.SIM)[task]
    if origins is not None:
        origins[dom] = np.arange(n)
    return np.zeros((n,30,2,3))


def starts(task, origins):
    return {k:np.zeros((len(v),52)) for k,v in origins.items()}


def fixture():
    """A complete synthetic result with the production method and case roster."""
    tasks = {}
    for task in s.REAL:
        goals,loop = sample(task)
        refs = {d:reference(task,d,True) for d in ("real","sim")}
        scores = s.outcomes(task,loop,refs["real"][s.selection(task)])
        arrays = {k:np.stack([x]*7) for k,x in scores.items()}
        choices = {d+k:np.stack([goals[d+k]]*7) for d in refs for k in s.FORECAST.values()}
        tables = {}
        for d,truth in refs.items():
            g = np.column_stack([s.independent(goals[d+"_"+k].reshape(-1,2,3)-truth[:,-1])
                                 for k in s.SOURCES])
            tables[d] = np.stack([g]*7)
        tasks[task] = s.summarize(task,tables,arrays,choices)
    statistics = {k:{t:r["paired"][k]["ci"][1] for t,r in tasks.items()} for k in s.PRIMARY}
    decisions = {k:all(x<0 for x in v.values()) for k,v in statistics.items()}
    doc = dict(level="independent_mujoco", metrics=["demonstration_mm","command_mm","recovery_mm"],
               bootstrap=s.REPEATS, bootstrap_seed=s.BS_SEED, seeds=s.SEEDS,
               tasks=tasks, statistics=statistics, decisions=decisions)
    import json
    return json.loads(s.dump(doc))


class TestStats18(unittest.TestCase):
    def test_full_projection_then_recompute(self):
        # The old five-column reshape bug would fail the first pass here.
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            work = Path(temp).resolve()
            ids = s.expected_ids()
            self.assertEqual(len(set(ids)), 50211)
            self.assertEqual(sum("_loop_" in k for k in ids),18900)
            self.assertEqual(sum(k.split("_",3)[2] == "goal" for k in ids),31311)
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
                    self.assertAlmostEqual(item["paired"]["calibrated_rank"]["diff"],
                                           item["goals"]["real"]["calibrated"]-item["goals"]["real"]["rank"])
                    self.assertAlmostEqual(item["sets"]["kine"]["slew_wave"]["drift"],17)
                    self.assertAlmostEqual(item["sets"]["adaptive"]["p240_wave"]["residual"],12)
                    self.assertAlmostEqual(item["sets"]["no_pose"]["p120"]["gain"],.35)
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
        goals = dict(real=z[:7*n].reshape(n,7),sim=z[7*n:7*(n+m)].reshape(m,7))
        trials = dict(mean=z[7*(n+m):].reshape(k,6,6))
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
        np.testing.assert_allclose(v["drift"][0,0], [0,17,0,17,0,17])
        np.testing.assert_allclose(v["residual"][0,0], [0,12,0,12,0,12])
        np.testing.assert_allclose(v["follow"][0,0,0], 5)
        np.testing.assert_allclose(v["arrival"][0,0], [0,20,0,20,0,20])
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
        for key,msg in (("real_calibrated","calibrated choice"),("sim_reject","reject choice"),
                        ("sim_rank","rank choice"),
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
        e = np.ones((1,5,7))
        e[...,s.SOURCES.index("quarter")] = [0,2,0,2,1]
        e[...,s.SOURCES.index("reject")] = [0,2,1,1,1]
        z = s.gate_stats(e,"reject",p)
        self.assertEqual([z[k] for k in ("n","accepted","good","bad","good_accepted","bad_accepted")],
                         [5,3,2,2,1,1])
        self.assertAlmostEqual(z["brier"],np.mean((p-[1,0,1,0,0])**2))

        # Positive scores .60 and .59 beat only .10 of .90, .10 and .80.
        self.assertAlmostEqual(z["auc"],1/3)
        e[...,s.SOURCES.index("reject")] = 1.
        z = s.gate_stats(e,"reject",np.full_like(p,.5))
        self.assertAlmostEqual(z["auc"],.5)
        self.assertAlmostEqual(z["forecast"],.5)

    def test_historical_reuse(self):
        task, seed = "blocks", s.SEEDS[0]
        goals, loop = sample(task)
        prior = {}
        subset = s.subset(task)
        n = s.PREVIOUS_COUNT[task]
        for k,x in loop.items():
            if k == "gain":
                continue
            if k.startswith("baseline_"):
                prior[k] = x
            elif k in ("sign","real_rows","start_xyz","d_goal"):
                prior[k] = np.zeros((n,*x.shape[1:]),x.dtype)
                prior[k][subset] = x
            else:
                prior[k] = np.zeros((n,4,9,*x.shape[3:]),x.dtype)
                for i in range(2):
                    for j in range(2):
                        prior[k][subset,2*i,6+2*j] = x[:,i,j]
        with TemporaryDirectory() as temp, patch.object(s,"PREV",Path(temp).resolve()):
            np.savez(s.PREV/f"loop_{task}_{seed}.npz",**prior)
            np.savez(s.PREV/f"goals_{task}_{seed}.npz",**goals)
            s.check_baselines(task,seed,goals,loop)
            loop["reused"][0,3,5] = True
            with self.assertRaisesRegex(ValueError,"reuse mask"):
                s.check_baselines(task,seed,goals,loop)
            loop["reused"][0,3,5] = False
            loop["timer_ms"][0,1,1,0] += .1
            with self.assertRaisesRegex(ValueError,"timer_ms"):
                s.check_baselines(task,seed,goals,loop)

    def test_filtered_rollouts_still_require_v10_prefix(self):
        task,seed = "blocks",s.SEEDS[0]
        n = s.REAL[task]
        stem = f"{task}_{seed}"
        _,loop = sample(task)
        truth = reference(task,"real",True)
        modes = [(k,m) for m in s.old.CONTROLS for k in s.old.CASES]
        modes += [("unused",str(i)) for i in range(14)]
        with TemporaryDirectory() as temp, patch.object(s,"OLD",Path(temp).resolve()):
            traces = np.zeros((n,18,2,30,2,3))
            traces[:,:,1,:,0,2] = .004
            signs = np.random.default_rng([261280,n]).choice([-1,1],n)
            traces[:,1:4:2,0,7,:,1] = signs[:,None,None]*np.array([.02,-.02])
            loop["baseline_pos"],loop["baseline_cmd"] = (
                traces[0,:4,i].reshape(2,2,30,2,3) for i in range(2))
            loop["d_goal"].fill(0.)
            rows = []
            for i in range(n):
                for k,m in modes:
                    pulse = k=="pulse"
                    rows.append(s.dump(dict(id=f"{stem}_{i:03d}_{k}_{m}",goal=0,ik=0,caps=0,
                        timer=[0]*4,mean=20*pulse/30,end=0,arrival=20*pulse,residual=0,
                        follow=4+(np.hypot(20,4)-4)*pulse/30)))
            data,raw,receipt = [s.OLD/(stem+ext) for ext in (".jsonl",".npz",".done.json")]
            data.write_bytes("".join(rows).encode())
            np.savez(raw,traces=traces)
            s.save(receipt,dict(n=18*n,mujoco="3.2.7",file=s.sha(data),trace=s.sha(raw)))
            summary = dict(shards={receipt.name:s.sha(receipt)})
            s.archive(task,seed,summary,modes,truth,loop)
            loop["cmd"][0,5,4,7,1,2] += .001
            with self.assertRaisesRegex(ValueError,"nominal command"):
                s.archive(task,seed,summary,modes,truth,loop)

    def test_case_weights(self):
        goals = {d:np.zeros((7,n,7)) for d,n in (("real",6),("sim",5))}
        choices = {d+k:np.ones(g.shape[:2])*(k=="_raw")
                   for d,g in goals.items() for k in s.FORECAST.values()}
        values = {k:np.zeros((7,4,6,6)) for k in ("mean","drift","residual")}
        values["mean"][:,:,1,2] = 3
        values["residual"][:,:,2] = np.arange(6)
        values["residual"][:,:,3,1] = 9
        values["drift"][:,:,4,5] = 12
        values["drift"][:,:,5,3] = 6
        h = s.infer(goals,values,choices)
        self.assertEqual(h["tracking_kine"]["diff"],-1)
        self.assertEqual(h["recovery"]["diff"],3)
        self.assertEqual(h["drift_joint"]["diff"],-4)
        self.assertEqual(h["drift_history"]["diff"],-2)
        self.assertEqual(h["recovery0_pose"]["diff"],-8)
        self.assertEqual(h["recovery120_joint"]["diff"],3)
        self.assertEqual(h["recovery240_history"]["diff"],5)
        self.assertEqual(h["sim_brier"]["diff"],-1)

    def test_nested_selection_and_gains(self):
        for task,n in (("blocks",18),("fruit",31),("buttons",26)):
            selected = s.selection(task)
            self.assertEqual(len(set(selected)),n)
            self.assertTrue(set(selected) <= set(s.past(task)))
            _,loop = sample(task)
            loop["gain"][0,1,0,2] = .5
            with self.assertRaisesRegex(ValueError,"gain"):
                s.outcomes(task,loop,reference(task,"real",True)[selected])


if __name__ == "__main__":
    unittest.main()
