"""Synthetic scoring tests. No trajectory, video, model or training dependency."""
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

EX = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(EX/v/"src") for v in ("v2.1", "v2.0", "v1.9", "v1.8")]
import independent21 as audit
import stats21 as s


def target_offsets(n):
    return np.random.default_rng(135).uniform(-6.,8.,size=(n,20))


def sample(task):
    n = s.LOOP[task]
    shape = (n,20,2)
    sign = s.signs(task)
    pulse = np.zeros((*shape,30,2,3))
    wave = .02*np.sin(np.arange(1,17)*np.pi/8)
    pulse[:,:,1,4:20,0,1] = sign[:,None,None]*wave
    pulse[...,1,1] = -pulse[...,0,1]
    pos = pulse.copy()
    pos[:,:,:,8:,1,2] = .0005*np.arange(1,21)[None,:,None,None]
    pos[:,:,1,20:,0,0] = .001*np.arange(1,21)[None,:,None]
    cmd = np.zeros_like(pos)
    cmd[:,:,1,20:,1,0] = .007
    cmd[:,:,:,14,0,0] = target_offsets(s.REAL[task])[s.selection(task),:,None]/6000
    # A synthetic stationary half-step avoids changing the measured velocity.
    first_xyz = pos[:,0,:,5]
    cmd[:,:,:,14] += (5/6)*first_xyz[:,None]
    drive = np.zeros_like(pos)
    for k in range(30):
        ratio = .65+.30*np.sin(2*np.pi*(k+1)/15)
        prev = drive[:,:,:,k-1]
        drive[:,:,:,k] = prev+ratio*(cmd[:,:,:,k]-prev)
    return dict(pos=pos,injection=pulse,gain=np.zeros((*shape,3)),cmd=cmd,drive=drive,
                ik=np.zeros(shape,int),caps=np.zeros(shape,int),start_xyz=np.zeros((n,2,3)),
                first_xyz=first_xyz.copy(),timer_ms=np.ones((*shape,4)))


def synthetic(task):
    trace = sample(task)
    scores = s.outcomes(task, trace, np.zeros((s.LOOP[task],30,2,3)))
    arrays = {k: np.stack([v]*7) for k,v in scores.items()}
    rng = np.random.default_rng(135)
    tables = {dom: rng.uniform(10.,30.,size=(7,size,20))
              for dom,size in (("sim",s.SIM[task]),("real",s.REAL[task]))}
    return tables,arrays


def fixture():
    tasks = {t: s.summarize(t, *synthetic(t)) for t in s.REAL}
    stats = {k: {t: r["paired"][k]["ci"][1] for t, r in tasks.items()} for k in s.PRIMARY}
    decisions = {k: all(x < 0 for x in v.values()) for k, v in stats.items()}
    return json.loads(s.dump(dict(level="independent_mujoco", score_sha256="0"*64,
                                  metrics=["demonstration_mm", "command_mm", "recovery_mm"],
                                  bootstrap=s.REPEATS, bootstrap_seed=s.BS_SEED, seeds=s.SEEDS,
                                  tasks=tasks, statistics=stats, decisions=decisions)))


class TestStats21(unittest.TestCase):
    def test_roster(self):
        ids = s.expected_ids()
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 101780)
        self.assertEqual(sum("_loop_" in k for k in ids), 12320)
        for t, (n, _, before, old, now) in audit.COUNTS.items():
            take = audit.middle(n, before)[audit.middle(before, old)][audit.middle(old, now)]
            np.testing.assert_array_equal(s.selection(t), take)
            np.testing.assert_array_equal(s.signs(t), np.random.default_rng([261280, n]).choice([-1, 1], n)[take])

    def test_virtual_feedback_and_bad_clock(self):
        task = "blocks"
        trace = sample(task)
        truth = np.zeros((s.LOOP[task], 30, 2, 3))
        score = s.outcomes(task, trace, truth)
        np.testing.assert_allclose(score["drift"][:, :, 1::2], 7.)
        np.testing.assert_allclose(score["residual"][:, :, ::2], 0.)
        for j in range(20):
            np.testing.assert_allclose(score["residual"][:, j, 1::2], j+1)
        for field, index in (("drive", (0, 12, 1, 17, 1, 2)), ("gain", (0, 12, 0, 2)),
                             ("injection", (0, 10, 1, 5, 0, 1)), ("cmd", (0, 2, 1, 1, 1, 1))):
            altered = trace[field].copy()
            altered[index] += .001
            with self.assertRaises(ValueError):
                s.outcomes(task, dict(trace, **{field: altered}), truth)

    def test_shot_separation(self):
        cache = EX.resolve()
        roster = [dict(task="blocks",fold="real_check",episode=k,video=f"past{k}") for k in range(927)]
        summary, data = {},{}
        for task in audit.COUNTS:
            path = cache/f"{task}_real_fit.npz"
            summary[task] = dict(n=3072,episodes=48,digest=audit.sha(b"x"))
            # Recreate the midpoint sampling on a 48-trajectory fixture.
            order = np.r_[np.arange(2,48,4)]
            for extra in (12,24):
                pool = np.setdiff1d(np.arange(48),order)
                order = np.r_[order,pool[(2*np.arange(extra)+1)*len(pool)//(2*extra)]]
            rows = 84*np.repeat(order,64)+np.tile(np.arange(64),48)
            data[path] = dict(episode=np.repeat(order+1000,64),
                              sha256=np.repeat([f"{task}{i}" for i in order],64),
                              rows=rows,frame=np.tile(np.arange(64)+2,48),
                              lengths=np.full(3072,107),links=np.zeros((3072,2),int),
                              tracks=np.ones((3072,1)),baseline=np.zeros((3072,2)))
            data[audit.ARCHIVED/path.name] = {k:v[:768].copy() for k,v in data[path].items()}
            data["v05/cache/"+path.name] = {"sizes":np.full(48,84,int)}
        with patch.object(Path,"read_bytes",return_value=b"x"), \
                patch.object(audit,"read",return_value=summary), \
                patch.object(np,"load",side_effect=lambda p,allow_pickle: nullcontext(data[p])):
            audit.check_shots(summary,roster,cache)
            roster[0]["episode"] = 1000
            with self.assertRaises(AssertionError):
                audit.check_shots(summary,roster,cache)
            roster[0].update(episode=0,video="fruit1")
            with self.assertRaises(AssertionError):
                audit.check_shots(summary,roster,cache)
            roster[0]["video"] = "past0"
            data[cache/"fruit_real_fit.npz"]["frame"][-1] += 1
            with self.assertRaises(AssertionError):
                audit.check_shots(summary,roster,cache)

    def test_linear_goal_in_command(self):
        data = sample("blocks")
        n = len(data["cmd"])
        g = np.zeros((n,20,6))
        g[:,:,0] = target_offsets(s.REAL["blocks"])[s.selection("blocks")]/1000
        self.assertEqual(audit.handoff(data,g),0)
        with self.assertRaises(AssertionError):
            audit.handoff(data,g[:,::-1])
        g[1,4,0] = .28
        # One clipped arm. Reroute the entire goal to +X and update both conditions.
        data["first_xyz"][1] = 0.
        data["pos"][1,:,:,5] = 0.
        data["cmd"][1,:,:,14] = 0.
        data["cmd"][1,:,:,14,0,0] = np.minimum(g[1,:,0,None]/6,.025)
        with self.assertRaises(AssertionError):
            audit.handoff(data,g)
        data["caps"][1,4] = 1
        self.assertEqual(audit.handoff(data,g),2)
        data["cmd"][1,4,1,14,0,1] += .001
        with self.assertRaises(AssertionError):
            audit.handoff(data,g)

    def test_exposures(self):
        models = {}
        for key in s.SOURCES[:16]:
            real = 102400 if key[0]=="A" else 51200
            sim = 51200 if key[0] in "CE" else 0
            models[key] = dict(steps=(real+sim)//256,samples=real+sim,
                               presentations=dict(real=real,sim=sim),
                               episodes=dict(real=int(key[1:]),sim=12 if sim else 0))
        audit.training(models)
        models["E12"]["presentations"] = dict(real=51201,sim=51199)
        with self.assertRaises(AssertionError):
            audit.training(models)

    def test_paired_and_independent(self):
        tables,arrays = synthetic("blocks")
        result = s.summarize("blocks",tables,arrays)
        errors = {d:[dict(zip(s.SOURCES,a.T,strict=True)) for a in e] for d,e in tables.items()}
        stats = [{k:a[i] for k,a in arrays.items()} for i in range(7)]
        pairs = audit.comparisons(errors,stats,result,Counter())
        self.assertEqual(len(pairs),128)
        for key,(x,y) in pairs.items():
            audit.interval(x,y,result["paired"][key])
        for k in ("C6_A6","C48_A48"):
            self.assertAlmostEqual(result["paired"]["recovery_"+k]["diff"],1.)
        self.assertAlmostEqual(result["paired"]["recovery_C_A_scale"]["diff"],0.)
        p = result["paired"]
        self.assertAlmostEqual(p["E_R_scale"]["diff"],p["E48_R48"]["diff"]-p["E6_R6"]["diff"])
        x,y = pairs["C48_R48"]
        with self.assertRaises(AssertionError):
            audit.interval(x,y,dict(p["C48_R48"],ci=[-50.,50.]))
