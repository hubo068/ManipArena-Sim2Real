"""Synthetic scoring tests. No trajectory, video, model or training dependency."""
from collections import Counter
import json
from pathlib import Path
import sys
import unittest

import numpy as np

EX = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(EX/f"v1.{v}"/"src") for v in (9, 8)]
import independent19 as audit
import stats19 as s


def sample(task):
    n = s.LOOP[task]
    shape = (n, 4, 18)
    sign = s.signs(task)
    pulse = np.zeros((*shape, 30, 2, 3))
    wave = .02*np.sin(np.arange(1, 17)*np.pi/8)
    pulse[:, :, 1::2, 4:20, 0, 1] = sign[:, None, None, None]*wave
    pulse[..., 1, 1] = -pulse[..., 0, 1]
    pos = pulse.copy()
    # True recovery residual is 1/2/3/4 mm according to method.
    pos[:, :, 1::2, 20:, 0, 0] = .001*np.arange(1, 5)[None, :, None, None]
    cmd = np.zeros_like(pos)
    cmd[..., 1, 2] = .005
    cmd[:, :, 1::2, 20:, 1, 0] = .007
    drive = np.zeros_like(pos)
    for j in range(18):
        for k in range(30):
            ratio = .65+.30*np.sin(2*np.pi*((k+1)/(15, 10, 30)[j//6]+(j%6//2)/3))
            prev = drive[:, :, j, k-1]
            drive[:, :, j, k] = prev+ratio*(cmd[:, :, j, k]-prev)
    gain = np.full((*shape, 3), .625)
    gain[:, 0], gain[:, 1], gain[:, 2] = 0., 1., [.3, .7, .9]
    return dict(pos=pos, injection=pulse, gain=gain, cmd=cmd, drive=drive,
                ik=np.zeros(shape, int), caps=np.zeros(shape, int), start_xyz=np.zeros((n, 2, 3)),
                timer_ms=np.ones((*shape, 4)))


def synthetic(task):
    trace = sample(task)
    scores = s.outcomes(task, trace, np.zeros((s.LOOP[task], 30, 2, 3)))
    arrays = {k: np.stack([v]*7) for k, v in scores.items()}
    rng = np.random.default_rng(135)
    tables, choices = {}, {}
    for dom, n in (("sim", s.SIM[task]), ("real", s.REAL[task])):
        d = rng.uniform(10, 30, (7, n))
        q = d+np.resize([1., -2., 0.], (7, n))
        errors = dict(d=d, visual=d+4*(q-d), quarter=q, calibrated=d)
        for key, suffix in s.FORECAST.items():
            value = rng.standard_normal(d.shape)
            choices[dom+suffix] = value
            errors[key] = np.where(value > 0, q, d)
        tables[dom] = np.stack([errors[key] for key in s.SOURCES], axis=-1)
    return tables, arrays, choices


def fixture():
    tasks = {t: s.summarize(t, *synthetic(t)) for t in s.REAL}
    stats = {k: {t: r["paired"][k]["ci"][1] for t, r in tasks.items()} for k in s.PRIMARY}
    decisions = {k: all(x < 0 for x in v.values()) for k, v in stats.items()}
    return json.loads(s.dump(dict(level="independent_mujoco", score_sha256="0"*64,
                                  metrics=["demonstration_mm", "command_mm", "recovery_mm"],
                                  bootstrap=s.REPEATS, bootstrap_seed=s.BS_SEED, seeds=s.SEEDS,
                                  tasks=tasks, statistics=stats, decisions=decisions)))


class TestStats19(unittest.TestCase):
    def test_roster(self):
        ids = s.expected_ids()
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 66906)
        self.assertEqual(sum("_loop_" in k for k in ids), 22176)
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
        for j in range(4):
            np.testing.assert_allclose(score["residual"][:, j, 1::2], j+1)
        for field, index in (("drive", (0, 3, 16, 17, 1, 2)), ("gain", (0, 3, 12, 2)),
                             ("injection", (0, 3, 13, 5, 0, 1)), ("cmd", (0, 2, 9, 1, 1, 1))):
            altered = trace[field].copy()
            altered[index] += .001
            with self.assertRaises(ValueError):
                s.outcomes(task, dict(trace, **{field: altered}), truth)

    def test_value_sign_ties_and_regret(self):
        v = np.broadcast_to([-1., 0., 1., 2.], (7, 4))
        errors = np.full((7, 4, 10), 10.)
        q = errors[..., 2] = np.broadcast_to([9., 10., 12., 7.], (7, 4))
        for name in ("full", "sign"):
            errors[..., s.SOURCES.index(name)] = np.where(v > 0, q, 10.)
            record = s.gate_stats(errors, name, v)
            audit.decision(q, errors[..., 0], v, name, record)
            self.assertEqual(record["accepted"], 14)
            self.assertEqual(record["regret"], .75)
            self.assertEqual(record["realized"], .25)
            self.assertEqual(record["mae"], None if name == "sign" else 1.5)
        errors[0, 0, -1] = 9.
        with self.assertRaises(ValueError):
            s.gate_stats(errors, "sign", v)

    def test_paired_and_independent(self):
        tables, arrays, choices = synthetic("blocks")
        result = s.summarize("blocks", tables, arrays, choices)
        errors = {d: [dict(zip(s.SOURCES, a.T, strict=True)) for a in e] for d, e in tables.items()}
        forecasts = {d: [{k: choices[d+suffix][i] for k, suffix in s.FORECAST.items()}
                         for i in range(7)] for d in tables}
        stats = [{k: a[i] for k, a in arrays.items()} for i in range(7)]
        pairs = audit.comparisons(errors, forecasts, stats, result, Counter())
        self.assertEqual(len(pairs), 49)
        for key, (x, y) in pairs.items():
            audit.interval(x, y, result["paired"][key])
        for name in ("recovery_fixed", "recovery10_fixed", "recovery15_fixed", "recovery30_fixed"):
            self.assertAlmostEqual(result["paired"][name]["diff"], -1.)
        x, y = pairs["full_d"]
        with self.assertRaises(AssertionError):
            audit.interval(x, y, dict(result["paired"]["full_d"], ci=[-50., 50.]))
