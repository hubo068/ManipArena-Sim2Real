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
sys.path[:0] = [str(EX/v/"src") for v in ("v2.0", "v1.9", "v1.8")]
import independent20 as audit
import stats20 as s


def target_offsets(n):
    return np.random.default_rng(135).uniform(-6., 8., size=(n, 9))


def sample(task):
    n = s.LOOP[task]
    shape = (n, 13, 6)
    sign = s.signs(task)
    pulse = np.zeros((*shape, 30, 2, 3))
    wave = .02*np.sin(np.arange(1, 17)*np.pi/8)
    pulse[:, :, 1::2, 4:20, 0, 1] = sign[:, None, None, None]*wave
    pulse[..., 1, 1] = -pulse[..., 0, 1]
    pos = pulse.copy()
    # Distinct clean position per controller, and one extra mm of residual per index.
    pos[:, :, :, 8:, 1, 2] = .0005*np.arange(1, 14)[None, :, None, None]
    pos[:, :, 1::2, 20:, 0, 0] = .001*np.arange(1, 14)[None, :, None, None]
    cmd = np.zeros_like(pos)
    cmd[..., 1, 2] = .005
    cmd[:, 4:, :, :8] = 0.
    cmd[:, :, 1::2, 20:, 1, 0] = .007
    cmd[:, 4:, :, 14, 0, 0] = target_offsets(s.REAL[task])[s.selection(task), :, None]/6000
    drive = np.zeros_like(pos)
    for j in range(6):
        for k in range(30):
            ratio = .65+.30*np.sin(2*np.pi*((k+1)/15+(j%6//2)/3))
            prev = drive[:, :, j, k-1]
            drive[:, :, j, k] = prev+ratio*(cmd[:, :, j, k]-prev)
    gain = np.full((*shape, 3), .625)
    gain[:, 4:] = 0.
    gain[:, 0], gain[:, 1], gain[:, 2] = 0., 1., [.3, .7, .9]
    return dict(pos=pos, injection=pulse, gain=gain, cmd=cmd, drive=drive,
                ik=np.zeros(shape, int), caps=np.zeros(shape, int), start_xyz=np.zeros((n, 2, 3)),
                timer_ms=np.ones((*shape, 4)))


def synthetic(task):
    trace = sample(task)
    scores = s.outcomes(task, trace, np.zeros((s.LOOP[task], 30, 2, 3)))
    arrays = {k: np.stack([v]*7) for k, v in scores.items()}
    rng = np.random.default_rng(135)
    tables = {dom: rng.uniform(10., 30., size=(7, size, 11))
              for dom, size in (("sim", s.SIM[task]), ("real", s.REAL[task]))}
    for table in tables.values():
        table[:, :, 2:] = table[:, :, :1]+target_offsets(table.shape[1])[None]
    return tables, arrays


def fixture():
    tasks = {t: s.summarize(t, *synthetic(t)) for t in s.REAL}
    stats = {k: {t: r["paired"][k]["ci"][1] for t, r in tasks.items()} for k in s.PRIMARY}
    decisions = {k: all(x < 0 for x in v.values()) for k, v in stats.items()}
    return json.loads(s.dump(dict(level="independent_mujoco", score_sha256="0"*64,
                                  metrics=["demonstration_mm", "command_mm", "recovery_mm"],
                                  bootstrap=s.REPEATS, bootstrap_seed=s.BS_SEED, seeds=s.SEEDS,
                                  tasks=tasks, statistics=stats, decisions=decisions)))


class TestStats20(unittest.TestCase):
    def test_roster(self):
        ids = s.expected_ids()
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 73227)
        self.assertEqual(sum("_loop_" in k for k in ids), 24024)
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
        for j in range(13):
            np.testing.assert_allclose(score["residual"][:, j, 1::2], j+1)
        for field, index in (("drive", (0, 12, 5, 17, 1, 2)), ("gain", (0, 12, 4, 2)),
                             ("injection", (0, 10, 3, 5, 0, 1)), ("cmd", (0, 2, 1, 1, 1, 1))):
            altered = trace[field].copy()
            altered[index] += .001
            with self.assertRaises(ValueError):
                s.outcomes(task, dict(trace, **{field: altered}), truth)

    def test_shot_separation(self):
        cache = EX.resolve()
        roster = [dict(task="blocks", fold="real_check", episode=k, video=f"past{k}") for k in range(927)]
        summary, data = {}, {}
        for task in audit.COUNTS:
            path = cache/f"{task}_real_fit.npz"
            summary[task] = dict(n=768, episodes=12, unmatched=0, empty=768, digest=audit.sha(b"x"))
            data[path] = dict(episode=np.repeat(np.arange(12)+1000, 64),
                              sha256=np.repeat([f"{task}{i}" for i in range(12)], 64),
                              rows=np.arange(768), frame=np.tile(np.arange(64)+2, 12),
                              lengths=np.full(768, 100), links=np.zeros((768, 2, 12), int),
                              tracks=np.zeros((768, 3, 12, 16), np.float32))
        with patch.object(Path, "read_bytes", return_value=b"x"), \
                patch.object(np, "load", side_effect=lambda p, allow_pickle: nullcontext(data[p])):
            audit.check_shots(summary, roster, cache)
            roster[0]["episode"] = 1000
            with self.assertRaises(AssertionError):
                audit.check_shots(summary, roster, cache)
            roster[0].update(episode=0, video="fruit1")
            with self.assertRaises(AssertionError):
                audit.check_shots(summary, roster, cache)

    def test_neutral_packet(self):
        data = sample("blocks")
        audit.neutral(data["cmd"], data["start_xyz"])
        data["cmd"][:, 4:, :, :8] = data["cmd"][:, :1, :, :8]
        with self.assertRaises(AssertionError):
            audit.neutral(data["cmd"], data["start_xyz"])

    def test_linear_goal_in_command(self):
        data = sample("blocks")
        n = len(data["cmd"])
        g = np.random.default_rng(15)
        other = g.uniform(-.01, .01, (n, 9, 6))
        delta = (other-other[:, :1])/6
        data["cmd"][:, 4:, :, 14] = data["cmd"][:, 4:5, :, 14]+delta.reshape(n, 9, 1, 2, 3)
        data["cmd"][:, :4, :, 14] += .01  # Historical packets cannot influence this identity.
        np.testing.assert_array_equal(audit.handoff(data, other), np.full(8, n*6))
        with self.assertRaises(AssertionError):
            audit.handoff(data, other[:, ::-1])
        data["caps"][0, 4, 0] = 1
        data["cmd"][0, 4, 0, 14] += .005
        self.assertEqual(audit.handoff(data, other)[0], n*6-1)

    def test_paired_and_independent(self):
        tables, arrays = synthetic("blocks")
        result = s.summarize("blocks", tables, arrays)
        errors = {d: [dict(zip(s.SOURCES, a.T, strict=True)) for a in e] for d, e in tables.items()}
        stats = [{k: a[i] for k, a in arrays.items()} for i in range(7)]
        pairs = audit.comparisons(errors, stats, result, Counter())
        self.assertEqual(len(pairs), 72)
        for key, (x, y) in pairs.items():
            audit.interval(x, y, result["paired"][key])
        self.assertAlmostEqual(result["paired"]["recovery_adaptive_fixed"]["diff"], -1.)
        self.assertAlmostEqual(result["paired"]["recovery_F_A"]["diff"], 5.)
        x, y = pairs["F_A"]
        with self.assertRaises(AssertionError):
            audit.interval(x, y, dict(result["paired"]["F_A"], ci=[-50., 50.]))
