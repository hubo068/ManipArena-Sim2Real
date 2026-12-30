"""Confidence ablation with a learned residual around frozen linear guidance.

Only the last training input differs between the two new controllers.
Both observe the chosen goal. The confidence feature is withheld on D.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from base11 import midpoint, observed, save_npz
from control11 import CASES, V10_HASH, execute, first_origin, require

SOURCES = ("d", "visual", "fused")
METHODS = ("linear_goal", "blind", "adaptive")
COUNTS = dict(blocks=32, fruit=56, buttons=47)


def _updates(ix, sizes, seed):
    """Three updates per origin. All goal sources share each perturbation."""
    ix, sizes = np.asarray(ix), np.asarray(sizes)
    require(sizes.ndim == 1 and sizes.dtype.kind in "ui" and np.all(sizes > 0),
            "invalid trajectories")
    end = sizes.cumsum()
    require(ix.ndim == 1 and ix.dtype.kind in "ui" and 0 < len(ix) == len(np.unique(ix))
            and np.all(ix >= 0) and np.all(ix < end[-1]), "invalid training origins")
    ix = ix.astype(np.int64)
    require(np.all(ix+20 < end[np.searchsorted(end, ix, side="right")]), "episode boundary")
    phase = np.tile(np.arange(1, 4), len(ix))
    current = np.repeat(ix, 3) + 5*phase
    shift = np.random.default_rng([seed, 13]).normal(0., .012, (len(current), 6)).astype("f")
    return current, phase, shift


def make(seed):
    import torch
    from torch import nn

    torch.manual_seed(int(seed))
    return nn.Sequential(nn.Linear(68, 64), nn.SiLU(), nn.Linear(64, 64),
                         nn.SiLU(), nn.Linear(64, 6))


def _targets(goals, p, n):
    g, p = np.asarray(goals), np.asarray(p)
    require(g.shape == (n, 3, 6) and np.isfinite(g).all(), "goal coverage")
    require(p.shape == (n,) and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)),
            "invalid confidence")
    delta = g[:, 1:]-g[:, :1]
    require(np.linalg.norm(delta.reshape(-1, 2, 3), axis=-1).max() <= .050001, "endpoint cap")
    require(np.allclose(delta[:, 1], p[:, None]*delta[:, 0], atol=1e-6, rtol=0),
            "fusion and confidence mismatch")
    return g


def _codes(p):
    """Order matches SOURCES. No visual confidence is supplied with D."""
    return (2*np.asarray(p, dtype=float)[:, None]-1)*np.array([[0., 1., 1.]])


def _clip(delta):
    a = np.asarray(delta, dtype=float)
    require(a.shape[-1] == 6 and np.isfinite(a).all(), "invalid translation")
    v = a.reshape(-1, 2, 3)
    return (v/np.maximum(1., np.linalg.norm(v, axis=-1, keepdims=True)/.05)).reshape(a.shape)


def _linear(gap, d5, phase):
    return _clip(gap/(4-np.asarray(phase)[..., None])-d5)


def examples(fit, seed, task, scales, teacher, ix, goals, p):
    """One row for every origin, phase, and goal, in that order."""
    import head10 as h

    require(len(ix) == 1024 and task in COUNTS, "controller population")
    current, phase, shift = _updates(ix, fit["sizes"], seed)
    g = _targets(goals, p, len(ix))
    now = dict(x=fit["x"][current].copy(), start=fit["start"][current])
    now["x"][:, h.XYZ] += shift
    norm = h.feature(now, scales, task, "dq")
    d5 = h.predict(teacher, norm, scales)[:, h.FIVE]
    gap = g.repeat(3, axis=0)-now["x"][:, h.XYZ][:, None]
    code = _codes(p).repeat(3, axis=0)
    design = np.stack([h.design(norm, d5, gap[:, j], phase, True)
                       for j in range(3)], axis=1)
    adaptive = np.concatenate([design, code[..., None]], axis=2).reshape(-1, 68).astype("f")
    blind = adaptive.copy()
    blind[:, -1] = 0
    correction = _linear(gap, d5[:, None], phase[:, None])
    y = fit["y"][current[:, None], h.FIVE]-shift-d5
    target = ((y[:, None]-correction)/.05).reshape(-1, 6).astype("f")
    require(adaptive.shape == blind.shape == (9216, 68) and target.shape == (9216, 6)
            and all(np.isfinite(v).all() for v in (blind, adaptive, target)),
            "controller training matrices")
    return blind, adaptive, target


class Residual:
    """Support the V1.0 rollout callback without changing the first packet."""
    def __init__(self, task, scales, teacher, head):
        self.task, self.scales, self.teacher, self.head = task, scales, teacher, head
        self.timer, self.caps, self.code = [], 0, 0.

    def __call__(self, x, start, phase, goal, mode):
        import head10 as h
        import torch

        require(mode == "guided", "learned callback")
        begin = time.perf_counter_ns()
        norm = h.feature(dict(x=x[None], start=start[None]), self.scales, self.task, "dq")
        d = h.predict(self.teacher, norm, self.scales)[0]
        if phase:
            gap, before = goal-x[h.XYZ], d[h.FIVE].copy()
            linear = _linear(gap, before, phase)
            inputs = h.design(norm, before[None], gap[None], np.array([phase]), True)
            a = np.column_stack((inputs, [self.code])).astype("f")
            with torch.inference_mode():
                residual = self.head(torch.from_numpy(a)).numpy()[0].astype(float)
            d[h.FIVE] += _clip(linear+.05*residual)
            amount = np.linalg.norm((d[h.FIVE]-before).reshape(2, 3), axis=1).max()
            require(amount < .050001, "combined correction cap")
            self.caps += int(amount > .049999)
        self.timer.append((time.perf_counter_ns()-begin)*1e-6)
        return d


def crossed(rollout, plant, policies, records, goals, p):
    """Axes are origin, goal, controller and disturbance, then tick/arm/xyz."""
    n = len(records)
    goals = _targets(goals, p, n)
    codes = _codes(p)
    require(set(policies) == set(METHODS), "control branches")
    shape = (n, 3, 3, 2)
    pos = np.empty((*shape, 30, 2, 3))
    cmd = np.empty_like(pos)
    ik = np.empty(shape, np.int16)
    caps = np.empty_like(ik)
    times = np.empty((*shape, 4))
    d_goal = np.empty((n, 6))
    for i, row in enumerate(records):
        for g, j, k in np.ndindex(3, 3, 2):
            method = METHODS[j]
            mode = "linear_goal" if j == 0 else "guided"
            if j:
                policies[method].code = codes[i, g] if method == "adaptive" else 0.
            given = goals[i, g] if g else None
            obs, c, d, count, hits, ms = execute(rollout, plant, policies[method], row,
                                                 given, mode, k)
            if (g, j, k) == (0, 0, 0):
                d_goal[i] = d
            require(np.array_equal(d, d_goal[i]), "first D prediction changed")
            idx = i, g, j, k
            pos[idx], cmd[idx], ik[idx], caps[idx], times[idx] = obs, c, count, hits, ms
        require(np.all(cmd[i, ..., :8, :, :] == cmd[i, 0, 0, 0, :8]), "early command")
        require(np.all(pos[i, ..., :8, :, :] == pos[i, 0, 0, :, :8]), "early motion")
        require(np.array_equal(pos[i, :, :, 0, :4], pos[i, :, :, 1, :4]), "early disturbance")
    require(all(np.isfinite(a).all() for a in (pos, cmd, times, d_goal)), "nonfinite rollout")
    return dict(pos=pos, cmd=cmd, ik=ik, caps=caps, timer_ms=times, d_goal=d_goal,
                goals=goals, p=p, sign=np.array([r["sign"] for r in records], dtype=np.int8),
                real_rows=np.array([r["main"]["row"] for r in records], dtype=np.int64))


def _load_heads(work, stem, seed):
    import torch
    from base10 import digest, read
    from train05 import fingerprint

    models = {}
    records = read(work/f"train_{stem}.json")["models"]
    for key in METHODS[1:]:
        p = work/f"{stem}_{key}.pt"
        require(digest(p) == records[key]["file"], "changed controller file")
        m = make(seed)
        m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        require(fingerprint(m) == records[key]["terminal"], "changed controller weights")
        models[key] = m.eval()
    return models


def main(work, task, seed, probe):
    import mujoco
    from base10 import CFG, DATA, cache, digest, heads, prev, read, scaler, upstream
    from control10 import rollout
    from coords03 import geometry
    from freeze10 import frozen
    from plant09 import Plant
    from run10 import Policy, valid
    from train05 import setup

    require(mujoco.__version__ == "3.2.7" and task in COUNTS and seed in CFG["seeds"],
            "unregistered replay")
    require(not probe or (task, seed) == ("blocks", 261270), "probe scope")
    stem = f"{task}_{seed}"
    target = work/f"loop_{stem}.npz"
    require(probe or (not target.exists() and target.resolve() == target), "existing output")
    setup()
    frozen()
    meta, old = upstream()
    require(digest(DATA/"summary.json") == V10_HASH, "archived scores")
    summary = read(DATA/"summary.json")
    done = stem+".done.json"
    require(summary["manifest"] == digest(DATA/"frozen.json") and
            summary["tasks"][task]["shards"][done] == digest(DATA/done), "untrusted archive")
    valid(task, seed)
    records = observed(task)
    n = len(records)
    require(n == CFG["tasks"][task] and all(r["index"] == i for i, r in enumerate(records)),
            "frozen origin order")
    ix = midpoint(n, COUNTS[task])
    plant = Plant(geometry())
    scales = scaler(cache(task, CFG["fit"], meta))
    teacher = prev.load(task, seed, "dq", old)
    original = Policy(task, scales, teacher, heads(task, seed))
    if not probe:
        path = work/f"goals_{stem}.npz"
        require(path.resolve() == path, "linked endpoint file")
        with np.load(path, allow_pickle=False) as f:
            require(np.array_equal(f["real_rows"], [r["main"]["row"] for r in records]),
                    "endpoint origin mismatch")
            estimates = np.stack([f["real_"+s] for s in SOURCES], axis=1)
            p = f["real_p"]
            selected = _targets(estimates, p, n)[ix]
        policies = {"linear_goal": original}
        for key, m in _load_heads(work, stem, seed).items():
            policies[key] = Residual(task, scales, teacher, m)

    labels = [(case, method) for case, ms in CFG["cases"].items() for method in ms]
    with np.load(DATA/(stem+".npz"), allow_pickle=False) as f:
        archived = f["traces"].reshape(n, len(labels), 2, 30, 2, 3)
    # Always replay original origin zero, independently of the closed-loop subsample.
    bp, bc = first_origin(rollout, plant, original, records[0], labels, archived[0])
    if not probe:
        arrays = crossed(rollout, plant, policies, [records[i] for i in ix], selected, p[ix])
        require(np.allclose(arrays["d_goal"], selected[:, 0], atol=1.e-5, rtol=0),
                "single vs batch D")
        refs = archived[ix][:, [labels.index((c, "linear_goal")) for c in CASES]]
        for j, field in enumerate(("pos", "cmd")):
            require(np.array_equal(arrays[field][:, 0, 0], refs[:, :, j]), "D linear drift")
            require(np.all(arrays[field][..., :8, :, :] == refs[:, None, None, :, j, :8]),
                    "V1.0 prefix drift")
        save_npz(target, **arrays, baseline_pos=bp, baseline_cmd=bc)
    print(json.dumps(dict(task=task, seed=seed, probe=probe, baseline_matches=4,
                          new_branches=0 if probe else len(ix)*18)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("task")
    p.add_argument("seed", type=int)
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    main(args.work.resolve(), args.task, args.seed, args.probe)
