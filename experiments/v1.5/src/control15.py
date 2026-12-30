"""Velocity-aware paired inputs and perturbations around a frozen online D goal."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

from base11 import midpoint, observed, save_npz
from control11 import CASES as V10_CASES, V10_HASH, execute, first_origin, require
from control13 import COUNTS, Residual, _linear, _updates, make

METHODS = ("linear_goal", "pair", "project")
CASES = ("clean", "y20", "wave", "warm", "warm_y20", "warm_wave")


def history(n, seed):
    """A shared trajectory per start, sampled at the current and previous observations."""
    rng = np.random.default_rng([seed, 15])
    amplitude = rng.normal(0., .012, (n, 6))
    phi = rng.uniform(0., 2*np.pi, (n, 1))

    def offsets(t):
        phase = 2*np.pi*t[None, :]/.8 + phi
        return (amplitude[:, None]*np.sin(phase)[:, :, None]).reshape(-1, 6)

    t = np.array([.25, .50, .75])
    shift = offsets(t)
    return shift.astype("f"), (shift-offsets(t-.05)).astype("f")


def examples(fit, seed, task, scales, teacher, ix, d):
    """Order by origin, update, then nominal and displaced observations."""
    import head10 as h

    d = np.asarray(d, dtype=float)
    require(len(ix) == 1024 and task in COUNTS and d.shape == (1024, 6)
            and np.isfinite(d).all(), "controller population")
    current, phase, _ = _updates(ix, fit["sizes"], seed)
    shifted, change = history(len(ix), seed)
    rows = np.repeat(current, 2)
    phases = np.repeat(phase, 2)
    shift = np.zeros((len(rows), 6), "f")
    shift[1::2] = shifted
    # Delta XYZ is a displacement over 50 ms, not a velocity in metres per second.
    now = dict(x=fit["x"][rows].copy(), start=fit["start"][rows])
    now["x"][:, h.XYZ] += shift
    now["x"][1::2, h.XYZ+26] += change
    norm = h.feature(now, scales, task, "dq")
    d5 = h.predict(teacher, norm, scales)[:, h.FIVE]
    gap = np.repeat(d, 6, axis=0)-now["x"][:, h.XYZ]
    x = np.zeros((len(rows), 68), "f")
    x[:, :67] = h.design(norm, d5, gap, phases, True)
    linear = _linear(gap, d5, phases)
    response = fit["y"][rows[:, None], h.FIVE]-shift-d5
    y = ((response-linear)/.05).astype("f")
    require(x.shape == (6144, 68) and y.shape == (6144, 6)
            and np.isfinite(x).all() and np.isfinite(y).all(), "training matrix")
    return (x.reshape(3072, 2, 68), y.reshape(3072, 2, 6),
            (linear/.05).astype("f").reshape(3072, 2, 6))


class Pulse:
    """Modify only the executed plant input, never the nominal command or callback."""
    def __init__(self, plant, case, sign):
        require(sign in (-1, 1) and case in CASES, "unregistered perturbation")
        self.offset = np.zeros(30)
        if case.endswith("y20"):
            self.offset[4:8] = .020*sign
        elif case.endswith("wave"):
            self.offset[4:20] = .020*sign*np.sin(2*np.pi*np.arange(1,17)/16)
        self.plant = plant
        self.observe, self.half = plant.observe, plant.half
        self.injection = np.empty((30, 2, 3))
        self.tick = 0

    @property
    def d(self):
        return self.plant.d

    @property
    def _mj(self):
        return self.plant._mj

    @property
    def m(self):
        return self.plant.m

    def reset(self, q):
        self.qvel = None
        self.tick = 0
        self.plant.reset(q)

    def step(self, xyz, rot):
        # V1.0 applies warm qvel after reset. Read it before the first integration.
        if self.tick == 0:
            self.qvel = self.d.qvel.copy()
        delta = self.offset[self.tick]
        self.tick += 1
        before = xyz
        if delta:
            xyz = xyz.copy()
            xyz[0, 1] += delta
            xyz[1, 1] -= delta
        self.injection[self.tick-1] = xyz-before
        return self.plant.step(xyz, rot)


def crossed(rollout, plant, policies, records):
    """Run all controllers on the same initial observation and signed pulses."""
    n = len(records)
    require(n > 0 and set(policies) == set(METHODS), "control branches")
    shape = (n, len(METHODS), len(CASES))
    pos = np.empty((*shape, 30, 2, 3))
    cmd = np.empty_like(pos)
    injection = np.empty_like(pos)
    qvel = np.empty((*shape,12))
    ik = np.empty(shape, np.int16)
    caps = np.empty_like(ik)
    times = np.empty((*shape, 4))
    d_goal = np.empty((n, 6))
    for i, row in enumerate(records):
        for j, k in np.ndindex(*shape[1:]):
            policy = policies[METHODS[j]]
            mode = "guided" if j else "linear_goal"
            if j:
                require(policy.code == 0., "unexpected confidence input")
            # V1.0 is called with its internal perturbation disabled. The same
            # input adapter handles pulses and waves at both reset velocities.
            sim = Pulse(plant, CASES[k], row["sign"])
            replay = partial(rollout, warm=CASES[k].startswith("warm"))
            obs, c, d, count, hits, ms = execute(replay, sim, policy, row, None, mode, 0)
            require(sim.tick == 30, "plant clock")
            if (j, k) == (0, 0):
                d_goal[i] = d
            require(np.array_equal(d, d_goal[i]), "first D prediction changed")
            idx = i, j, k
            injection[idx] = sim.injection
            qvel[idx] = sim.qvel
            pos[idx], cmd[idx], ik[idx], caps[idx], times[idx] = obs, c, count, hits, ms
        require(np.all(cmd[i, :, :, :8] == cmd[i, 0, 0, :8]), "early command")
        require(np.all(pos[i, :, :, :8] == pos[i, 0, :, :8]), "early motion")
        speed = np.asarray(row["main"]["x"], "f")[40:52].astype(float)*20.
        for start, velocity in ((0, np.zeros(12)), (3, speed)):
            sl = slice(start, start+3)
            require(np.all(qvel[i,:,sl] == velocity), "incorrect initial speed")
            require(np.all(pos[i,:,sl,:4] == pos[i,0,start,:4]), "early disturbance")
    require(all(np.isfinite(a).all() for a in (pos, cmd, times, d_goal, injection)), "nonfinite rollout")
    return dict(pos=pos, cmd=cmd, injection=injection, qvel=qvel,
                ik=ik, caps=caps, timer_ms=times, d_goal=d_goal,
                sign=np.array([r["sign"] for r in records], dtype=np.int8),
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
            selected = f["real_d"][ix]
            require(selected.shape == (len(ix), 6) and np.isfinite(selected).all(), "D inputs")
        policies = {"linear_goal": original}
        for key, m in _load_heads(work, stem, seed).items():
            policies[key] = Residual(task, scales, teacher, m)

    labels = [(case, method) for case, ms in CFG["cases"].items() for method in ms]
    with np.load(DATA/(stem+".npz"), allow_pickle=False) as f:
        archived = f["traces"].reshape(n, len(labels), 2, 30, 2, 3)
    # Always replay original origin zero, independently of the closed-loop subsample.
    bp, bc = first_origin(rollout, plant, original, records[0], labels, archived[0])
    if not probe:
        arrays = crossed(rollout, plant, policies, [records[i] for i in ix])
        require(np.allclose(arrays["d_goal"], selected, atol=1.e-5, rtol=0),
                "single vs batch D")
        refs = archived[ix][:, [labels.index((c, "linear_goal")) for c in V10_CASES]]
        for j, field in enumerate(("pos", "cmd")):
            require(np.array_equal(arrays[field][:, 0, :2], refs[:, :, j]), "D linear drift")
            require(np.all(arrays[field][:, :, :2, :8] == refs[:, None, :, j, :8]),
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
