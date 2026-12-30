"""Exact Cartesian matching and a constant-lag control for V1.6 speed variation."""
import argparse
import json
from pathlib import Path

import numpy as np

from base11 import midpoint, observed, save_npz
from control11 import CASES as V10_CASES, V10_HASH, execute, first_origin, require
from control13 import COUNTS, Residual, _linear, _updates, make
from control15 import Pulse as OriginalPulse

import control16 as history16
from control16 import XYZ, BETA

METHODS = ("linear_goal", "pair", "kine", "matched")
CASES = ("clean", "y20", "wave", "lag", "lag_y20", "lag_wave", "slew", "slew_y20", "slew_wave")
LAG = np.full(30, .65)
CARTESIAN = np.r_[XYZ, XYZ+26]
REST = np.setdiff1d(np.arange(52), CARTESIAN)


def matched(clean, prior, offsets, chains):
    """Project the exact V1.6 augmented sample onto XYZ and 50 ms XYZ deltas."""
    full = history16.augment(clean, prior, offsets, chains)
    out = clean.copy()
    out[:, CARTESIAN] = full[:, CARTESIAN]
    require(np.array_equal(out[:, CARTESIAN], full[:, CARTESIAN])
            and np.array_equal(out[:, REST], clean[:, REST])
            and np.isfinite(out).all(), "mismatched perturbation")
    return out


def examples(fit, seed, task, scales, teacher, ix, d):
    """Recompute D5 and linear guidance for each view of the same raw future."""
    import head10 as h
    from coords03 import geometry

    d = np.asarray(d, dtype=float)
    require(len(ix) == 1024 and task in COUNTS and d.shape == (1024, 6)
            and np.isfinite(d).all(), "controller population")
    current, phase, _ = _updates(ix, fit["sizes"], seed)
    require(np.all(current-1 >= np.repeat(ix,3)), "history crosses the start")
    rows = np.repeat(current, 2)
    phases = np.repeat(phase, 2)
    now = dict(x=fit["x"][rows].copy(), start=fit["start"][rows])
    now["x"][1::2] = matched(fit["x"][current], fit["x"][current-1],
                              history16.history(len(ix), seed), geometry())
    shift = now["x"][:,XYZ] - fit["x"][rows[:,None], XYZ]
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


class Pulse(OriginalPulse):
    """Apply causal position lag before the V1.5 disturbance in plant coordinates."""
    def __init__(self, plant, case, sign):
        require(case in CASES, "unregistered speed")
        super().__init__(plant, CASES[CASES.index(case)%3], sign)
        self.beta = (None, LAG, BETA)[CASES.index(case)//3]
        self.drive = np.empty_like(self.injection)

    def reset(self, q):
        super().reset(q)
        self.initial = self.plant.observe()[1].copy()
        self.previous = self.initial

    def step(self, xyz, rot):
        if self.beta is not None:
            xyz = self.previous + self.beta[self.tick]*(xyz-self.previous)
        self.drive[self.tick] = xyz
        self.previous = self.drive[self.tick]
        return super().step(xyz, rot)


def crossed(rollout, plant, policies, records, previous):
    """Copy 18 frozen branches per origin, run only nine lag and nine matched."""
    n = len(records)
    require(n > 0 and set(policies) == set(METHODS), "control branches")
    shape = (n, len(METHODS), len(CASES))
    reused = np.zeros(shape, bool)
    old_shape = (n, 3, 6)
    j_old = [METHODS.index(m) for m in history16.METHODS]
    k_old = [CASES.index(c) for c in history16.CASES]
    require(j_old == [0, 1, 2] and k_old == [0, 1, 2, 6, 7, 8], "V1.6 axes")
    reused[:, :3, k_old] = True
    arrays = dict(reused=reused,
                  sign=np.array([r["sign"] for r in records], dtype=np.int8),
                  real_rows=np.array([r["main"]["row"] for r in records], dtype=np.int64),
                  start_xyz=np.array([r["main"]["x"] for r in records], "f")[:, XYZ]
                  .astype(float).reshape(n, 2, 3))
    for name in ("sign", "real_rows", "start_xyz"):
        require(np.array_equal(arrays[name], previous[name]), "V1.6 origin drift "+name)
    d_goal = arrays["d_goal"] = previous["d_goal"].copy()
    require(d_goal.shape == (n,6) and np.isfinite(d_goal).all(), "V1.6 D inputs")
    fields = {"cmd": (30,2,3), "pos": (30,2,3), "drive": (30,2,3), "injection": (30,2,3),
              "qvel": (12,), "timer_ms": (4,), "ik": (), "caps": ()}
    for name, tail in fields.items():
        old = previous[name]
        dtype = np.int16 if name in ("ik", "caps") else np.float64
        require(old.shape == old_shape+tail and old.dtype == dtype
                and np.isfinite(old).all(), "V1.6 field "+name)
        arrays[name] = np.empty(shape+tail, dtype)
        arrays[name][:, :3, k_old] = old
    start_xyz, cmd, pos = arrays["start_xyz"], arrays["cmd"], arrays["pos"]
    require(np.all(arrays["qvel"][reused] == 0), "V1.6 initial speed")
    for i, row in enumerate(records):
        for j, k in np.argwhere(~reused[i]):
            policy = policies[METHODS[j]]
            mode = "guided" if j else "linear_goal"
            if j:
                require(policy.code == 0., "unexpected confidence input")
            # V1.0 is called with its internal perturbation disabled. The same
            # input adapter handles pulses and waves across response regimes.
            sim = Pulse(plant, CASES[k], row["sign"])
            obs, c, d, count, hits, ms = execute(rollout, sim, policy, row, None, mode, 0)
            require(sim.tick == 30, "plant clock")
            require(np.array_equal(d, d_goal[i]), "first D prediction changed")
            idx = i, j, k
            arrays["injection"][idx] = sim.injection
            # feedback09 subtracts the constant offset before plant.step.
            # Bring the applied drive back to the nominal command frame.
            offset = start_xyz[i] - sim.initial
            recorded = sim.drive + offset
            if sim.beta is None:
                require(np.max(np.abs(recorded-c)) < 1.e-12, "nominal coordinate mismatch")
                arrays["drive"][idx] = c
            else:
                prev = np.concatenate((start_xyz[i][None], recorded[:-1]))
                require(np.max(np.abs(recorded-prev-sim.beta[:,None,None]*(c-prev))) < 1.e-12,
                        "applied drive recurrence")
                arrays["drive"][idx] = recorded
            arrays["qvel"][idx] = sim.qvel
            pos[idx], cmd[idx] = obs, c
            arrays["ik"][idx], arrays["caps"][idx], arrays["timer_ms"][idx] = count, hits, ms
        require(np.all(cmd[i, :, :, :8] == cmd[i, 0, 0, :8]), "early command")
        require(np.all(pos[i, :, :, :8] == pos[i, 0, :, :8]), "early motion")
        for start in (0,3,6):
            sl = slice(start, start+3)
            require(np.all(arrays["qvel"][i,:,sl] == 0), "incorrect initial speed")
            require(np.all(pos[i,:,sl,:4] == pos[i,0,start,:4]), "early disturbance")
    require(all(np.isfinite(a).all() for a in arrays.values()), "nonfinite rollout")
    for name in fields:
        require(np.array_equal(arrays[name][:, :3, k_old], previous[name]), "reuse drift "+name)
    return arrays


def old_run(work):
    return work.parent/"sim16_stable_01"


def _load_heads(work, stem, seed):
    import torch
    from base10 import digest, read
    from train05 import fingerprint

    models = {}
    records = read(work/f"train_{stem}.json")["models"]
    previous = read(old_run(work)/f"train_{stem}.json")["models"]
    require(previous["kine"]["terminal"] == records["kine"]["terminal"], "kine reproduction")
    for key in METHODS[1:]:
        root, receipt = (old_run(work), previous) if key == "pair" else (work, records)
        p = root/f"{stem}_{key}.pt"
        require(p.resolve() == p and digest(p) == receipt[key]["file"], "changed controller file")
        m = make(seed)
        m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        require(fingerprint(m) == receipt[key]["terminal"], "changed controller weights")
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
        origin = old_run(work)/target.name
        require(origin.resolve() == origin, "linked V1.6 loop")
        with np.load(origin, allow_pickle=False) as prior:
            previous = dict(prior)
        require(np.array_equal(bp, previous["baseline_pos"]) and
                np.array_equal(bc, previous["baseline_cmd"]), "V1.6 baseline drift")
        arrays = crossed(rollout, plant, policies, [records[i] for i in ix], previous)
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
