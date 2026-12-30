"""Joint-space augmentation and continuous variation of the applied XYZ command."""
import argparse
import json
from pathlib import Path

import numpy as np

from base11 import midpoint, observed, save_npz
from control11 import CASES as V10_CASES, V10_HASH, execute, first_origin, require
from control13 import COUNTS, Residual, _linear, _updates, make
from control15 import Pulse as OriginalPulse

METHODS = ("linear_goal", "pair", "kine")
CASES = ("clean", "y20", "wave", "slew", "slew_y20", "slew_wave")
XYZ = np.array([0, 1, 2, 7, 8, 9])
BETA = .65 + .30*np.sin(2*np.pi*np.arange(1,31)/15)


def history(n, seed):
    """Return angular offsets at three causal updates and 50 ms earlier."""
    rng = np.random.default_rng([seed, 16])
    amplitude = rng.normal(0., .028, (n, 12))
    phi = rng.uniform(0., 2*np.pi, (n, 1))

    def offsets(t):
        wave = np.sin(2*np.pi*t[None, :]/.8 + phi)
        return (amplitude[:, None]*wave[:, :, None]).reshape(-1, 12)

    t = np.array([.25, .50, .75])
    return offsets(t), offsets(t-.05)


def augment(x, prior, offsets, chains):
    """Use the clean update as the common local registration for both instants.

    The simulated cache has already applied its one-frame joint lag. Keep
    the measured jaws, and change neither calibration nor the raw cache.
    """
    from coords03 import fk, SIDES
    from scipy.spatial.transform import Rotation

    require(x.ndim == 2 and x.shape[1] == 52 and prior.shape == x.shape
            and all(z.shape == (len(x),12) for z in offsets), "history axes")
    q = x[:,14:26].astype(float)
    current, previous = [(obs[:,14:26] + shift).astype("f").astype(float)
                         for obs, shift in zip((x, prior), offsets, strict=True)]
    out = x.copy()
    out[:,14:26] = current
    out[:,40:52] = (current-previous+np.pi) % (2*np.pi)-np.pi
    for arm,side in enumerate(SIDES):
        k = 7*arm
        angles = slice(6*arm, 6*arm+6)
        transforms = fk(chains[side+"_arm"], np.concatenate(
            [a[:,angles] for a in (q, current, previous)]))
        anchor, now, past = np.split(transforms, 3)
        clean = Rotation.from_euler("xyz", x[:,k+3:k+6]).as_matrix()
        ref = anchor[:,:3,:3].transpose(0,2,1) @ clean
        position = x[:,k:k+3] + (now[:,:3,3] - anchor[:,:3,3])
        rotation = now[:,:3,:3] @ ref
        prior_rotation = past[:,:3,:3] @ ref
        out[:,k:k+3] = position
        out[:,k+3:k+6] = Rotation.from_matrix(rotation).as_euler("xyz")
        out[:,k+26:k+29] = now[:,:3,3] - past[:,:3,3]
        delta = rotation @ prior_rotation.transpose(0,2,1)
        out[:,k+29:k+32] = Rotation.from_matrix(delta).as_rotvec()
        # Reconstruct the perturbed history from the exact float32 slots
        # used for prediction. Compare in SO(3), including near Euler wraps.
        decoded = Rotation.from_euler("xyz", out[:,k+3:k+6]).as_matrix()
        change = Rotation.from_rotvec(out[:,k+29:k+32]).as_matrix()
        require(np.max(np.abs(decoded-rotation)) < 2.e-6
                and np.max(np.abs(change @ prior_rotation - decoded)) < 2.e-6
                and np.max(np.abs(out[:,k:k+3] - out[:,k+26:k+29]
                                  - (x[:,k:k+3] + past[:,:3,3] - anchor[:,:3,3]))) < 2.e-6,
                "inconsistent pose or motion")
    require(np.isfinite(out).all() and np.all(np.abs(
        (current - out[:,40:52] - previous + np.pi) % (2*np.pi) - np.pi) < 1.e-6),
        "joint history mismatch")
    return out


def examples(fit, seed, task, scales, teacher, ix, d):
    """Keep the V1.5 clean rows. Only the companion observation is changed."""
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
    now["x"][1::2] = augment(fit["x"][current], fit["x"][current-1],
                              history(len(ix), seed), geometry())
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
        self.slew = case.startswith("slew")
        self.drive = np.empty_like(self.injection)

    def reset(self, q):
        super().reset(q)
        self.initial = self.plant.observe()[1].copy()
        self.previous = self.initial

    def step(self, xyz, rot):
        if self.slew:
            xyz = self.previous + BETA[self.tick]*(xyz-self.previous)
        self.drive[self.tick] = xyz
        self.previous = self.drive[self.tick]
        return super().step(xyz, rot)


def crossed(rollout, plant, policies, records):
    """Run all controllers on the same initial observation and signed pulses."""
    n = len(records)
    require(n > 0 and set(policies) == set(METHODS), "control branches")
    shape = (n, len(METHODS), len(CASES))
    pos = np.empty((*shape, 30, 2, 3))
    cmd = np.empty_like(pos)
    injection = np.empty_like(pos)
    drive = np.empty_like(pos)
    start_xyz = np.empty((n, 2, 3))
    qvel = np.empty((*shape,12))
    ik = np.empty(shape, np.int16)
    caps = np.empty_like(ik)
    times = np.empty((*shape, 4))
    d_goal = np.empty((n, 6))
    for i, row in enumerate(records):
        start_xyz[i] = np.asarray(row["main"]["x"],"f")[XYZ].reshape(2,3)
        for j, k in np.ndindex(*shape[1:]):
            policy = policies[METHODS[j]]
            mode = "guided" if j else "linear_goal"
            if j:
                require(policy.code == 0., "unexpected confidence input")
            # V1.0 is called with its internal perturbation disabled. The same
            # input adapter handles pulses and waves at both response regimes.
            sim = Pulse(plant, CASES[k], row["sign"])
            obs, c, d, count, hits, ms = execute(rollout, sim, policy, row, None, mode, 0)
            require(sim.tick == 30, "plant clock")
            if (j, k) == (0, 0):
                d_goal[i] = d
            require(np.array_equal(d, d_goal[i]), "first D prediction changed")
            idx = i, j, k
            injection[idx] = sim.injection
            # feedback09 subtracts the constant offset before plant.step.
            # Bring the applied drive back to the nominal command frame.
            offset = start_xyz[i] - sim.initial
            recorded = sim.drive + offset
            if not sim.slew:
                require(np.max(np.abs(recorded-c)) < 1.e-12, "nominal coordinate mismatch")
                drive[idx] = c
            else:
                prev = np.concatenate((start_xyz[i][None], recorded[:-1]))
                require(np.max(np.abs(recorded-prev-BETA[:,None,None]*(c-prev))) < 1.e-12,
                        "applied drive recurrence")
                drive[idx] = recorded
            qvel[idx] = sim.qvel
            pos[idx], cmd[idx], ik[idx], caps[idx], times[idx] = obs, c, count, hits, ms
        require(np.all(cmd[i, :, :, :8] == cmd[i, 0, 0, :8]), "early command")
        require(np.all(pos[i, :, :, :8] == pos[i, 0, :, :8]), "early motion")
        for start in (0,3):
            sl = slice(start, start+3)
            require(np.all(qvel[i,:,sl] == 0), "incorrect initial speed")
            require(np.all(pos[i,:,sl,:4] == pos[i,0,start,:4]), "early disturbance")
    require(all(np.isfinite(a).all() for a in (pos, cmd, times, d_goal, injection)), "nonfinite rollout")
    return dict(pos=pos, cmd=cmd, drive=drive, start_xyz=start_xyz, injection=injection, qvel=qvel,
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
        old_run = work.parent/"sim15_direction_01"
        with np.load(old_run/target.name, allow_pickle=False) as prior:
            for key in ("d_goal", "real_rows", "sign"):
                require(np.array_equal(arrays[key], prior[key]), "V1.5 origin drift "+key)
            for key in ("pos","cmd"):
                require(np.array_equal(arrays[key][:,:2,:3], prior[key][:,:2,:3]),
                        "V1.5 linear or paired baseline drift "+key)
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
