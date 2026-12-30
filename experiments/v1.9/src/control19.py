"""Frozen D and K with open or feedback gain under three drive periods.

Axes: origin, controller, (period, phase, clean/wave), then time/arm/xyz.
The 15-tick L, K and adaptive trials are carried over without re-execution.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from base11 import midpoint, observed, save_npz
from control11 import V10_HASH, execute, first_origin, require
from control13 import Residual, make
from control16 import XYZ
import control18 as prior18

COUNTS = dict(blocks=11, fruit=18, buttons=15)
METHODS = ("linear_goal", "kine", "adaptive", "fixed")
PERIODS = (15, 10, 30)
CASES = tuple(f"p{period}_{angle}{suffix}" for period in PERIODS
              for angle in (0, 120, 240) for suffix in ("", "_wave"))
BETA = np.stack([.65+.30*np.sin(2*np.pi*np.arange(1,31)/period+phi)
                 for period in PERIODS for phi in prior18.PHASES])
require(np.array_equal(BETA[:3],prior18.BETA) and np.allclose(BETA.mean(1), .65)
        and METHODS[:3]==prior18.METHODS[:3], "historical response or method drift")
PREVIOUS = "sim18_semantic_01_verify"


class Fixed:
    """One scalar from simulation fit rows, shared across all starts and updates."""
    key = "fixed"

    def __init__(self, head, value):
        require(type(value) is float and 0. < value < 1., "fixed gain")
        self.k, self.value, self.gains = head, value, []

    def __call__(self, x):
        require(x.shape == (1,68) and not x[:,14:26].any(), "altered K input")
        self.gains.append(self.value)
        return self.k(x)*self.value


class Pulse(prior18.Pulse):
    def __init__(self, plant, case, sign):
        require(case in CASES, "unregistered period")
        index = CASES.index(case)
        super().__init__(plant, prior18.CASES[index%6], sign)
        self.beta = BETA[index//2]


def selection(task, n):
    require(task in COUNTS, "task")
    previous, _ = prior18.selection(task, n)
    sub = midpoint(len(previous), COUNTS[task])
    return previous[sub], sub


def crossed(rollout, plant, policies, records, previous):
    """Reuse exactly 18 and simulate exactly 54 branches per registered origin."""
    n = len(records)
    require(n > 0 and set(policies) == set(METHODS), "control branches")
    shape = (n,len(METHODS),len(CASES))
    reused = np.zeros(shape,bool)
    reused[:,:3,:6] = True
    gain = np.zeros(shape+(3,),float)
    gain[:,1] = 1.
    old_gain = previous["gain"]
    require(old_gain.shape == (n,6,6,3) and np.all(old_gain[:,0]==0)
            and np.all(old_gain[:,1]==1) and np.isfinite(old_gain).all()
            and previous["reused"].shape==(n,6,6), "V1.8 axes or gain")
    gain[:,:3,:6] = old_gain[:,:3]
    arrays = dict(reused=reused,gain=gain,
                  sign=np.array([r["sign"] for r in records],dtype=np.int8),
                  real_rows=np.array([r["main"]["row"] for r in records],dtype=np.int64),
                  start_xyz=np.array([r["main"]["x"] for r in records],"f")[:,XYZ]
                  .astype(float).reshape(n,2,3))
    for name in ("sign","real_rows","start_xyz"):
        require(np.array_equal(arrays[name],previous[name]), "V1.8 origin "+name)
    d_goal = arrays["d_goal"] = previous["d_goal"].copy()
    require(d_goal.shape==(n,6) and np.isfinite(d_goal).all(), "V1.8 D inputs")
    fields = {"cmd":(30,2,3), "pos":(30,2,3), "drive":(30,2,3), "injection":(30,2,3),
              "qvel":(12,), "timer_ms":(4,), "ik":(), "caps":()}
    for name, tail in fields.items():
        old = previous[name]
        dtype = np.int16 if name in ("ik","caps") else np.float64
        require(old.shape==(n,6,6)+tail and old.dtype==dtype and np.isfinite(old).all(),
                "V1.8 field "+name)
        arrays[name] = np.empty(shape+tail,dtype)
        arrays[name][:,:3,:6] = old[:,:3]
    require(np.all(arrays["qvel"][reused]==0), "V1.8 initial speed")
    cmd, pos = arrays["cmd"],arrays["pos"]
    for i,row in enumerate(records):
        for j,k in np.argwhere(~reused[i]):
            policy = policies[METHODS[j]]
            if j:
                require(policy.code==0., "unexpected confidence input")
            if j>=2:
                require(policy.head.key==METHODS[j], "gate misrouting")
                policy.head.gains.clear()
            mode = "guided" if j else "linear_goal"
            sim = Pulse(plant,CASES[k],row["sign"])
            obs,c,d,count,hits,ms = execute(rollout,sim,policy,row,None,mode,0)
            require(sim.tick==30 and np.array_equal(d,d_goal[i]), "clock or first D prediction")
            idx = i,j,k
            if j>=2:
                require(len(policy.head.gains)==3, "missing gain")
                gain[idx] = policy.head.gains
            arrays["injection"][idx] = sim.injection
            arrays["drive"][idx] = sim.drive+(arrays["start_xyz"][i]-sim.initial)
            arrays["qvel"][idx] = sim.qvel
            pos[idx],cmd[idx] = obs,c
            arrays["ik"][idx],arrays["caps"][idx],arrays["timer_ms"][idx] = count,hits,ms
        require(np.all(cmd[i,:,:,:8]==cmd[i,0,0,:8]), "early command")
        require(np.all(pos[i,:,:,:8]==pos[i,0,:,:8]), "early motion")
        require(np.all(pos[i,:,::2,:4]==pos[i,:,1::2,:4]), "early disturbance")
    for name in fields:
        require(np.array_equal(arrays[name][:,:3,:6],previous[name][:,:3]), "V1.8 reuse "+name)
    require(np.array_equal(gain[:,:3,:6],old_gain[:,:3]) and
            np.all(gain[:,3]==policies["fixed"].head.value), "fixed gain or V1.8 gain drift")
    drive = arrays["drive"]
    origin = np.broadcast_to(arrays["start_xyz"][:,None,None,None],drive[:,:,:,:1].shape)
    before = np.concatenate([origin,drive[:,:,:,:-1]],axis=3)
    error = drive-before-np.repeat(BETA,2,axis=0)[None,None,:,:,None,None]*(cmd-before)
    require(np.max(np.abs(error))<1e-12, "drive recurrence")
    require(all(np.isfinite(a).all() for a in arrays.values()) and
            np.all(arrays["qvel"]==0) and np.all((gain>=0)&(gain<=1)), "rollout values")
    return arrays


def _policies(work, stem, task, seed, scales, teacher, original):
    import torch
    from base10 import digest, read
    from train05 import fingerprint

    def load(root, key, factory):
        record = read(root/f"train_{stem}.json")["models"][key]
        p = root/f"{stem}_{key}.pt"
        require(p.resolve()==p and digest(p)==record["file"], "controller file")
        m = factory(seed)
        m.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
        require(fingerprint(m)==record["terminal"], "controller parameters")
        return m.eval().requires_grad_(False)

    kine = load(work.parent/"sim16_stable_01","kine",make)
    prior = work.parent/PREVIOUS
    record = read(prior/f"train_{stem}.json")
    require(record["kine"]==fingerprint(kine), "V1.8 K mismatch")
    net = load(prior,"adaptive",prior18.gate)
    adaptive = prior18.Gated(kine,net,"adaptive",scales)
    current = read(work/f"train_{stem}.json")
    require(current["task"]==task and current["seed"]==seed, "gain source")
    fixed = Fixed(kine,current["fixed"])
    return dict(linear_goal=original, kine=Residual(task,scales,teacher,kine),
                adaptive=prior18.Adaptive(task,scales,teacher,adaptive),
                fixed=Residual(task,scales,teacher,fixed))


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
    ix,sub = selection(task,n)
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
        policies = _policies(work,stem,task,seed,scales,teacher,original)

    labels = [(case, method) for case, ms in CFG["cases"].items() for method in ms]
    with np.load(DATA/(stem+".npz"), allow_pickle=False) as f:
        archived = f["traces"].reshape(n, len(labels), 2, 30, 2, 3)
    # Always replay original origin zero, independently of the closed-loop subsample.
    bp, bc = first_origin(rollout, plant, original, records[0], labels, archived[0])
    if not probe:
        origin = work.parent/PREVIOUS/target.name
        require(origin.resolve() == origin, "linked V1.8 loop")
        with np.load(origin, allow_pickle=False) as prior:
            previous = dict(prior)
        require(np.array_equal(bp, previous["baseline_pos"]) and
                np.array_equal(bc, previous["baseline_cmd"]), "V1.8 baseline drift")
        subset = {k:v[sub] for k,v in previous.items() if not k.startswith("baseline_")}
        arrays = crossed(rollout, plant, policies, [records[i] for i in ix], subset)
        require(np.allclose(arrays["d_goal"], selected, atol=1.e-5, rtol=0),
                "single vs batch D")
        require(np.all(arrays["cmd"][:,:,:,:8]==
                       archived[ix,None,None,labels.index(("clean","linear_goal")),1,:8]),
                "V1.0 first command")
        save_npz(target, **arrays, baseline_pos=bp, baseline_cmd=bc)
    print(json.dumps(dict(task=task, seed=seed, probe=probe, baseline_matches=4,
                          new_branches=0 if probe else len(ix)*54)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("task")
    p.add_argument("seed", type=int)
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    main(args.work.resolve(), args.task, args.seed, args.probe)
