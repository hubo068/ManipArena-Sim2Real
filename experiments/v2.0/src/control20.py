"""Neutral first packet and a common linear controller for nine goal sources.

Axes: origin, target/controller pair, phase and disturbance, then tick/arm/XYZ.
Only the first six V1.9 conditions enter this comparison.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from base11 import observed, save_npz
from control11 import V10_HASH, execute, first_origin, require
from control16 import XYZ
import control19 as prior19
from control19 import COUNTS, Pulse, selection

PREVIOUS = "sim19_value_01_verify"
SOURCES = ("A", "B", "C", "D", "E", "F", "A_state", "A_grid", "E_state")
METHODS = ("d_linear","d_kine","d_adaptive","d_fixed") + tuple(s+"_linear" for s in SOURCES)
CASES = prior19.CASES[:6]
BETA = prior19.BETA[:3]
require(prior19.METHODS==("linear_goal","kine","adaptive","fixed")
        and prior19.PERIODS[0]==15 and len(set(METHODS))==13, "control axes")


def endpoints(archive, records, ix):
    """No exemplars, labels, future states or scores enter the callback."""
    require(np.array_equal(archive["real_rows"], [r["main"]["row"] for r in records]),
            "endpoint origin mismatch")
    values = {}
    for source in ("d", *SOURCES):
        g = archive["real_"+source]
        require(g.shape==(len(records),6) and g.dtype.kind=="f" and np.isfinite(g).all(),
                "invalid target "+source)
        values[source] = g[ix].astype(float)
    return values


class Linear:
    """No feature scaler, learned proposal, or state from any other controller."""
    def __init__(self):
        self.timer, self.caps = [], 0
        self.first_step = None

    def __call__(self, x, start, phase, goal, mode):
        begin = time.perf_counter_ns()
        require(mode=="linear_goal" and phase==len(self.timer) and phase in range(4)
                and (goal is None)==(phase==0), "linear clock")
        packet = np.zeros(56, dtype=float)
        if phase:
            gap = (goal-x[XYZ]).reshape(2,3)/(4-phase)
            step = gap/np.maximum(1., np.linalg.norm(gap,axis=1,keepdims=True)/.05)
            amount = np.linalg.norm(step,axis=1).max()
            require(amount<=.050000001, "step limit")
            self.caps += int(amount>.049999)
            packet[14+np.asarray(XYZ)] = step.ravel()
            if phase==1:
                self.first_step = step.copy()
        self.timer.append((time.perf_counter_ns()-begin)*1.e-6)
        return packet


def neutral(row):
    # Hermite anchors blend XYZ history even for a zero forecast. Neutralize
    # only initial translation history on a copy; feedback after reset is live.
    x = np.array(row["main"]["x"],np.float32,copy=True)
    x[26+np.asarray(XYZ)] = 0.
    return dict(main=dict(x=x,start=row["main"]["start"]), sign=row["sign"])


def crossed(rollout, plant, records, previous, goals):
    """Copy 24 D branches and evaluate exactly 54 alternative branches per origin."""
    n = len(records)
    require(n > 0, "control branches")
    require(set(goals)=={"d", *SOURCES} and
            all(g.shape==(n,6) and np.isfinite(g).all() for g in goals.values()), "target inputs")
    shape = (n,len(METHODS),len(CASES))
    reused = np.zeros(shape,bool)
    reused[:,:4] = True
    gain = np.zeros(shape+(3,),float)
    old_gain = previous["gain"]
    fixed = old_gain[0,3,0,0]
    require(old_gain.shape==(n,4,18,3) and np.all(old_gain[:,0]==0) and
            np.all(old_gain[:,1]==1) and 0<fixed<1 and np.all(old_gain[:,3]==fixed) and
            previous["reused"].shape==(n,4,18) and np.isfinite(old_gain).all(), "V1.9 gains")
    gain[:,:4] = old_gain[:,:,:6]
    arrays = dict(reused=reused,gain=gain,
                  sign=np.array([r["sign"] for r in records],dtype=np.int8),
                  real_rows=np.array([r["main"]["row"] for r in records],dtype=np.int64),
                  start_xyz=np.array([r["main"]["x"] for r in records],"f")[:,XYZ]
                  .astype(float).reshape(n,2,3))
    for name in ("sign","real_rows","start_xyz"):
        require(np.array_equal(arrays[name],previous[name]), "V1.9 origin "+name)
    d_goal = arrays["d_goal"] = previous["d_goal"].copy()
    require(d_goal.shape==(n,6) and np.isfinite(d_goal).all(), "V1.9 D inputs")
    require(np.allclose(d_goal,goals["d"],atol=1.e-5,rtol=0), "single vs batch D")
    fields = {"cmd":(30,2,3), "pos":(30,2,3), "drive":(30,2,3), "injection":(30,2,3),
              "qvel":(12,), "timer_ms":(4,), "ik":(), "caps":()}
    for name, tail in fields.items():
        old = previous[name]
        dtype = np.int16 if name in ("ik","caps") else np.float64
        require(old.shape==(n,4,18)+tail and old.dtype==dtype and np.isfinite(old).all(),
                "V1.9 field "+name)
        arrays[name] = np.empty(shape+tail,dtype)
        arrays[name][:,:4] = old[:,:,:6]
    require(np.all(arrays["qvel"][reused]==0), "V1.9 initial speed")
    cmd, pos = arrays["cmd"],arrays["pos"]
    for i,row in enumerate(records):
        initial = neutral(row)
        first = np.empty((len(SOURCES),len(CASES),2,3))
        for j,k in np.argwhere(~reused[i]):
            source = SOURCES[j-4]
            policy = Linear()
            sim = Pulse(plant,CASES[k],row["sign"])
            obs,c,d,count,hits,ms = execute(rollout,sim,policy,initial,goals[source][i],
                                           "linear_goal",0)
            require(sim.tick==30 and np.array_equal(d,arrays["start_xyz"][i].ravel()),
                    "clock or neutral packet")
            first[j-4,k] = policy.first_step
            idx = i,j,k
            arrays["injection"][idx] = sim.injection
            arrays["drive"][idx] = sim.drive+(arrays["start_xyz"][i]-sim.initial)
            arrays["qvel"][idx] = sim.qvel
            pos[idx],cmd[idx] = obs,c
            arrays["ik"][idx],arrays["caps"][idx],arrays["timer_ms"][idx] = count,hits,ms
        require(np.allclose(cmd[i,4:,:,:8],arrays["start_xyz"][i],atol=1e-12,rtol=0)
                and np.all(cmd[i,4:,:,:8]==cmd[i,4,0,:8]), "initial hold")
        require(np.all(pos[i,4:,:,:8]==pos[i,4,:,:8]), "early motion")
        # At the 5-step knot, the shared interpolation blends half the
        # clipped proposal with the same pre-update history in every route.
        require(np.allclose(cmd[i,4:,:,14]-cmd[i,4,:,14], .5*(first-first[0]),
                            atol=1e-10,rtol=0), "first target handoff")
        require(np.all(pos[i,:,::2,:4]==pos[i,:,1::2,:4]), "early disturbance")
    for name in fields:
        require(np.array_equal(arrays[name][:,:4],previous[name][:,:,:6]), "V1.9 reuse "+name)
    require(np.array_equal(gain[:,:4],old_gain[:,:,:6]) and np.all(gain[:,4:]==0),
            "gain routing")
    drive = arrays["drive"]
    origin = np.broadcast_to(arrays["start_xyz"][:,None,None,None],drive[:,:,:,:1].shape)
    before = np.concatenate([origin,drive[:,:,:,:-1]],axis=3)
    error = drive-before-np.repeat(BETA,2,axis=0)[None,None,:,:,None,None]*(cmd-before)
    require(np.max(np.abs(error))<1e-12, "drive recurrence")
    require(all(np.isfinite(a).all() for a in arrays.values()) and
            np.all(arrays["qvel"]==0) and np.all((gain>=0)&(gain<=1)), "rollout values")
    return arrays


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
    ix,_ = selection(task,n)
    plant = Plant(geometry())
    # Historical baseline checks only. Neither the D model nor its scaler
    # reaches the separate nine-route replay.
    scales = scaler(cache(task, CFG["fit"], meta))
    teacher = prev.load(task, seed, "dq", old)
    original = Policy(task, scales, teacher, heads(task, seed))
    if not probe:
        path = work/f"goals_{stem}.npz"
        require(path.resolve() == path, "linked endpoint file")
        with np.load(path, allow_pickle=False) as f:
            goals = endpoints(f,records,ix)

    labels = [(case, method) for case, ms in CFG["cases"].items() for method in ms]
    with np.load(DATA/(stem+".npz"), allow_pickle=False) as f:
        archived = f["traces"].reshape(n, len(labels), 2, 30, 2, 3)
    # Always replay original origin zero, independently of the closed-loop subsample.
    bp, bc = first_origin(rollout, plant, original, records[0], labels, archived[0])
    if not probe:
        del original, teacher, scales
        origin = work.parent/PREVIOUS/target.name
        require(origin.resolve() == origin, "linked V1.9 loop")
        with np.load(origin, allow_pickle=False) as prior:
            previous = dict(prior)
        require(np.array_equal(bp, previous["baseline_pos"]) and
                np.array_equal(bc, previous["baseline_cmd"]), "V1.9 baseline drift")
        arrays = crossed(rollout, Plant(geometry()), [records[i] for i in ix], previous, goals)
        require(np.all(arrays["cmd"][:,:4,:,:8]==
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
