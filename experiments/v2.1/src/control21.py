"""Causal endpoint transfer on the V2.0 linear plant, phase zero only.

Axes are origin, source, clean/wave, then tick, arm and XYZ. Retain four
legacy routes as exact records and independently reproduce A at origin zero
of the selected cohort. No historical prediction is used by the new policy.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from base11 import SEEDS, observed, save_npz
from control11 import execute, require
from control20 import COUNTS, Linear, Pulse, XYZ, neutral, selection
import control20 as prior

PREVIOUS = "sim20_interface_01_verify"
NEW = tuple(f"{letter}{n}" for n in (6,12,24,48) for letter in "RACE")
OLD = ("A","B","C","E")
SOURCES = NEW + tuple("old"+letter for letter in OLD)
METHODS = SOURCES
COLUMNS = [prior.METHODS.index(letter+"_linear") for letter in OLD]
CASES = prior.CASES[:2]
require(COLUMNS==[4,5,6,8] and CASES==("p15_0","p15_0_wave") and len(set(METHODS))==20,
        "registered control grid")
FIELDS = {"cmd":(30,2,3), "pos":(30,2,3), "drive":(30,2,3), "injection":(30,2,3),
          "qvel":(12,), "timer_ms":(4,), "ik":(), "caps":(), "gain":(3,)}


def endpoints(archive, records, ix, names):
    """Select predictions by observed row identity, without reading evaluation labels."""
    require(np.array_equal(archive["real_rows"],[r["main"]["row"] for r in records]),
            "endpoint origin mismatch")
    goals = {}
    for key in names:
        x = archive["real_"+key]
        require(x.shape==(len(records),6) and x.dtype.kind=="f" and np.isfinite(x).all(),
                "invalid endpoint "+key)
        goals[key] = x[ix].astype(float)
    return goals


class TracedLinear(Linear):
    """Record live half-step feedback before the first target enters the controller."""
    def __call__(self, x, start, phase, goal, mode):
        if phase==1:
            self.first_xyz = x[XYZ].astype(float).reshape(2,3)
        return super().__call__(x,start,phase,goal,mode)


def trial(rollout, plant, row, goal, case):
    policy = TracedLinear()
    sim = Pulse(plant,case,row["sign"])
    pos,cmd,origin,ik,caps,timer = execute(rollout,sim,policy,neutral(row),goal,"linear_goal",0)
    xyz = np.asarray(row["main"]["x"],"f")[XYZ].astype(float).reshape(2,3)
    require(sim.tick==30 and np.array_equal(origin,xyz.ravel()), "clock or neutral packet")
    fields = dict(pos=pos,cmd=cmd,ik=ik,caps=caps,timer_ms=timer,qvel=sim.qvel,
                  drive=sim.drive+(xyz-sim.initial),injection=sim.injection,gain=np.zeros(3))
    return fields,policy.first_xyz


def baseline(rollout, plant, row, previous, goal):
    """Two deterministic replays. Wall-clock times are retained from the archive."""
    require(row["sign"]==previous["sign"][0] and row["main"]["row"]==previous["real_rows"][0],
            "probe origin")
    runs = []
    for k,case in enumerate(CASES):
        fields,_ = trial(rollout,plant,row,goal,case)
        for name,value in fields.items():
            if name!="timer_ms":
                require(np.array_equal(value,previous[name][0,COLUMNS[0],k]),"A replay "+name)
        runs.append(fields)
    return {"baseline_"+key:np.stack([f[key] for f in runs]) for key in ("pos","cmd")}


def crossed(rollout, plant, records, previous, goals):
    n = len(records)
    require(n>0 and set(goals)==set(SOURCES) and all(g.shape==(n,6) and np.isfinite(g).all()
            for g in goals.values()),"control target grid")
    shape = (n,len(SOURCES),len(CASES))
    reused = np.zeros(shape,bool)
    reused[:,len(NEW):] = True
    start = np.array([r["main"]["x"] for r in records],"f")[:,XYZ].astype(float).reshape(n,2,3)
    result = dict(sign=np.array([r["sign"] for r in records],np.int8),
                  real_rows=np.array([r["main"]["row"] for r in records],np.int64),
                  start_xyz=start,first_xyz=np.empty((n,2,2,3)),reused=reused)
    for key in ("sign","real_rows","start_xyz"):
        require(np.array_equal(result[key],previous[key]),"V2.0 origin "+key)
    # Carry provenance only. No D target enters the feedback or endpoint predictor.
    result["d_goal"] = previous["d_goal"].copy()
    require(result["d_goal"].shape==(n,6) and previous["reused"].shape==(n,13,6)
            and not previous["reused"][:,COLUMNS,:2].any(),"V2.0 source identity")
    for key,tail in FIELDS.items():
        old = previous[key]
        dtype = np.int16 if key in ("ik","caps") else np.float64
        require(old.shape==(n,13,6)+tail and old.dtype==dtype,"V2.0 field "+key)
        result[key] = np.empty(shape+tail,dtype)
        result[key][:,len(NEW):] = old[:,COLUMNS,:2]
    for i,row in enumerate(records):
        for j,source in enumerate(NEW):
            for k,case in enumerate(CASES):
                fields,observed_xyz = trial(rollout,plant,row,goals[source][i],case)
                for key,field in fields.items():
                    result[key][i,j,k] = field
                if j==0:
                    result["first_xyz"][i,k] = observed_xyz
                require(np.array_equal(result["first_xyz"][i,k],observed_xyz),"initial feedback")
    require(all(np.isfinite(a).all() for a in result.values()) and not result["gain"].any()
            and not result["qvel"].any(),"invalid response")
    pos,cmd = result["pos"],result["cmd"]
    require(np.allclose(cmd[:,:,:,:8],start[:,None,None,None],atol=1e-12,rtol=0)
            and np.all(pos[:,:,:,:8]==pos[:,:1,:,:8])
            and np.all(pos[:,:,0,:4]==pos[:,:,1,:4]),"different initial packets")
    # Half-step history contributions cancel at the second packet's five-step knot.
    # Compare even saturated trajectories using the same per-arm physical limit.
    targets = np.stack([goals[s] for s in SOURCES],axis=1).reshape(n,len(SOURCES),1,2,3)
    step = (targets-result["first_xyz"][:,None])/3
    step /= np.maximum(1.,np.linalg.norm(step,axis=-1,keepdims=True)/.05)
    require(np.allclose(cmd[:,:,:,14]-cmd[:,:1,:,14],.5*(step-step[:,:1]),atol=1e-10,rtol=0),
            "target handoff")
    drive = result["drive"]
    origin = np.broadcast_to(start[:,None,None,None],drive[:,:,:,:1].shape)
    before = np.concatenate([origin,drive[:,:,:,:-1]],axis=3)
    require(np.max(np.abs(drive-before-prior.BETA[0,:,None,None]*(cmd-before)))<1e-12,
            "drive recurrence")
    return result


def main(work,task,seed,probe=False):
    import mujoco
    from control10 import rollout
    from coords03 import geometry
    from plant09 import Plant
    from train05 import setup

    require(mujoco.__version__=="3.2.7" and task in COUNTS and seed in SEEDS,"unregistered replay")
    require(not probe or (task,seed)==("blocks",261270),"probe scope")
    setup()
    stem = f"{task}_{seed}.npz"
    target = work/("loop_"+stem)
    require(probe or (not target.exists() and target.resolve()==target),"existing output")
    records = observed(task)
    require(all(r["index"]==i for i,r in enumerate(records)),"origin order")
    ix,_ = selection(task,len(records))
    rows = [records[i] for i in ix]
    previous = work.parent/PREVIOUS
    prior_goal,prior_loop = previous/("goals_"+stem),previous/target.name
    require(all(p.resolve()==p for p in (prior_goal,prior_loop)),"indirect archive")
    with np.load(prior_goal,allow_pickle=False) as f:
        historical = endpoints(f,records,ix,OLD)
    with np.load(prior_loop,allow_pickle=False) as f:
        archive = dict(f)
    replay = baseline(rollout,Plant(geometry()),rows[0],archive,historical["A"][0])
    if not probe:
        path = work/("goals_"+stem)
        require(path.resolve()==path,"indirect endpoints")
        with np.load(path,allow_pickle=False) as f:
            goals = endpoints(f,records,ix,NEW)
            for key,value in historical.items():
                name = "old"+key
                if "real_"+name in f:
                    require(np.array_equal(f["real_"+name][ix],value),"historical target "+name)
                goals[name] = value
        arrays = crossed(rollout,Plant(geometry()),rows,archive,goals)
        save_npz(target,**arrays,**replay)
    print(json.dumps(dict(task=task,seed=seed,probe=probe,baseline_matches=2,
                          new_branches=0 if probe else len(ix)*32)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("task")
    p.add_argument("seed",type=int)
    p.add_argument("--probe",action="store_true")
    args = p.parse_args()
    main(args.work.resolve(),args.task,args.seed,args.probe)
