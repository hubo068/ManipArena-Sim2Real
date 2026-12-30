"""Causal scalar gate on a frozen residual, crossed with three response phases."""
import argparse
import json
from pathlib import Path

import numpy as np

from base11 import midpoint, observed, save_npz
from control11 import V10_HASH, execute, first_origin, require
from control13 import COUNTS as OLD_COUNTS, Residual, _updates, make
import control16
import control17

COUNTS = dict(blocks=18, fruit=31, buttons=26)
METHODS = ("linear_goal", "kine", "adaptive", "no_pose", "no_joint", "no_history")
CASES = ("slew", "slew_wave", "p120", "p120_wave", "p240", "p240_wave")
PHASES = (0., 2*np.pi/3, 4*np.pi/3)
BETA = np.stack([.65+.30*np.sin(2*np.pi*np.arange(1,31)/15+phi) for phi in PHASES])
require(np.array_equal(BETA[0],control16.BETA) and np.allclose(BETA.mean(1), .65),
        "historical response or phase drift")


def gate(seed):
    import torch
    from torch import nn
    torch.manual_seed(int(seed))
    return nn.Sequential(nn.Linear(68,32), nn.SiLU(), nn.Linear(32,1))


def mask(x, key):
    """Mask only direct inputs to the scalar gate. No changes to the D/K path."""
    require(x.shape[-1] == 68 and key in METHODS[2:], "gate slots")
    out = x.clone()
    if key == "no_pose":
        out[...,3:6] = 0.
        out[...,10:13] = 0.
    elif key == "no_joint":
        out[...,14:26] = 0.
    elif key == "no_history":
        out[...,26:52] = 0.
    return out


def joint_features(q, scales):
    """The dq design normally zeros these 12 absolute angles. Restore for gate only."""
    mean, sd = (scales[k][14:26] for k in ("xm","xs"))
    require(q.shape[-1] == 12 and sd.shape == mean.shape == (12,) and
            np.isfinite(sd).all() and np.all(sd >= np.float32(.01)), "joint scales")
    norm = (q.astype("f")-mean)/sd
    require(np.isfinite(norm).all(), "joint features")
    return norm.astype("f")


def examples(fit, seed, task, scales, teacher, ix, d):
    """Same K examples plus the current absolute joint observation for the gate."""
    x, y, linear = control16.examples(fit,seed,task,scales,teacher,ix,d)
    current, _, _ = _updates(ix,fit["sizes"],seed)
    q = fit["x"][current,14:26]
    offsets, _ = control16.history(len(ix),seed)
    paired = np.stack((q, (q+offsets).astype("f")),axis=1)
    require(not x[...,14:26].any(), "absolute joints entered frozen D/K")
    x[...,14:26] = joint_features(paired,scales)
    require(np.all(np.ptp(x[:,0,14:26],axis=0)>0) and
            not np.array_equal(x[:,0,14:26],x[:,1,14:26]), "inactive joint slots")
    return x, y, linear


class Gated:
    """Called by the existing Residual under inference mode and before its cap."""
    def __init__(self, k, net, key, scales):
        require(key in METHODS[2:], "gate name")
        self.k, self.net, self.key, self.scales = k,net,key,scales
        self.gains = []
        self.q = None

    def __call__(self, x):
        import torch
        require(self.q is not None and x.shape == (1,68) and not x[:,14:26].any(),
                "missing causal joint feedback or altered K design")
        design = x.clone()
        design[0,14:26] = torch.from_numpy(joint_features(self.q,self.scales))
        self.q = None
        gain = torch.sigmoid(self.net(mask(design,self.key)))
        require(gain.shape == (1,1) and 0 <= gain.item() <= 1, "invalid gate")
        self.gains.append(gain.item())
        return self.k(x)*gain


class Adaptive(Residual):
    def __call__(self, x, start, phase, goal, mode):
        require(len(self.head.gains) == max(0,phase-1) and self.head.q is None, "gate clock")
        if phase:
            self.head.q = x[14:26].copy()
        result = super().__call__(x,start,phase,goal,mode)
        require(len(self.head.gains) == phase and self.head.q is None, "gate callback")
        return result


class Pulse(control17.Pulse):
    def __init__(self, plant, case, sign):
        require(case in CASES, "phase case")
        index = CASES.index(case)
        super().__init__(plant, CASES[index%2], sign)
        self.beta = BETA[index//2]


def selection(task,n):
    require(task in COUNTS, "task")
    sub = midpoint(OLD_COUNTS[task], COUNTS[task])
    return midpoint(n, OLD_COUNTS[task])[sub],sub


def crossed(rollout, plant, policies, records, previous):
    """Input archive already sliced to the registered V1.8 origins."""
    n = len(records)
    require(n > 0 and set(policies) == set(METHODS), "control branches")
    shape = (n,len(METHODS),len(CASES))
    reused = np.zeros(shape,bool)
    reused[:,:2,:2] = True
    gain = np.zeros(shape+(3,),float)
    gain[:,1] = 1.
    src = np.ix_(np.arange(n),[0,2],[6,8])
    require(tuple(control17.METHODS[j] for j in (0,2))==METHODS[:2] and
            tuple(control17.CASES[k] for k in (6,8))==CASES[:2] and
            previous["reused"].shape==(n,4,9) and previous["reused"][src].all(), "V1.7 axes")
    arrays = dict(reused=reused,gain=gain,
                  sign=np.array([r["sign"] for r in records],dtype=np.int8),
                  real_rows=np.array([r["main"]["row"] for r in records],dtype=np.int64),
                  start_xyz=np.array([r["main"]["x"] for r in records],"f")[:,control16.XYZ]
                  .astype(float).reshape(n,2,3))
    for name in ("sign","real_rows","start_xyz"):
        require(np.array_equal(arrays[name],previous[name]), "V1.7 origin "+name)
    d_goal = arrays["d_goal"] = previous["d_goal"].copy()
    require(d_goal.shape==(n,6) and np.isfinite(d_goal).all(), "V1.7 D inputs")
    fields = {"cmd":(30,2,3), "pos":(30,2,3), "drive":(30,2,3), "injection":(30,2,3),
              "qvel":(12,), "timer_ms":(4,), "ik":(), "caps":()}
    for name, tail in fields.items():
        old = previous[name]
        dtype = np.int16 if name in ("ik","caps") else np.float64
        require(old.shape==(n,4,9)+tail and old.dtype==dtype and np.isfinite(old).all(),
                "V1.7 field "+name)
        arrays[name] = np.empty(shape+tail,dtype)
        arrays[name][:,:2,:2] = old[src]
    require(np.all(arrays["qvel"][reused]==0), "V1.7 initial speed")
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
        require(np.array_equal(arrays[name][:,:2,:2],previous[name][src]), "V1.7 reuse "+name)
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
    prior = read(work.parent/"sim17_matched_01"/f"train_{stem}.json")["models"]["kine"]
    require(fingerprint(kine)==prior["terminal"], "frozen K mismatch")
    policies = dict(linear_goal=original,kine=Residual(task,scales,teacher,kine))
    for key in METHODS[2:]:
        head = Gated(kine,load(work,key,gate),key,scales)
        policies[key] = Adaptive(task,scales,teacher,head)
    return policies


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
        origin = work.parent/"sim17_matched_01"/target.name
        require(origin.resolve() == origin, "linked V1.7 loop")
        with np.load(origin, allow_pickle=False) as prior:
            previous = dict(prior)
        require(np.array_equal(bp, previous["baseline_pos"]) and
                np.array_equal(bc, previous["baseline_cmd"]), "V1.7 baseline drift")
        subset = {k:v[sub] for k,v in previous.items() if not k.startswith("baseline_")}
        arrays = crossed(rollout, plant, policies, [records[i] for i in ix], subset)
        require(np.allclose(arrays["d_goal"], selected, atol=1.e-5, rtol=0),
                "single vs batch D")
        require(np.all(arrays["cmd"][:,:,:,:8]==
                       archived[ix,None,None,labels.index(("clean","linear_goal")),1,:8]),
                "V1.0 first command")
        save_npz(target, **arrays, baseline_pos=bp, baseline_cmd=bc)
    print(json.dumps(dict(task=task, seed=seed, probe=probe, baseline_matches=4,
                          new_branches=0 if probe else len(ix)*32)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("task")
    p.add_argument("seed", type=int)
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    main(args.work.resolve(), args.task, args.seed, args.probe)
