"""Zero-update integration and regression on authenticated fit and internal-check inputs."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from data22 import read, sha, episode, record, CFG, TASKS, FOLDS, SEEDS, S, require
from images22 import OLD
from fit22 import setup, Heads, features, bridge21


def baseline():
    import train21 as v
    meta,_ = v.upstream()
    state = read(OLD/"state.json")
    count = 0
    for t in TASKS:
        _,obs = v.observation(OLD,t,"real_check",v.cache(t,"real_check",meta))
        x = torch.from_numpy(obs.design("object"))
        for seed in SEEDS:
            k = f"{t}_{seed}"
            bound = state["completed"]["train_"+k]["outputs"]
            data = OLD/f"train_{k}.json"
            pred = OLD/f"goals_{k}.npz"
            require(bound[str(pred)]==sha(pred) and bound[str(data)]==sha(data),"prior outputs")
            with np.load(pred,allow_pickle=False) as z:
                for kind in ("A12","R12","E12"):
                    model = v.restore(OLD/f"{k}_{kind}.pt",seed,read(data)["models"][kind])
                    value = v.goal(obs.robot[:,v.XYZ].astype(float),model(x).numpy())
                    require(np.array_equal(value,z["real_"+kind]),"prior prediction mismatch")
                    count += len(value)
    require(count==6468,"prior real comparison")
    return count


def integration(rows):
    import probe211 as upstream
    import native22
    high,low = setup()
    # Regression independent of the optimizer, in a separate interpreter stage.
    native = native22.measure()
    upstream.sources()
    initial = upstream.gradients(upstream.main_sample())
    native["min_effect"] = min(min(v["effects"]) for v in initial)
    native["min_gradient"] = min(min(v["gradients"]) for v in initial)
    require(native["min_effect"]>1e-10 and native["min_gradient"]>1e-10,"prior causal probe")
    torch.manual_seed(SEEDS[0])
    net = Heads(high).eval()
    core = low.build90(70,False).eval()
    before = [bridge21.signature(v) for v in (net,core)]
    effects = []
    for row in rows:
        if row["tag"]=="real_check" or not row["key"].endswith("_00"):
            continue
        z = episode(record(row),row["tag"]=="new_fit",True)
        x = features(z)["obs"]
        p = net(x)
        # Direct action core wiring only. Fixed projection, no learned target adapter.
        emb = net.visual(x[:,96:])
        state = core.projector(torch.cat([emb,emb],1))
        def propose(goal):
            packed = torch.cat([goal.flatten(1),p["rel"].flatten(1)],1)
            target = packed.repeat(1,3)[:,:192]
            return low.direct90(core,state,target,x[:,26:96])[0][:,0]
        out = propose(p["sg"])
        truth = torch.tensor(z["packet"]/S,dtype=torch.float32).flatten(1)
        grad = torch.autograd.grad(F.smooth_l1_loss(out,truth),
            (p["sg"],net.visual.weight,net.transitions[0][0].weight,net.goal[-1].weight))
        require(all(torch.isfinite(a).all() and a.norm()>0 for a in grad),"gradient")
        with torch.no_grad():
            delta = []
            for arm in range(2):
                for h in range(3):
                    alter = p["sg"].clone()
                    alter[:,h,arm,0] += .1
                    delta.append(float((out-propose(alter)).abs().amax(1).min()))
            for camera in (96,168,240):
                silence = x.clone()
                silence[:,camera:camera+72] = 0.
                require(not torch.equal(p["packet"],net(silence)["packet"]),"inactive camera")
            norm = float(grad[0].norm(dim=-1).min())
            require(norm>0 and min(delta)>0,"disconnected arm or time")
            effects.append(dict(key=row["key"],effect=delta,gradient=norm))
    require(len(effects)==6 and before==[bridge21.signature(v) for v in (net,core)],"zero-update")
    return dict(native=native,integration=effects,parameters=sum(t.numel() for t in net.parameters()),
                baseline=baseline())
