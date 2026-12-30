"""D, B and E on frozen predictors. No evaluation labels reach the interventions."""
from pathlib import Path
import json
import sys
import numpy as np

from base15 import (TASKS, SEEDS, VISION, PREV, check, bounds, digest)

XYZ = np.array([0,1,2,7,8,9])
OLD = ("d","visual","fixed","fused","gain")
PROBES = ("hold","velocity","blank","shuffle","quarter")


def domain(sim,real):
    """Seed is shared. Demonstration draws are independent across domains."""
    check(all(a.ndim == 2 and a.shape[0] == 7 and a.shape[1] and np.isfinite(a).all()
              for a in (sim,real)), "domain population")
    rng = [np.random.default_rng(r) for r in np.random.SeedSequence(261285).spawn(3)]
    seed = rng[0].integers(7,size=(4000,7))
    def sample(m,r):
        ids = r.integers(m.shape[1],size=(4000,m.shape[1]))
        return m[seed[:,:,None],ids[:,None,:]].mean((1,2))
    draws = sample(sim,rng[1])-sample(real,rng[2])
    by_seed = sim.mean(1)-real.mean(1)
    return dict(diff=float(by_seed.mean()),ci=np.percentile(draws,[2.5,97.5]).tolist(),
                seeds=by_seed.tolist())


def baselines(state):
    now = state[:,XYZ].astype(float)
    return now, now + 20*state[:,26+XYZ].astype(float)


def masked(matrix, mode):
    check(matrix.ndim == 2 and matrix.shape[1] == 250 and len(matrix)>1, "B matrix")
    out = matrix.copy()
    if mode == "blank":
        out[:,58:] = 0
    elif mode == "shuffle":
        out[:,58:] = np.roll(matrix[:,58:],1,axis=0)
    else:
        check(False,"unknown image intervention")
    return out


def estimates(work, task, seed, meta, training, teacher):
    import torch
    import train12 as frozen
    from train11 import data
    from base10 import cache
    stem = f"{task}_{seed}"
    source = PREV/f"goals_{stem}.npz"
    weights = json.loads((VISION/f"train_{stem}.json").read_bytes())["models"]
    with np.load(source, allow_pickle=False) as old, np.load(
            VISION/f"goals_{stem}.npz",allow_pickle=False) as archive:
        heads = {}
        for src in ("single","multi","object"):
            net = frozen.model(seed)
            path = VISION/f"{stem}_{src}.pt"
            check(digest(path) == weights[src]["file"], "B parameters")
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            heads[src] = net.eval(),archive[src+"_scale"]
        result = {}
        for dom,tag in (("sim","new_check"),("real","real_check")):
            z = data(work,tag,task,meta,training,teacher)
            key = dom+"_"
            check(z["y"] is None and np.array_equal(z["ix"],old[key+"rows"])
                  and np.array_equal(z["anchor"],old[key+"d"]), "D replay")
            for field in (*OLD,"rows"):
                result[key+field] = old[key+field]
            hold,velocity = baselines(cache(task,tag,meta)["x"][z["ix"]])
            result[key+"hold"],result[key+"velocity"] = hold,velocity
            d,v = old[key+"d"],old[key+"visual"]
            result[key+"quarter"] = d+.25*(v-d)
            candidates = {"visual":[],"shuffle":[],"blank":[]}
            for src,(m,scale) in heads.items():
                design = frozen.design(z,scale,src)
                for name,outputs in candidates.items():
                    inp = design if name=="visual" else masked(design,name)
                    outputs.append(frozen.predict(m,inp,d))
            for name,outputs in candidates.items():
                y = np.stack(outputs,1).mean(1)
                if name=="visual":
                    check(np.array_equal(y,v), "V1.4 aligned target")
                result[key+name] = y
    return result


def priority(work):
    from base10 import upstream,prev,cache
    from train05 import setup
    setup()
    meta,old = upstream()
    report = {}
    for task in TASKS:
        fit = cache(task,"new_fit",meta)
        tables = {}
        for dom,tag in (("sim","new_check"),("real","real_check")):
            tables[dom] = cache(task,tag,meta)
        errors = {d:{name:[] for name in (*OLD,*PROBES)} for d in tables}
        for seed in SEEDS:
            estimates0 = estimates(work,task,seed,meta,fit,prev.load(task,seed,"dq",old))
            for dom,obs in tables.items():
                ix = estimates0[dom+"_rows"]
                bounds(ix,obs["sizes"])
                truth = obs["x"][ix+20][:,XYZ].astype(float)
                for name,target in errors[dom].items():
                    delta = estimates0[dom+"_"+name]-truth
                    target.append(1000*np.linalg.norm(delta.reshape(-1,2,3),axis=2).max(1))
        gap = {d:np.subtract(x["visual"],x["d"]) for d,x in errors.items()}
        means = {d:{key:float(np.mean(v)) for key,v in x.items()} for d,x in errors.items()}
        report[task] = dict(goals=means,domain=domain(gap["sim"],gap["real"]))
        print(task, json.dumps(report[task]))
    with (work/"priority.json").open("x") as f:
        json.dump(report,f,allow_nan=False)


def reconcile(work):
    report = json.loads((work/"priority.json").read_bytes())
    final = json.loads((work/"science.json").read_bytes())["tasks"]
    for task in TASKS:
        for dom,means in report[task]["goals"].items():
            for key,v in means.items():
                check(abs(final[task]["goals"][dom][key]-v) < 1e-8,"D/B changed")
        for key in ("diff","ci","seeds"):
            np.testing.assert_allclose(report[task]["domain"][key],final[task]["domain"][key],
                                       rtol=0,atol=1e-8)


if __name__=="__main__":
    priority(Path(sys.argv[1]).resolve())
