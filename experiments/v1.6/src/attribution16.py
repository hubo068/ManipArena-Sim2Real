"""Frozen per-head interventions. Compute the fruit contrasts before fitting any new models."""
from pathlib import Path
import json
import sys
import numpy as np
from base16 import SEEDS, VISION, PREV, check, bounds, digest, CFG
from attribution15 import XYZ, masked, domain

HEADS = ("single","multi","object")
NAMES = tuple(k for k in CFG["sources"] if k != "finite")


def isolated(anchor, visual, blank):
    """Finite image increment with the anchor and proprioception held fixed."""
    return anchor + .25*(visual-blank)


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
        for src in HEADS:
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
            for field in ("d","quarter","direction","rows"):
                result[key+field] = old[key+field]
            d = old[key+"d"]
            candidates = {"visual":[],"shuffle":[],"blank":[]}
            for src,(m,scale) in heads.items():
                design = frozen.design(z,scale,src)
                for name,outputs in candidates.items():
                    inp = design if name=="visual" else masked(design,name)
                    pred = frozen.predict(m,inp,d)
                    outputs.append(pred)
                    if name == "visual":
                        check(np.array_equal(pred,archive[key+src]), "V1.2 head replay")
                        result[key+src] = pred
                    elif name == "blank":
                        result[key+"zero_"+src] = pred
            for name,outputs in candidates.items():
                y = np.stack(outputs,1).mean(1)
                check(np.array_equal(y,old[key+name]), "V1.5 baseline replay")
                result[key+name] = y
            result[key+"innovation"] = isolated(d,result[key+"visual"],result[key+"blank"])
    return result


def priority(work):
    from base10 import upstream,prev,cache
    from train05 import setup
    setup()
    meta,old = upstream()
    report = {}
    for task in ("fruit","blocks","buttons"):
        fit = cache(task,"new_fit",meta)
        tables = {}
        for dom,tag in (("sim","new_check"),("real","real_check")):
            tables[dom] = cache(task,tag,meta)
        errors = {d:{name:[] for name in NAMES} for d in tables}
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
        changed = {d:np.subtract(x["visual"],x["blank"]) for d,x in errors.items()}
        report[task] = dict(goals=means,domain=domain(gap["sim"],gap["real"]),
                            image_domain=domain(changed["sim"],changed["real"]))
        print(task, json.dumps(report[task]))
    with (work/"priority.json").open("x") as f:
        json.dump(report,f,allow_nan=False)


def reconcile(work):
    report = json.loads((work/"priority.json").read_bytes())
    final = json.loads((work/"science.json").read_bytes())["tasks"]
    check(set(report)==set(final)=={"fruit","blocks","buttons"},"priority roster")
    for task in report:
        for dom,means in report[task]["goals"].items():
            for key,v in means.items():
                check(abs(final[task]["goals"][dom][key]-v) < 1e-8,"D/B changed")
        for group in ("domain","image_domain"):
            for key in ("diff","ci","seeds"):
                np.testing.assert_allclose(report[task][group][key],final[task][group][key],
                                           rtol=0,atol=1e-8)


if __name__=="__main__":
    priority(Path(sys.argv[1]).resolve())
