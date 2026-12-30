"""Frozen pixel interventions. Compute the fruit contrasts before fitting any new models."""
from pathlib import Path
import json
import sys
import numpy as np
from base17 import SEEDS, VISION, PREV, check, bounds, digest, CFG
from pixels17 import load, CONDITIONS
from attribution15 import XYZ, masked, domain

HEADS = ("single","multi","object")
NAMES = tuple(k for k in CFG["sources"] if k != "reject")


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
            for field in ("d","quarter","finite","rows"):
                result[key+field] = old[key+field]
            d = old[key+"d"]
            pixels,_ = load(task,tag)
            candidates = {name:[] for name in ("visual","blank",*CONDITIONS)}
            for src,(m,scale) in heads.items():
                design = frozen.design(z,scale,src)
                for name,outputs in candidates.items():
                    inp = (frozen.design(dict(z,image=pixels[name]),scale,src) if name in pixels
                           else design if name=="visual" else masked(design,name))
                    check(np.array_equal(inp[:,:58],design[:,:58]),"non-image drift")
                    pred = frozen.predict(m,inp,d)
                    outputs.append(pred)
                    if name == "visual":
                        check(np.array_equal(pred,archive[key+src]), "V1.2 head replay")
            for name,outputs in candidates.items():
                y = np.stack(outputs,1).mean(1)
                if name not in pixels:
                    check(np.array_equal(y,old[key+name]), "V1.6 baseline replay")
                result[key+name] = y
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
        means = {d:{key:float(np.mean(v)) for key,v in x.items()} for d,x in errors.items()}
        changed = {d:np.subtract(x["visual"],x["blank"]) for d,x in errors.items()}
        def effect(name,dom):
            return np.subtract(errors[dom][name],errors[dom]["visual"])
        report[task] = dict(goals=means,domain=domain(changed["sim"],changed["real"]),
                            interventions={k:domain(effect(k,"sim"),effect(k,"real"))
                                           for k in CONDITIONS})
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
        for group in ("domain",*CONDITIONS):
            def field(obj):
                return obj[task][group] if group=="domain" else obj[task]["interventions"][group]
            for key in ("diff","ci","seeds"):
                np.testing.assert_allclose(field(report)[key],field(final)[key],
                                           rtol=0,atol=1e-8)


if __name__=="__main__":
    priority(Path(sys.argv[1]).resolve())
