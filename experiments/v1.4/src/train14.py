"""Learn expected reductions in endpoint error and isolate a paired loss."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from base14 import (CFG, TASKS, SEEDS, MODELS, PREV, ROOT, bounds, check, digest, save_npz)
from base10 import upstream, prev, cache, scaler
from head10 import XYZ
from train05 import setup, fingerprint, plan
from train11 import sha
from train13 import replay, reference, normalize, confidence, events, generate
from control13 import make
import control14

GRID = np.array(CFG["grid"], dtype=float)


def labels(d, v, target):
    """All five candidates share the same reference. Positive means improvement."""
    check(d.shape == v.shape == target.shape and d.ndim == 2 and d.shape[1] == 6,
          "endpoint shape")
    candidate = d[:,None] + GRID[None,:,None]*(v-d)[:,None]
    error = np.linalg.norm((candidate-target[:,None]).reshape(-1,5,2,3), axis=-1).max(-1)
    return ((error[:, :1]-error[:, 1:])*(1000/CFG["gain_scale_mm"])).astype("f")


def choose(d, v, pred):
    check(pred.shape == (len(d),4) and d.shape == v.shape == (len(pred),6)
          and np.isfinite(pred).all(), "gain selection")
    idx = np.argmax(np.column_stack((np.zeros(len(d)),pred)),axis=1)
    alpha = GRID[idx]
    return alpha, d + alpha[:,None]*(v-d)


def loss(key, output, target):
    if key == "gain":
        return F.mse_loss(output,target)
    check(key in ("track","recover") and output.shape == target.shape
          and target.shape[1:] == (2,6), "pair layout")
    track = F.smooth_l1_loss(output, target)
    if key == "track":
        return track
    # The two five-step references coincide in world coordinates. Therefore
    # subtracting their errors cancels the reference before any output clipping.
    error = output-target
    return track + CFG["pair_loss"]*F.smooth_l1_loss(error[:,0],error[:,1])


def model(seed):
    torch.manual_seed(seed)
    return nn.Linear(12,4)


def materialize(work, stem, key, seed, x, y, records, mode):
    is_gain = key == "gain"
    factory = model if is_gain else make
    steps = CFG["gain_steps" if is_gain else "control_steps"]
    if is_gain:
        check(x.shape == (1024,12) and y.shape == (1024,4) and steps == 800, "gain data")
    else:
        check(x.shape == (3072,2,68) and y.shape == (3072,2,6) and steps == 2000
              and not x[:,:,-1].any(), "pair data")
    pairs = 1 if is_gain else 2
    order = plan(seed,len(x))[:steps,:256//pairs]
    check(x.dtype == y.dtype == np.float32 and np.isfinite(x).all() and np.isfinite(y).all()
          and order.shape == (steps,256//pairs), "training inputs")
    m = factory(seed)
    params = sum(p.numel() for p in m.parameters())
    check(params == (52 if is_gain else 8966), "capacity")
    facts = dict(features=sha(x), labels=sha(y), order=sha(order), initial=fingerprint(m),
                 samples=order.size*pairs, parameters=params, steps=steps)
    path = work/f"{stem}_{key}.pt"
    if mode == "pilot":
        test = loss(key,m(torch.from_numpy(x[:8])),torch.from_numpy(y[:8]))
        test.backward()
        check(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
              and any(torch.any(p.grad!=0) for p in m.parameters()) and
              fingerprint(m) == facts["initial"], "gradient path or pilot weight change")
        return m.eval()
    if mode == "train":
        opt = torch.optim.AdamW(m.parameters(),lr=CFG["lr"],weight_decay=CFG["wd"],foreach=False)
        a,b = torch.from_numpy(x),torch.from_numpy(y)
        curve = []
        for ids in torch.from_numpy(order):
            opt.zero_grad(set_to_none=True)
            cost = loss(key, m(a.index_select(0,ids)), b.index_select(0,ids))
            cost.backward()
            opt.step()
            curve.append(cost.item())
        costs = np.mean(np.asarray(curve).reshape(-1,400),axis=1).tolist()
        with path.open("xb") as f:
            torch.save(m.state_dict(),f)
        records[key] = dict(**facts, terminal=fingerprint(m), file=digest(path), loss=costs)
    rec = records[key]
    check(all(rec[k] == val for k,val in facts.items()) and rec["terminal"] != rec["initial"]
          and rec["file"] == digest(path) and len(rec["loss"]) == steps//400
          and np.isfinite(rec["loss"]).all(), "fit evidence")
    restored = factory(seed)
    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    check(fingerprint(restored) == rec["terminal"], "terminal weights")
    return restored.eval()


def unit(work, task, seed, meta, old, training, mode):
    check(mode in ("pilot","train","audit") and task in TASKS and seed in SEEDS, "unit")
    stem = f"{task}_{seed}"
    path = work/f"train_{stem}.json"
    rec = json.loads(path.read_bytes()) if mode == "audit" else dict(models={})
    models = rec["models"]
    teacher = prev.load(task, seed, "dq", old)
    z, cal, ctrl = replay(work, task, seed, training, teacher, meta)
    raw, d, visual, rows = z["fit"]
    sc = reference(raw[cal])
    bounds(rows,training["sizes"])
    truth = training["x"][rows[cal]+20][:,XYZ].astype(float)
    prior = float(events(d[cal],visual[cal],truth).mean(dtype=float))
    old_fit = json.loads((PREV/f"train_{stem}.json").read_bytes())
    check(old_fit["prior"] == prior and old_fit["scale"] == sha(sc)
          and old_fit["confidence_rows"] == sha(rows[cal])
          and old_fit["controller_rows"] == sha(rows[ctrl]), "disjoint historical roles")
    weights = PREV/f"{stem}_confidence.pt"
    proof = old_fit["models"]["confidence"]
    old_gate = confidence(seed)
    check(digest(weights) == proof["file"], "confidence file")
    old_gate.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    check(fingerprint(old_gate) == proof["terminal"], "confidence baseline")
    old_gate.eval()
    gain = materialize(work,stem,"gain",seed,normalize(raw[cal],sc),
                       labels(d[cal],visual[cal],truth),models,mode)
    x,y = control14.examples(training,seed,task,scaler(training),teacher,rows[ctrl],d[ctrl])
    for key in ("track","recover"):
        materialize(work,stem,key,seed,x,y,models,mode)
    meta_record = dict(task=task,seed=seed,teacher=fingerprint(teacher),prior=prior,
                       scale=sha(sc),gain_rows=sha(rows[cal]),controller_rows=sha(rows[ctrl]),
                       controller_goals=sha(d[ctrl]),confidence=fingerprint(old_gate))
    out = dict(prior=np.array(prior), scale=sc)
    with np.load(PREV/f"goals_{stem}.npz",allow_pickle=False) as frozen, torch.inference_mode():
        for dom in ("sim","real"):
            features, origin, v, idx = z[dom]
            z0 = normalize(features,sc)
            p, generated = generate(old_gate,z0,origin,v)
            pred = gain(torch.from_numpy(z0)).numpy().astype(float)*CFG["gain_scale_mm"]
            alpha, selected = choose(origin,v,pred)
            for k,value in dict(p=p,rows=idx,d=origin,visual=v,fused=generated[:,2]).items():
                name = dom+"_"+k
                check(np.array_equal(frozen[name],value), "V1.3 baseline replay")
                out[name] = value
            out[dom+"_fixed"] = origin+prior*(v-origin)
            out[dom+"_pred"],out[dom+"_alpha"],out[dom+"_gain"] = pred,alpha,selected
    if mode == "pilot":
        print("pilot", task, len(rows), "windows, no updates")
        return
    check(set(models) == set(MODELS) and all(models["track"][k] == models["recover"][k]
          for k in ("features","initial","order","labels","steps","parameters","samples")), "paired fit")
    dest = work/f"goals_{stem}.npz"
    if mode == "audit":
        check(all(rec[k] == v for k,v in meta_record.items()), "fit inputs")
        with np.load(dest, allow_pickle=False) as f:
            check(set(f.files)==set(out) and all(np.array_equal(f[k],v) for k,v in out.items()),
                  "prediction replay or prior")
    else:
        save_npz(dest,**out)
        with path.open("x",encoding="utf8") as f:
            json.dump(dict(**rec, **meta_record),f,allow_nan=False)
    check(not torch.cuda.is_initialized(), "CPU only")
    return prior


def audit(work):
    from science10 import population, check_scales
    setup()
    meta, old = upstream()
    _, norm = population(ROOT,meta)
    tasks = {}
    for task in TASKS:
        training = cache(task,"new_fit",meta)
        check_scales(training, norm if task == "blocks" else None)
        priors = [unit(work, task, s, meta, old, training, "audit") for s in SEEDS]
        tasks[task] = dict(priors=priors, gain=1024, control=1024)
        print("replayed",task, len(priors)*3,"models")
    with (work/"training.json").open("x",encoding="utf8") as f:
        json.dump(dict(tasks=tasks,heads=63,steps=100800),f,allow_nan=False)


if __name__ == "__main__":
    setup()
    meta, old = upstream()
    work, task, seed = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
    unit(work,task,seed,meta,old,cache(task,"new_fit",meta),"train")
    print(task,seed,"800 + 2000 + 2000 updates")
