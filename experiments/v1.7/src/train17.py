"""Train a positive-only acceptance gate, replay kine, and fit the matched ablation."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

from base17 import (CFG, TASKS, SEEDS, MODELS, PREV, ROOT, bounds, check, digest, save_npz)
from base10 import upstream, prev, cache, scaler
from head10 import XYZ
from train05 import setup, fingerprint, plan
from train11 import sha
from train13 import replay, reference, normalize, confidence
from control13 import make
from attribution17 import estimates
import control17
import pixels17
import control16


def direction(d,v,truth):
    check(d.shape == v.shape == truth.shape and d.shape[1:] == (6,), "direction labels")
    # Future supervision is confined to the allocated training windows.
    def error(alpha):
        delta = (d+alpha*(v-d)-truth).reshape(-1,2,3)
        return np.linalg.norm(delta,axis=2).max(1)
    return (error(.25)<error(0.)).astype("f")[:,None]


def choose(d,v,p):
    check(d.shape == v.shape == (len(p),6) and p.ndim == 1 and
          np.all((0<=p)&(p<=1)), "direction inputs")
    accept = p>=CFG["accept"]
    return accept*CFG["strength"],np.where(accept[:,None],d+.25*(v-d),d)


def loss(key,output,target,linear=None):
    if key == "accept":
        return F.binary_cross_entropy_with_logits(output,target)
    check(key in ("matched","kine") and output.shape == target.shape == linear.shape
          and target.shape[1:] == (2,6), "pair layout")
    error = output-target
    return F.smooth_l1_loss(output,target) + CFG["pair_loss"]*F.smooth_l1_loss(error[:,0],error[:,1])


def materialize(work, stem, key, seed, x, y, records, mode, linear=None):
    binary = key == "accept"
    factory = confidence if binary else make
    steps = CFG["direction_steps" if binary else "control_steps"]
    if binary:
        check(x.shape == (1024,12) and y.shape == (1024,1) and steps == 800, "direction data")
    else:
        check(x.shape == (3072,2,68) and y.shape == (3072,2,6) and steps == 2000
              and not x[:,:,-1].any(), "pair data")
    pairs = 1 if binary else 2
    order = plan(seed,len(x))[:steps,:256//pairs]
    check(x.dtype == y.dtype == np.float32 and np.isfinite(x).all() and np.isfinite(y).all()
          and order.shape == (steps,256//pairs), "training inputs")
    m = factory(seed)
    params = sum(p.numel() for p in m.parameters())
    check(params == (13 if binary else 8966), "capacity")
    facts = dict(features=sha(x), labels=sha(y), order=sha(order), initial=fingerprint(m),
                 samples=order.size*pairs, parameters=params, steps=steps)
    path = work/f"{stem}_{key}.pt"
    t = None if binary else torch.from_numpy(linear)
    if t is not None:
        facts["linear"] = sha(linear)
    if mode == "pilot":
        test = loss(key,m(torch.from_numpy(x[:8])),torch.from_numpy(y[:8]),
                    None if binary else t[:8])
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
            cost = loss(key, m(a.index_select(0,ids)), b.index_select(0,ids),
                        None if binary else t.index_select(0,ids))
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
    old_fit = json.loads((PREV/f"train_{stem}.json").read_bytes())
    check(old_fit["scale"] == sha(sc) and old_fit["direction_rows"] == sha(rows[cal])
          and old_fit["controller_rows"] == sha(rows[ctrl]), "V1.6 roles")
    labels = direction(d[cal],visual[cal],truth)
    prior = float(labels.mean(dtype=float))
    check(0 < prior < 1, "direction prevalence")
    gate = materialize(work,stem,"accept",seed,normalize(raw[cal],sc),labels,models,mode)
    clean = None
    for key,source in (("kine",control16),("matched",control17)):
        x,y,linear = source.examples(training,seed,task,scaler(training),teacher,rows[ctrl],d[ctrl])
        check(linear.shape == y.shape and linear.dtype == np.float32 and np.isfinite(linear).all()
              and np.linalg.norm(linear.reshape(-1,3),axis=1).max()<=1.000001,"linear cap")
        key0 = [sha(np.ascontiguousarray(a[:,0])) for a in (x,y,linear)]
        if clean is None:
            clean = key0
        check(clean == key0, "different nominal observations or targets")
        materialize(work,stem,key,seed,x,y,models,mode,linear)
    meta_record = dict(task=task,seed=seed,teacher=fingerprint(teacher),prior=prior,
                       scale=sha(sc),direction_rows=sha(rows[cal]),controller_rows=sha(rows[ctrl]),
                       controller_goals=sha(d[ctrl]))
    out = estimates(work,task,seed,meta,training,teacher)
    out.update(scale=sc,prior=np.array(prior))
    with torch.inference_mode():
        for dom in ("sim","real"):
            f,origin,v,idx = z[dom]
            check(np.array_equal(out[dom+"_rows"],idx) and np.array_equal(out[dom+"_d"],origin)
                  and np.array_equal(out[dom+"_visual"],v),"aligned replay")
            logit = gate(torch.from_numpy(normalize(f,sc))).double()
            p = torch.sigmoid(logit).numpy().ravel()
            alpha,goal = choose(origin,v,p)
            out[dom+"_prob"],out[dom+"_alpha"],out[dom+"_reject"] = p,alpha,goal
            check(np.array_equal(goal,np.where(alpha[:,None]>0,out[dom+"_quarter"],origin)),
                  "accepted update differs from fixed quarter")
    if mode == "pilot":
        print("pilot", task, len(rows), "windows, no updates")
        return
    check(set(models) == set(MODELS) and all(models["matched"][k] == models["kine"][k]
          for k in ("initial","order","steps","parameters","samples")), "paired fit")
    check(all(models["matched"][k]!=models["kine"][k] for k in ("features","labels","terminal")),
          "inactive augmentation")
    for new,old_name in (("accept","finite"),("kine","kine")):
        keys = ["initial","order","features","steps","parameters","samples"]
        if new=="kine":
            keys += ["labels","linear","loss","terminal"]
        check(all(models[new][k]==old_fit["models"][old_name][k] for k in keys), "V1.6 matched fit")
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
        tasks[task] = dict(priors=priors, accept=1024, control=1024)
        print("replayed",task, len(priors)*3,"models")
    mask = {t:{dom:pixels17.load(t,tag)[1] for dom,tag in
            (("sim","new_check"),("real","real_check"))} for t in TASKS}
    with (work/"training.json").open("x",encoding="utf8") as f:
        json.dump(dict(tasks=tasks,mask=mask,heads=63,steps=100800),f,allow_nan=False)


if __name__ == "__main__":
    setup()
    meta, old = upstream()
    work, task, seed = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
    unit(work,task,seed,meta,old,cache(task,"new_fit",meta),"train")
    print(task,seed,"800 + 2000 + 2000 updates")
