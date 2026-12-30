"""Matched gain regressors, sign comparator and training-only fixed feedback gain."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

from base19 import (CFG, TASKS, SEEDS, MODELS, PREV, KINE, ROOT, CACHE, bounds, check, digest, save_npz)
from base10 import upstream, prev, cache, scaler
from head10 import XYZ
from train05 import setup, fingerprint, plan
from train11 import sha
from train13 import replay, reference, normalize
from control18 import gate, mask, examples


def model(seed):
    torch.manual_seed(seed)
    nn = torch.nn
    return nn.Sequential(nn.Linear(36,32), nn.SiLU(), nn.Linear(32,1))


def inputs(task, tag, rows, raw):
    with np.load(CACHE/f"{task}_{tag}.npz", allow_pickle=False) as t:
        check(np.array_equal(t["rows"],rows), "causal tracks in wrong order")
        x = np.column_stack((raw,t["static"],t["motion"]))
    check(x.shape==(len(rows),36) and np.isfinite(x).all(), "feature assembly")
    return x


def select(x, key):
    check(key in MODELS and x.shape[1]==36, "ablation")
    out = x.copy()
    if key == "state":
        out[:,2:] = 0
    if key in ("signal","static"):
        out[:,24:] = 0
    if key in ("signal","motion"):
        out[:,12:24] = 0
    return out


def label(d,v,truth):
    def err(g):
        return np.linalg.norm((g-truth).reshape(-1,2,3),axis=-1).max(-1)
    return ((err(d)-err(d+.25*(v-d)))*1000./CFG["mm_scale"]).astype("f")[:,None]


def loss(key, pred, target):
    if key=="sign":
        return F.binary_cross_entropy_with_logits(pred,(target>0).float())
    return F.mse_loss(pred,target)


def materialize(work,stem,key,seed,x,y,records,mode):
    check(x.shape==(1024,36) and y.shape==(1024,1), "fit shape")
    steps, factory, cap, pairs = CFG["steps"], model, 1217, 1
    order = plan(seed,len(x))[:steps,:256//pairs]
    check(x.dtype == y.dtype == np.float32 and np.isfinite(x).all() and np.isfinite(y).all()
          and order.shape == (steps,256//pairs), "training inputs")
    m = factory(seed)
    params = sum(p.numel() for p in m.parameters())
    check(params == cap, "capacity")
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
        costs = np.mean(np.asarray(curve).reshape(-1,100),axis=1).tolist()
        with path.open("xb") as f:
            torch.save(m.state_dict(),f)
        records[key] = dict(**facts, terminal=fingerprint(m), file=digest(path), loss=costs)
    rec = records[key]
    check(all(rec[k] == val for k,val in facts.items()) and rec["terminal"] != rec["initial"]
          and rec["file"] == digest(path) and len(rec["loss"]) == steps//100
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
    bounds(rows,training["sizes"])
    fit_rows = rows[cal]
    eps = np.searchsorted(training["sizes"].cumsum(),fit_rows,side="right")
    check(len(eps)==1024 and len(set(eps))==16 and not set(eps[:768])&set(eps[768:])
          and (np.unique(eps,return_counts=True)[1]==64).all(),"decision fit rows")
    previous = json.loads((PREV/f"train_{stem}.json").read_bytes())
    check(sha(fit_rows[:768]) == previous["rank_rows"] and
          sha(fit_rows[768:]) == previous["platt_rows"] and
          sha(rows[ctrl]) == previous["controller_rows"] and
          fingerprint(teacher) == previous["teacher"], "prior population")
    features = inputs(task, "new_fit", fit_rows, raw[cal])
    sc = np.stack([features.mean(0),np.maximum(features.std(0),1e-4)])
    x = normalize(features,sc)
    truth = training["x"][fit_rows+20][:,XYZ].astype(float)
    y = label(d[cal],visual[cal],truth)
    prior = float((y>0).mean())
    check(0<prior<1 and np.all(np.abs(y)<=2.5001), "gain support")
    nets = {k:materialize(work,stem,k,seed,select(x,k),y,models,mode) for k in MODELS}

    design,target,linear = examples(training,seed,task,scaler(training),teacher,rows[ctrl],d[ctrl])
    path_a = PREV/f"{stem}_adaptive.pt"
    model_a = gate(seed)
    model_a.load_state_dict(torch.load(path_a,weights_only=True,map_location="cpu"))
    model_a.eval().requires_grad_(False)
    record = previous["models"]["adaptive"]
    check(sha(design)==record["features"] and sha(target)==record["labels"]
          and digest(path_a)==record["file"] and fingerprint(model_a)==record["terminal"]
          and design.shape==(3072,2,68), "adaptive input or weights")
    ref = model_a(torch.from_numpy(design)).sigmoid().numpy()
    fixed = float(ref.mean(dtype=np.float64))
    check(0<fixed<1 and ref.std()>0, "gain collapse")
    meta_record = dict(task=task,seed=seed,teacher=fingerprint(teacher),prior=prior,
                       scale=sha(sc),decision_rows=sha(fit_rows),controller_rows=sha(rows[ctrl]),
                       fixed=fixed, gain_hash=sha(ref), clean=float(ref[:,0].mean()),
                       perturbed=float(ref[:,1].mean()),adaptive=record["terminal"])
    out = dict(scale=sc,prior=np.array(prior))
    with np.load(PREV/f"goals_{stem}.npz",allow_pickle=False) as archive, torch.no_grad():
        for dom,tag in (("sim","new_check"),("real","real_check")):
            f,origin,v,idx = z[dom]
            k = dom+"_"
            for name in ("rows","visual","d","quarter","calibrated","cal"):
                out[k+name] = archive[k+name]
            check(np.array_equal(out[k+"rows"],idx) and np.array_equal(out[k+"d"],origin)
                  and np.array_equal(out[k+"visual"],v),"historical target replay")
            deploy = normalize(inputs(task,tag,idx,f),sc)
            for name,net in nets.items():
                pred = net(torch.from_numpy(select(deploy,name))).double().numpy().ravel()
                out[k+name+"_value"] = pred if name=="sign" else pred*CFG["mm_scale"]
                out[k+name] = np.where(pred[:,None]>0,out[k+"quarter"],origin)
    if mode=="pilot":
        print("pilot",task,len(rows),"windows, no updates")
        return
    check(set(models)==set(MODELS) and all(len({models[key][field] for key in MODELS})==1
          for field in ("initial","order","steps","labels","parameters")), "comparability")
    check(len({models[k]["terminal"] for k in MODELS})==6 and
          len({models[k]["features"] for k in MODELS})==5, "ineffective ablation")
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
        tasks[task] = dict(priors=priors, decision=1024, control=1024)
        print("replayed",task, len(priors)*6,"models")
    from runner import load
    tracks = load(work/"source.json")["tracks"]
    with (work/"training.json").open("x",encoding="utf8") as f:
        json.dump(dict(tasks=tasks,tracks=tracks,heads=126,steps=100800),f,allow_nan=False)


if __name__ == "__main__":
    setup()
    meta, old = upstream()
    work, task, seed = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
    unit(work,task,seed,meta,old,cache(task,"new_fit",meta),"train")
    print(task,seed,"6 x 800 updates")
