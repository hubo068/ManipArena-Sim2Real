"""Causal visual ranking and monotone calibration. Four equal-cost K gates."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

from base18 import (CFG, TASKS, SEEDS, MODELS, PREV, KINE, ROOT, bounds, check, digest, save_npz)
from base10 import upstream, prev, cache, scaler
from head10 import XYZ
from train05 import setup, fingerprint, plan
from train11 import sha
from train13 import replay, reference, normalize, confidence
from control13 import make
from control18 import gate, mask, examples


class Platt(torch.nn.Module):
    def __init__(self,seed):
        super().__init__()
        self.coef = torch.nn.Parameter(torch.zeros(2))

    def forward(self,x):
        return self.coef[0].exp()*x+self.coef[1]


def gains(d,v,truth):
    def error(alpha):
        delta = (d+alpha*(v-d)-truth).reshape(-1,2,3)
        return np.linalg.norm(delta,axis=2).max(1)
    return (error(0)-error(.25)).astype("f")[:,None]


def loss(key,output,target,residual=None):
    if key in ("rank","platt"):
        bce = F.binary_cross_entropy_with_logits(output,(target>0).float())
        if key == "platt":
            return bce
        left,right = output.chunk(2)
        a,b = target.chunk(2)
        sign = torch.sign(a-b)
        return bce+(F.softplus(-sign*(left-right))*(sign!=0)).mean()
    value = output.sigmoid()*residual
    error = value-target
    return (F.smooth_l1_loss(value,target)+F.smooth_l1_loss(error[:,0],error[:,1])
            +CFG["penalty"]*value.square().mean())


def materialize(work,stem,key,seed,x,y,records,mode,residual=None):
    check(key in MODELS,"unregistered model")
    if key=="rank":
        factory,steps,cap = confidence,700,13
        check(x.shape==(768,12) and y.shape==(768,1),"rank rows")
    elif key=="platt":
        factory,steps,cap = Platt,100,2
        check(x.shape==y.shape==(256,1),"calibration rows")
    else:
        factory,steps,cap = gate,1000,2241
        check(x.shape==(3072,2,68) and y.shape==residual.shape==(3072,2,6)
              and np.isfinite(residual).all(),"paired examples")
    pairs = 1 if residual is None else 2
    order = plan(seed,len(x))[:steps,:256//pairs]
    check(x.dtype == y.dtype == np.float32 and np.isfinite(x).all() and np.isfinite(y).all()
          and order.shape == (steps,256//pairs), "training inputs")
    m = factory(seed)
    params = sum(p.numel() for p in m.parameters())
    check(params == cap, "capacity")
    facts = dict(features=sha(x), labels=sha(y), order=sha(order), initial=fingerprint(m),
                 samples=order.size*pairs, parameters=params, steps=steps)
    path = work/f"{stem}_{key}.pt"
    t = None if residual is None else torch.from_numpy(residual)
    if t is not None:
        facts["frozen_prediction"] = sha(residual)
    if mode == "pilot":
        test = loss(key,m(torch.from_numpy(x[:8])),torch.from_numpy(y[:8]),
                    None if t is None else t[:8])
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
                        None if t is None else t.index_select(0,ids))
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
          and (np.unique(eps,return_counts=True)[1]==64).all(),"fit and calibration overlap")
    old_fit = json.loads((PREV/f"train_{stem}.json").read_bytes())
    check(old_fit["scale"]==sha(reference(raw[cal])) and old_fit["direction_rows"]==sha(fit_rows)
          and old_fit["controller_rows"]==sha(rows[ctrl]),"V1.7 windows")
    feats = raw[cal][:768]
    sc = np.stack([feats.mean(0),np.maximum(feats.std(0),1e-4)])
    x = normalize(raw[cal],sc)
    truth = training["x"][fit_rows+20][:,XYZ].astype(float)
    y = gains(d[cal],visual[cal],truth)
    prior = float((y>0).mean())
    check(all(np.min(b)<0<np.max(b) for b in (y[:768],y[768:])),"class support")
    rank = materialize(work,stem,"rank",seed,x[:768],y[:768],models,mode)
    logits = rank(torch.from_numpy(x[768:])).detach().numpy()
    platt = materialize(work,stem,"platt",seed,logits,y[768:],models,mode)

    design,target,linear = examples(training,seed,task,scaler(training),teacher,rows[ctrl],d[ctrl])
    a = torch.from_numpy(design)
    original = mask(a,"no_joint")
    record = old_fit["models"]["kine"]
    check([sha(original.numpy()),sha(target),sha(linear)]==
          [record[k] for k in ("features","labels","linear")],"K input, label or guidance mismatch")
    head = make(seed)
    p = KINE/f"{stem}_kine.pt"
    head.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
    head.eval().requires_grad_(False)
    check(fingerprint(head)==record["terminal"],"K parameters")
    residual = head(original).numpy()
    for key in MODELS[2:]:
        materialize(work,stem,key,seed,mask(a,key).numpy(),target,models,mode,residual)
    meta_record = dict(task=task,seed=seed,teacher=fingerprint(teacher),prior=prior,
                       scale=sha(sc),rank_rows=sha(fit_rows[:768]),platt_rows=sha(fit_rows[768:]),
                       controller_rows=sha(rows[ctrl]),kine=fingerprint(head))
    out = dict(scale=sc,prior=np.array(prior))
    with np.load(PREV/f"goals_{stem}.npz",allow_pickle=False) as archive, torch.no_grad():
        for dom in ("sim","real"):
            f,origin,v,idx = z[dom]
            k = dom+"_"
            for name in ("rows","visual","d","blank","quarter","reject","prob"):
                out[k+name] = archive[k+name]
            check(np.array_equal(out[k+"rows"],idx) and np.array_equal(out[k+"d"],origin)
                  and np.array_equal(out[k+"visual"],v),"historical target replay")
            score = rank(torch.from_numpy(normalize(f,sc))).double()
            for dest,name,logit in (("raw","rank",score),("cal","calibrated",platt(score))):
                prob = torch.sigmoid(logit).numpy().ravel()
                out[k+dest] = prob
                out[k+name] = np.where(prob[:,None]>=CFG["accept"],out[k+"quarter"],origin)
    if mode=="pilot":
        print("pilot",task,len(rows),"windows, no updates")
        return
    check(set(models)==set(MODELS) and all(len({models[key][field] for key in MODELS[2:]})==1
          for field in ("initial","order","steps","labels","frozen_prediction","parameters")),
          "gate comparability")
    check(all(len({models[key][field] for key in MODELS[2:]})==4
              for field in ("terminal","features")),"inactive gate ablation")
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
        tasks[task] = dict(priors=priors, rank=768,platt=256, control=1024)
        print("replayed",task, len(priors)*6,"models")
    from attribution18 import audit as audit_pixels
    fruit = audit_pixels(work)
    with (work/"training.json").open("x",encoding="utf8") as f:
        json.dump(dict(tasks=tasks,fruit=fruit,heads=126,steps=100800),f,allow_nan=False)


if __name__ == "__main__":
    setup()
    meta, old = upstream()
    work, task, seed = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
    unit(work,task,seed,meta,old,cache(task,"new_fit",meta),"train")
    print(task,seed,"700 + 100 + 4 x 1000 updates")
