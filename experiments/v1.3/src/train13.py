"""Frozen visual estimators, fit-only trust score, paired residual controllers."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

from base13 import (CFG, SEEDS, TASKS, SUBSETS, MODELS, VISIONS, PREV, ROOT, check, digest,
                    partition, save_npz)
from base10 import upstream, prev, cache, scaler
from train05 import setup, fingerprint, plan
from train11 import sha, data
import train12 as frozen
from head10 import XYZ
import control13


def confidence(seed):
    torch.manual_seed(seed)
    return nn.Linear(12, 1)


def signals(d, anchor, candidates, clipped, active):
    """Eight motion features, three visual clipping rates and object occupancy."""
    n = len(d)
    check(candidates.shape == (n,3,6) and d.shape == anchor.shape == (n,6)
          and clipped.shape == (n,3) and active.shape == (n,), "confidence inputs")
    visual = candidates.mean(1)
    change = (visual-anchor).reshape(n,2,3)
    velocity = d.reshape(n,2,3).astype(float)
    size = np.linalg.norm
    a, b = size(velocity, axis=-1), size(change, axis=-1)
    agreement = np.divide((velocity*change).sum(-1), a*b, out=np.zeros_like(a), where=a*b>1e-12)
    dev = (candidates-visual[:,None]).reshape(n,3,2,3)
    spread = np.sqrt((dev**2).sum(-1).mean(1))
    raw = np.column_stack([a, b, spread, agreement, clipped, active])
    check(raw.shape == (n,12) and np.isfinite(raw).all() and b.max() <= .050001, "trust matrix")
    return raw, visual


def reference(x):
    check(x.shape == (1024,12), "trust fit only")
    return np.stack([x.mean(0), np.maximum(x.std(0), 1e-4)])


def normalize(x, sc):
    return np.clip((x-sc[0])/sc[1], -3., 3.).astype("f")


def events(d, visual, truth):
    def error(goal):
        diff = (goal-truth).reshape(-1,2,3)
        return np.linalg.norm(diff, axis=-1).max(-1)
    check(d.shape == visual.shape == truth.shape == (1024,6), "trust labels")
    return (error(visual) < error(d)).astype("f")[:,None]


@torch.inference_mode()
def generate(m, x, d, v):
    p = torch.sigmoid(m(torch.from_numpy(x)).double()).numpy().ravel()
    check(p.shape == (len(d),) and np.isfinite(p).all(), "invalid probability")
    return p, np.stack([d,v,d+p[:,None]*(v-d)], axis=1)


def replay(work, task, seed, training, teacher, meta):
    """Recompute all candidates without controller or evaluation labels."""
    stem = f"{task}_{seed}"
    info = json.loads((PREV/f"train_{stem}.json").read_bytes())
    check(info["teacher"] == fingerprint(teacher), "teacher digest")
    high, calibration, control = partition(work, task)
    low = calibration | control
    folds = {s:data(work, s, task, meta, training, teacher) for s in SUBSETS}
    fit = folds["new_fit"]
    check(fit["y"].shape == (6144,6) and all(folds[s]["y"] is None for s in SUBSETS[1:]),
          "evaluation labels")
    nets, out = {}, {}
    with np.load(PREV/f"goals_{stem}.npz",allow_pickle=False) as prior:
        for src in VISIONS:
            old = info["models"][src]
            path = PREV/f"{stem}_{src}.pt"
            check(digest(path) == old["file"] and old["steps"] == 800, "frozen visual weights")
            m = frozen.model(seed)
            m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            sc = frozen.scale(fit, high, src)
            check(np.array_equal(sc, prior[src+"_scale"]) and old["terminal"] == fingerprint(m),
                  "visual scale or parameters")
            nets[src] = (m.eval(),sc)
        for domain, tag in (("fit","new_fit"),("real","real_check"),("sim","new_check")):
            z = folds[tag]
            ix = low if domain == "fit" else slice(None)
            d, candidates, rates = z["anchor"][ix], [], []
            for src, (m,sc) in nets.items():
                x = frozen.design(z,sc,src)[ix]
                v = frozen.predict(m,x,d)
                rates.append((np.abs((frozen.visual(z,src)[ix]-sc[0])/sc[1])>3).mean(1))
                candidates.append(v)
                if domain != "fit":
                    check(np.array_equal(v, prior[domain+"_"+src]) and
                          np.array_equal(d, prior[domain+"_d"]) and
                          np.array_equal(z["ix"], prior[domain+"_rows"]), "archived estimates")
            if domain == "fit":
                check(sha(np.stack([d,*candidates],1)) == info["controller_goals"], "fit estimates")
            active = z["image"][ix,2,::16].mean(1)
            raw, visual = signals(z["d"][ix],d,np.stack(candidates,1),np.column_stack(rates),active)
            out[domain] = (raw,d,visual,z["ix"][ix])
    return out, calibration[low], control[low]


def optimize(m, x, y, order, binary):
    loss = nn.BCEWithLogitsLoss() if binary else nn.SmoothL1Loss()
    opt = torch.optim.AdamW(m.parameters(),lr=CFG["lr"],weight_decay=CFG["wd"],foreach=False)
    a, b = torch.from_numpy(x), torch.from_numpy(y)
    costs = []
    for ids in torch.from_numpy(order):
        opt.zero_grad(set_to_none=True)
        cost = loss(m(a.index_select(0,ids)), b.index_select(0,ids))
        cost.backward()
        opt.step()
        costs.append(cost.item())
    return np.mean(np.array(costs).reshape(-1,400),1).tolist()


def materialize(work, stem, key, seed, x, y, records, mode):
    gate = key == "confidence"
    factory = confidence if gate else control13.make
    n, width, k, steps, params = (1024,12,1,800,13) if gate else (9216,68,6,2000,8966)
    order = plan(seed, n)[:CFG["confidence_steps" if gate else "control_steps"]]
    check(x.shape == (n,width) and y.shape == (n,k) and x.dtype == y.dtype == np.float32 and
          np.isfinite(x).all() and np.isfinite(y).all() and order.shape == (steps,256),
          "training inputs")
    m = factory(seed)
    check(sum(p.numel() for p in m.parameters()) == params, "capacity")
    facts = dict(features=sha(x), labels=sha(y), order=sha(order), initial=fingerprint(m),
                 samples=order.size, parameters=params, steps=steps)
    path = work/f"{stem}_{key}.pt"
    if mode == "pilot":
        return m.eval()
    if mode == "train":
        costs = optimize(m, x, y, order, gate)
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
    truth = training["x"][rows[cal]+20][:,XYZ].astype(float)
    y = events(d[cal],visual[cal],truth)
    prior = float(y.mean(dtype=float))
    check(0 < prior < 1 and ctrl.sum() == 1024, "calibration sample")
    model = materialize(work,stem,"confidence",seed,normalize(raw[cal],sc),y,models,mode)
    p, goals = generate(model,normalize(raw[ctrl],sc),d[ctrl],visual[ctrl])
    a, b, labels = control13.examples(training,seed,task,scaler(training),teacher,rows[ctrl],goals,p)
    check(np.array_equal(a[:,:67],b[:,:67]) and not a[:,67].any() and b[:,67].any(),
          "isolated confidence intervention")
    for key, x in (("blind",a),("adaptive",b)):
        materialize(work,stem,key,seed,x,labels,models,mode)
    meta_record = dict(task=task,seed=seed,teacher=fingerprint(teacher),prior=prior,
                       scale=sha(sc),confidence_rows=sha(rows[cal]),controller_rows=sha(rows[ctrl]),
                       probabilities=sha(p),controller_goals=sha(goals))
    out = dict(prior=np.array(prior), scale=sc)
    for dom in ("sim","real"):
        features, origin, v, idx = z[dom]
        p, generated = generate(model,normalize(features,sc),origin,v)
        out[dom+"_p"], out[dom+"_rows"] = p, idx
        for j,key in enumerate(("d","visual","fused")):
            out[dom+"_"+key] = generated[:,j]
    if mode == "pilot":
        print("pilot", task, len(rows), "windows, no updates")
        return
    check(set(models) == set(MODELS) and all(models["blind"][k] == models["adaptive"][k]
          for k in ("initial","order","labels","steps","parameters","samples")), "paired fit")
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
        tasks[task] = dict(priors=priors, confidence=1024, control=1024)
        print("replayed",task, len(priors)*3,"models")
    with (work/"training.json").open("x",encoding="utf8") as f:
        json.dump(dict(tasks=tasks,heads=63,steps=100800),f,allow_nan=False)


if __name__ == "__main__":
    setup()
    meta, old = upstream()
    work, task, seed = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
    unit(work,task,seed,meta,old,cache(task,"new_fit",meta),"train")
    print(task,seed,"800 + 2000 + 2000 updates")
