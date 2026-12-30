"""A-F direct endpoint prediction. No learned components imported into the six fits."""
from dataclasses import replace
from pathlib import Path
import sys
import json
import numpy as np
import torch
from torch.nn import functional as F

from base20 import (ROOT, CFG, TASKS, SEEDS, MODELS, PREV, CACHE, bounds, check,
                    digest, save_npz)
from base10 import upstream, cache
from train05 import setup, fingerprint
from train11 import sha
from interface20 import encode, goal
import shots20

XYZ = [0,1,2,7,8,9]
VIEWS = ("state","grid","object")


def observation(work, task, tag, dataset):
    directory = shots20.CACHE if tag=="real_fit" else CACHE
    with np.load(directory/f"{task}_{tag}.npz",allow_pickle=False) as data:
        ix = data["rows"]
        bounds(ix,dataset["sizes"])
        if tag=="real_fit":
            grid = data["baseline"][:,0]
        else:
            with np.load(work/f"frames_{task}_{tag}.npz",allow_pickle=False) as f:
                select = np.searchsorted(f["rows"],ix)
                check(all(np.array_equal(f[k][select],data[k]) for k in ("rows","episode","frame")),
                      "wrong frame identity")
                grid = f["x"][select,0]
        start = np.r_[0,dataset["sizes"].cumsum()[:-1]]
        local = ix-start[np.searchsorted(start,ix,side="right")-1]+2
        check(np.array_equal(local,data["frame"]), "timestamp mismatch")
        take = slice(768) if tag.endswith("_fit") else slice(None)
        state = encode(dataset["x"][ix[take]],data["episode"][take],local[take],grid[take],
                       data["tracks"][take],data["boxes"][take],data["links"][take],
                       tag.startswith("new"))
        return ix[take],state


def design(state):
    return np.stack([state.design(k) for k in VIEWS])


def sample(work,task,tag,dataset):
    check(tag in ("new_fit","real_fit"),"training partition")
    ix,obs = observation(work,task,tag,dataset)
    check(len(ix)==768 and np.all(np.unique(obs.episode,return_counts=True)[1]==64)
          and len(set(ix))==768,"matched fit support")
    truth = dataset["x"][ix+20][:,XYZ].astype(float)
    return obs,truth,sha(ix)


def perturb(obs, seed):
    from control16 import augment, history
    from coords03 import geometry
    # Invert wrapped dq instead of borrowing any previous row at episode boundaries.
    x = obs.robot
    prior = x.copy()
    prior[:,14:26] -= x[:,40:]
    offsets = tuple(z[np.arange(len(x))*3+np.arange(len(x))%3] for z in history(len(x),seed))
    shifted = augment(x,prior,offsets,geometry())
    shift = np.linalg.norm((shifted[:,XYZ]-x[:,XYZ]).reshape(-1,2,3),axis=2).max(1)
    check(np.isfinite(shift).all() and shift.min()>0, "missing simulated deviation")
    return replace(obs,robot=shifted),float(1000*shift.mean())


def schedule(key,seed):
    # One paired schedule. Each group sees the same row positions, modalities and batch order.
    steps,batch = 800,256
    rng = np.random.default_rng(seed)
    rows = rng.integers(768,size=(steps,batch))
    views = rng.integers(3,size=(steps,batch))
    slots = np.arange(steps*batch).reshape(steps,batch)
    if key=="C":
        sim = slots%2==0
    elif key=="D":
        sim = slots%5==0
    elif key=="E":
        sim = slots<400*batch
    elif key=="F":
        sim = slots>=640*batch
    else:
        check(key in ("A","B"),"unknown recipe")
        sim = np.full_like(rows,key=="B",dtype=bool)
    check(sim.sum()==CFG["sim_steps"][key]*batch,"domain presentations")
    return rows,views,sim


def batch(key,seed,domains):
    rows,views,sim = schedule(key,seed)
    maps, ys, indices = [],[],np.zeros_like(rows)
    counts,exposure = {},{}
    for domain,mask in (("real",~sim),("sim",sim)):
        counts[domain] = int(mask.sum())
        exposure[domain] = 0
        if not counts[domain]:
            continue
        obs,y = domains["recovery" if domain=="sim" and key=="F" else domain]
        seen = obs.episode[rows[mask]]
        exposure[domain] = len(set(seen.tolist()))
        check(exposure[domain]==12 and len(set(rows[mask]))==768,"sampling coverage")
        indices[mask] = len(maps)*2304+views[mask]*768+rows[mask]
        maps.append(design(obs).reshape(2304,247))
        delta = ((y-obs.robot[:,XYZ])/.1).astype("f")
        ys.append(np.tile(delta,(3,1)))
    return (np.vstack(maps),np.vstack(ys),indices,
            dict(presentations=counts,episodes=exposure,schedule=sha(np.stack([rows,views])),
                 mask=sha(sim),views=np.bincount(views.ravel()).tolist()))


def model(seed):
    torch.manual_seed(seed)
    nn = torch.nn
    return nn.Sequential(nn.Linear(247,32), nn.SiLU(), nn.Linear(32,6))


def materialize(work,stem,key,seed,domains,records,mode):
    x,y,order,sampling = batch(key,seed,domains)
    steps,factory,cap,pairs = CFG["steps"],model,8134,1
    check(x.shape[1]==247 and y.shape==(len(x),6),"training shape")
    check(x.dtype == y.dtype == np.float32 and np.isfinite(x).all() and np.isfinite(y).all()
          and order.shape == (steps,256//pairs), "training inputs")
    m = factory(seed)
    params = sum(p.numel() for p in m.parameters())
    check(params == cap, "capacity")
    facts = dict(**sampling, features=sha(x), labels=sha(y), order=sha(order), initial=fingerprint(m),
                 samples=order.size*pairs, parameters=params, steps=steps)
    path = work/f"{stem}_{key}.pt"
    if mode == "pilot":
        test = F.smooth_l1_loss(m(torch.from_numpy(x[:8])),torch.from_numpy(y[:8]))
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
            cost = F.smooth_l1_loss(m(a.index_select(0,ids)), b.index_select(0,ids))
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



def unit(work, task, seed, meta, training, mode):
    check(mode in ("pilot","train","audit") and task in TASKS and seed in SEEDS, "unit")
    stem = f"{task}_{seed}"
    path = work/f"train_{stem}.json"
    rec = json.loads(path.read_bytes()) if mode == "audit" else dict(models={})
    models = rec["models"]
    real,yr,ir = sample(work,task,"real_fit",cache(task,"real_fit",meta))
    sim,ys,si = sample(work,task,"new_fit",training)
    noisy,shift = perturb(sim,seed)
    domains = dict(real=(real,yr),sim=(sim,ys),recovery=(noisy,ys))
    nets = {}
    for key in MODELS:
        pool = {"real":domains["real"]} if key=="A" else {"sim":domains["sim"]} if key=="B" else domains
        nets[key] = materialize(work,stem,key,seed,pool,models,mode)

    # The prior is read only after fitting all six models. It is used solely for archived comparisons.
    previous = json.loads((PREV/f"train_{stem}.json").read_bytes())
    meta_record = dict(task=task, seed=seed, fixed=previous["fixed"], real=ir, sim=si,
                       shift_mm=shift, disturbed=sha(noisy.robot), sim_episodes=sha(sim.episode),
                       real_episodes=sha(real.episode))
    out = {}
    with np.load(PREV/f"goals_{stem}.npz",allow_pickle=False) as archive, torch.no_grad():
        for dom,tag in (("sim","new_check"),("real","real_check")):
            idx,obs = observation(work,task,tag,cache(task,tag,meta))
            k = dom+"_"
            for name in ("rows","visual","d"):
                out[k+name] = archive[k+name]
            check(np.array_equal(out[k+"rows"],idx),"historical target ordering")
            for name,net in nets.items():
                probe = ("state","grid","object") if name=="A" else (
                        ("state","object") if name=="E" else ("object",))
                for view in probe:
                    pred = net(torch.from_numpy(obs.design(view))).numpy()
                    suffix = "" if view=="object" else "_"+view
                    out[k+name+suffix] = goal(obs.robot[:,XYZ].astype(float),pred)
    if mode=="pilot":
        print("pilot",task,"six recipes, no updates")
        return
    check(set(models)==set(MODELS) and all(len({models[key][field] for key in MODELS})==1
          for field in ("initial","schedule","steps","parameters")), "comparability")
    check(len({models[k]["terminal"] for k in MODELS})==6, "ineffective treatment")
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
    return shift


def audit(work):
    setup()
    meta,_ = upstream()
    tasks = {}
    from runner import load
    from study20 import shots
    import appearance20
    source = load(work/"source.json")
    check(shots()==load(work/"shots.json")==source["shots"] and
          appearance20.measure()==source["appearance"],"input audit")
    for task in TASKS:
        training = cache(task,"new_fit",meta)
        shifts = [unit(work,task,s,meta,training,"audit") for s in SEEDS]
        tasks[task] = dict(shift=shifts)
        print("replayed",task,len(shifts)*6,"models")
    with (work/"training.json").open("x",encoding="utf8") as f:
        json.dump(dict(tasks=tasks,tracks=source["tracks"],appearance=source["appearance"],
                       shots=source["shots"],heads=126,steps=100800),f,allow_nan=False)


if __name__ == "__main__":
    setup()
    meta,_ = upstream()
    work,task,seed = Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3])
    unit(work,task,seed,meta,cache(task,"new_fit",meta),"train")
    print(task,seed,"6 x 800 updates")
