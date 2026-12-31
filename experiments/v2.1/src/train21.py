"""Coupled sampling for nested real-data curves with exact per-domain exposure."""
from pathlib import Path
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from base21 import (CFG, PREV, TASKS, SEEDS, MODELS, SOURCES, SCALES, bounds, check,
                    digest, save_npz)
from base10 import upstream, cache
from train05 import setup, fingerprint
from train11 import sha
from interface20 import encode, goal
from train20 import XYZ, model, design, observation
import shots21


def fit_data(work,task,tag,meta):
    check(tag in ("real_fit","new_fit"),"fit scope")
    z = cache(task,tag,meta)
    if tag=="real_fit":
        with np.load(shots21.CACHE/f"{task}_real_fit.npz",allow_pickle=False) as f:
            ix = f["rows"]
            bounds(ix,z["sizes"])
            ends = z["sizes"].cumsum()
            local = ix-np.r_[0,ends[:-1]][np.searchsorted(ends,ix,side="right")]+2
            check(np.array_equal(local,f["frame"]),"episode clock")
            obs = encode(z["x"][ix],f["episode"],local,f["baseline"][:,0],
                         f["tracks"],f["boxes"],f["links"],False)
    else:
        ix,obs = observation(work,task,tag,z)
    n = 48 if tag=="real_fit" else 12
    id_blocks = obs.episode.reshape(n,64)
    check(np.all(id_blocks==id_blocks[:,:1]) and len(set(id_blocks[:,0]))==n and
          len(np.unique(ix))==64*n, "whole trajectory support")
    matrix = design(obs)
    # Future coordinates are read only for the supervised response.
    truth = z["x"][ix+20][:,XYZ].astype(float)
    target = ((truth-obs.robot[:,XYZ])/.1).astype("f")
    check(matrix.shape==(3,n*64,247) and target.shape==(n*64,6)
          and np.isfinite(matrix).all() and np.isfinite(target).all(), "matrix")
    return matrix,target,ix


def stream(seed,n,domain,count):
    """Shuffle complete passes before allowing repetition. Pair views across scales."""
    rng = np.random.default_rng([seed,domain,21])
    indices = np.concatenate([rng.permutation(64*n) for _ in range((count+64*n-1)//(64*n))])
    views = np.random.default_rng([seed,domain,22]).integers(3,size=count)
    return np.stack([np.full(count,domain),indices[:count],views],1)


def schedule(seed,n):
    check(n in SCALES,"unexpected scale")
    a = stream(seed,n,0,102400)
    r = a[:51200]
    sim = stream(seed,12,1,51200)
    c = np.stack((r,sim),axis=1).reshape(-1,3)
    e = np.vstack((sim,r))
    return dict(R=r,A=a,C=c,E=e)


def matrix(rows,n,real,sim=None):
    domain,idx,views = rows.T
    check(np.isin(domain,(0,1)).all() and np.isin(views,(0,1,2)).all(), "schedule")
    x = np.empty((len(rows),247),"f")
    y = np.empty((len(rows),6),"f")
    info = dict(episodes={},presentations={},sequence={},origins={})
    for j,(key,data,size) in enumerate((("real",real,n),("sim",sim,12))):
        mask = domain==j
        used = idx[mask]
        info["presentations"][key] = len(used)
        info["episodes"][key] = len(set((used//64).tolist()))
        info["sequence"][key] = sha(rows[mask])
        if not len(used):
            continue
        check(data is not None and np.array_equal(np.unique(used),np.arange(64*size)),
              "insufficient coverage or out-of-scope row")
        features,target,origin = data
        x[mask] = features[views[mask],used]
        y[mask] = target[used]
        info["origins"][key] = sha(origin[:64*size])
    steps = len(rows)//256
    check(steps in (200,400) and len(rows)==steps*256 and x.dtype==y.dtype==np.float32,
          "training budget")
    info.update(steps=steps,samples=len(rows),features=sha(x),labels=sha(y),order=sha(rows))
    return torch.from_numpy(x).view(steps,256,247),torch.from_numpy(y).view(steps,256,6),info


def paired(streams):
    r,a,c,e = [streams[k] for k in "RACE"]
    check(np.array_equal(a[:51200],r) and np.array_equal(r,c[::2]) and
          np.array_equal(r,e[51200:]) and np.array_equal(e[:51200],c[1::2]) and
          not a[:,0].any() and np.all(e[:51200,0]==1), "different exposures")


def restore(path,seed,facts):
    check(path.resolve()==path and digest(path)==facts["file"],"weight artifact")
    net = model(seed)
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    check(fingerprint(net)==facts["terminal"],"weight hash")
    return net.eval().requires_grad_(False)


def trial(work,stem,seed,n,kind,streams,domains,mode,models):
    m = model(seed)
    start = fingerprint(m)
    count = sum(p.numel() for p in m.parameters())
    check(count==8134, "capacity")
    names = ("R","A") if kind=="A" else (kind,)
    x,y,full = matrix(streams[kind],n,domains[0],None if kind=="A" else domains[1])
    meta = {kind:full}
    if kind=="A":
        meta["R"] = matrix(streams["R"],n,domains[0])[2]
    if mode=="pilot":
        loss = F.smooth_l1_loss(m(x[0]),y[0])
        loss.backward()
        check(all(p.grad is not None and torch.isfinite(p.grad).all() and torch.any(p.grad)
                  for p in m.parameters()) and fingerprint(m)==start, "pilot")
        return {letter+str(n): m.eval() for letter in names}
    if mode=="train":
        opt = torch.optim.AdamW(m.parameters(),lr=CFG["lr"],weight_decay=CFG["wd"],foreach=False)
        loss = []
        for step,(a,b) in enumerate(zip(x,y,strict=True),1):
            opt.zero_grad(set_to_none=True)
            err = F.smooth_l1_loss(m(a),b)
            err.backward()
            opt.step()
            loss.append(err.item())
            if step==400 or (kind=="A" and step==200):
                letter = kind if step==400 else "R"
                name = letter+str(n)
                path = work/f"{stem}_{name}.pt"
                with path.open("xb") as file:
                    torch.save(m.state_dict(),file)
                models[name] = dict(**meta[letter],parameters=count,initial=start,terminal=fingerprint(m),
                    file=digest(path),loss=np.mean(np.array(loss).reshape(-1,100),axis=1).tolist(),
                    updates=0 if letter=="R" else step)
    result = {}
    for letter in names:
        name = letter+str(n)
        rec = models[name]
        check(all(rec[k]==v for k,v in meta[letter].items()) and rec["parameters"]==count and
              rec["initial"]==start!=rec["terminal"] and len(rec["loss"])==rec["steps"]//100
              and np.isfinite(rec["loss"]).all() and rec["updates"]==(0 if letter=="R" else 400),
              "frozen optimizer evidence")
        result[name] = restore(work/f"{stem}_{name}.pt",seed,rec)
    if kind=="A":
        check(models[f"R{n}"]["loss"]==models[f"A{n}"]["loss"][:2],"checkpoint drift")
    return result


def unit(work,task,seed,meta,mode):
    check(mode in ("pilot","train","audit") and task in TASKS and seed in SEEDS, "unit")
    stem = f"{task}_{seed}"
    path = work/f"train_{stem}.json"
    models = json.loads(path.read_bytes())["models"] if mode=="audit" else {}
    domains = [fit_data(work,task,t,meta) for t in ("real_fit","new_fit")]
    nets = {}
    for n in SCALES:
        streams = schedule(seed,n)
        paired(streams)
        for k in "ACE":
            nets.update(trial(work,stem,seed,n,k,streams,domains,mode,models))
    check(tuple(nets)==MODELS,"all models")
    info = json.loads((PREV/f"train_{stem}.json").read_bytes())
    for k in "ABCE":
        nets["old"+k] = restore(PREV/f"{stem}_{k}.pt",seed,info["models"][k])
    out = {}
    with np.load(PREV/f"goals_{stem}.npz",allow_pickle=False) as old,torch.no_grad():
        for dom,tag in (("real","real_check"),("sim","new_check")):
            ix,obs = observation(work,task,tag,cache(task,tag,meta))
            x = torch.from_numpy(obs.design("object"))
            out[dom+"_rows"] = ix
            check(np.array_equal(ix,old[dom+"_rows"]), "historical check origins")
            for name in SOURCES:
                pred = nets[name](x).numpy()
                value = goal(obs.robot[:,XYZ].astype(float),pred)
                out[dom+"_"+name] = value
                if name.startswith("old"):
                    check(np.array_equal(value,old[dom+"_"+name[-1]]),"V2.0 replay")
    if mode=="pilot":
        print(task,"pilot and four V2.0 weight replays, zero updates")
        return
    check(set(models)==set(MODELS) and len({v["initial"] for v in models.values()})==1 and
          len({v["terminal"] for v in models.values()})==16 and
          sum(v["updates"] for v in models.values())==4800, "paid updates")
    evidence = dict(models=models,task=task,seed=seed,steps=4800)
    dest = work/f"goals_{stem}.npz"
    if mode=="audit":
        check(evidence==json.loads(path.read_bytes()),"training metadata")
        with np.load(dest,allow_pickle=False) as file:
            check(set(file.files)==set(out) and all(np.array_equal(file[k],v) for k,v in out.items()),
                  "prediction replay")
    else:
        save_npz(dest,**out)
        with path.open("x",encoding="utf8") as f:
            json.dump(evidence,f,allow_nan=False)
    check(not torch.cuda.is_initialized(),"CPU only")


def audit(work):
    from runner import load,write
    from study21 import shots
    import bridge21
    setup()
    meta,_ = upstream()
    source = load(work/"source.json")
    check(shots()==source["shots"]==load(work/"shots.json"),"roster drift")
    bridge = bridge21.measure()
    check(bridge==load(work/"bridge.json"),"network replay mismatch")
    for task in TASKS:
        for seed in SEEDS:
            unit(work,task,seed,meta,"audit")
        print("replayed",task,84,"fits, 28 midpoints, 28 historic weights")
    write(work/"training.json",dict(heads=252,snapshots=84,steps=100800,bridge=bridge,
                                   shots=source["shots"]))


if __name__=="__main__":
    setup()
    meta,_ = upstream()
    work,task,seed = Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3])
    unit(work,task,seed,meta,"train")
    print(task,seed,"12 x 400 updates, 4 intermediate snapshots")
