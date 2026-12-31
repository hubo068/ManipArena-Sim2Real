"""Construct targets independently of policy tensors. Frame numbers are episode-local."""
from pathlib import Path
import io
import json
import hashlib

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from images22 import CACHE, TASKS, CAMS, ROOT, FOLDS, LENGTH, WINDOWS, roster, signature
from ports211 import jaw, require
import object22

HERE = Path(__file__).resolve().parents[1]
CFG = json.loads((HERE/"configs/v22.json").read_bytes())
SEEDS = CFG["seeds"]
H = np.array([2,10,20])
S = np.array([.1,.1,.1,.5,.5,.5,1.])
cv2.setNumThreads(1)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf8") as f:
        f.write(data if isinstance(data,str) else json.dumps(data,sort_keys=True,allow_nan=False))


def save(path,arrays):
    with path.open("xb") as f:
        np.savez(f,**arrays)


def load(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def record(row):
    stem = CACHE/row["key"]
    receipt = read(stem.with_suffix(".json"))
    path = stem.with_suffix(".npz")
    require(receipt["version"]==signature(row) and receipt["sha"]==sha(path),"source receipt")
    return load(path)


def pool(frames):
    return np.stack([cv2.resize(a,(4,3),interpolation=cv2.INTER_AREA).reshape(-1)
                     for a in frames]).astype(float)/127.5-1


def target(start, later, sim):
    current = start.reshape(-1,1,2,7)
    y = later.reshape(len(start),-1,2,7)
    out = y-current
    R = lambda a: Rotation.from_euler("xyz",a[...,3:6].reshape(-1,3)).as_matrix().reshape(*a.shape[:-1],3,3)
    rot = R(y)@R(current).swapaxes(-1,-2)
    out[...,3:6] = Rotation.from_matrix(rot.reshape(-1,3,3)).as_rotvec().reshape(*y.shape[:-1],3)
    out[...,6] = jaw(y[...,6],"sim" if sim else "real")
    return out


def inputs(c,sim,tracks):
    t,x = c["t"],c["x"]
    q = x[t-int(sim)][:,np.r_[14:20,21:27]]
    hist = c["action"][t[:,None]+np.arange(-5,0)]
    require(np.array_equal(hist[:,-1],x[t,:14]),"not an issued history")
    # Only previous rows. Express past poses relative to the last measured state.
    previous = target(x[t,:14],hist,sim)/S
    ee = x[t,:14].reshape(-1,2,7).copy()
    ee[...,:3] /= .25
    ee[...,6] = jaw(ee[...,6],"sim" if sim else "real")
    arms = np.column_stack([ee.reshape(len(t),14),q,previous.reshape(len(t),70)])
    grid = []
    for k,cam in enumerate(CAMS):
        indices = t[:,None]+[-2,0]
        j = indices//2 if k==0 else np.searchsorted(c["wrist_at"],indices)
        if k:
            require(np.array_equal(c["wrist_at"][j],indices),"wrist alignment")
        a,b = (pool(c[cam][u]) for u in j.T)
        grid.append(np.column_stack((b,b-a)))
    obs = np.column_stack([arms,*grid,tracks["object"][t//2].reshape(len(t),32)])
    require(obs.shape==(len(t),344) and np.isfinite(obs).all(),"input values")
    return dict(obs=obs.clip(-5,5).astype("f"),history=hist,q=q)


def episode(c,sim,probe=False):
    x,t = c["x"],c["t"]
    tracks = object22.extract(c[CAMS[0]])
    obs = inputs(c,sim,tracks)
    if probe:
        # Recompute the complete sensor prefix after cutting off every future field.
        i = int(t[0])
        short = {k:v.copy() for k,v in c.items()}
        short["t"] = t[:1]
        short["x"] = x[:i+1]
        short["action"] = c["action"][:i]
        take = c["wrist_at"]<=i
        for key in ("wrist_at",*CAMS[1:]):
            short[key] = c[key][take]
        short[CAMS[0]] = c[CAMS[0]][:i//2+1]
        tr = object22.extract(short[CAMS[0]])
        require(np.array_equal(inputs(short,sim,tr)["obs"][0],obs["obs"][0])
                and np.array_equal(tr["ids"],tracks["ids"][:len(tr["ids"])]),"future information")
    objects,ids = tracks["object"],tracks["ids"]
    labels = [object22.future(objects,ids,a,a+h) for a in t//2 for h in H//2]
    rel,mask = [np.stack(v).reshape(len(t),3,10) for v in zip(*labels)]
    sg = target(x[t,:14],x[t[:,None]+H,:14],sim)
    y = c["action"][t[:,None]+np.arange(5)]
    pkt = target(x[t,:14],y,sim)
    image = pool(c[CAMS[0]][((t[:,None]+H)//2).ravel()]).reshape(len(t),3,36)
    require(np.array_equal(y[:,1],x[t+2,:14]) and np.allclose(pkt[:,1],sg[:,0]),"0.1 s mismatch")
    return dict(**obs,sim=np.asarray(sim),objects=objects,ids=ids,rel=rel,mask=mask,
                sg=sg,packet=pkt,visual=image,visible=objects[t//2,:,0])


FIELDS = ("obs","sg","packet","rel","mask","visual","visible")


def materialize(w,task,rows,verify=False):
    import independent22
    result,err = {},0.
    for tag,n in zip(FOLDS,LENGTH,strict=True):
        items = []
        for row in rows:
            if row["task"]!=task or row["tag"]!=tag:
                continue
            c = record(row)
            z = episode(c,tag=="new_fit",probe=not items)
            if verify:
                err = max(err,independent22.validate(c,z))
            items.append({k:z[k] for k in FIELDS})
        require(len(items)==n,"population")
        for k in FIELDS:
            result[tag+"_"+k] = np.concatenate([item[k] for item in items])
    dest = w/(task+".npz")
    if verify:
        old = load(dest)
        require(old.keys()==result.keys() and all(np.array_equal(old[k],v) for k,v in result.items()),
                "supervision changed")
    else:
        save(dest,result)
    return err


def subset(data,tag):
    return {k:data[tag+"_"+k] for k in FIELDS}


def coverage(data):
    out = {}
    for tag in FOLDS:
        z = subset(data,tag)
        out[tag] = dict(windows=len(z["obs"]),visible=int(z["visible"].sum()),
                        matched=z["mask"][:,:,0:8:2].sum((0,2)).astype(int).tolist(),
                        pairs=z["mask"][:,:,8].sum(0).astype(int).tolist())
    return out
