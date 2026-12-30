"""Read only the frozen real-fit sample. No labels, policies, or score inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from base11 import ROOT, TASKS, SUBSETS, check, digest, midpoint
import tracks19 as tracks

CACHE = ROOT/".sim-work/cache/sim20_interface_01"
PREV = ROOT/".sim-work/runs/sim19_value_01_verify"
STATE = "c00f375aa99c2f873542b673f58a3cb349e823369793c6cc6b1d2427c45b11e2"
SHOTS, WINDOWS = 12, 64


def fit_ids(task, allowed, check_ids, seed, stride):
    """Apply V0.3 ordering to the one real cell, then reconcile the complement."""
    check(task in TASKS and len(set(allowed))==len(allowed) and stride>1, "fit population")
    order = sorted(allowed,key=lambda i:hashlib.sha256(f"{seed}/{task}/real/{i}".encode()).digest())
    fit = [i for rank,i in enumerate(order,1) if rank%stride]
    check(order[stride-1::stride]==list(check_ids) and not set(fit).intersection(check_ids)
          and set(fit).union(check_ids)==set(allowed), "check leakage or order drift")
    return fit


def select(ids, sizes):
    check(len(ids)==len(sizes)==len(set(ids)) and sizes.ndim==1 and sizes.dtype.kind=="i"
          and np.all(sizes>0), "cache order or lengths")
    take = midpoint(len(ids),SHOTS)
    ends = sizes.cumsum()
    offsets = np.concatenate([midpoint(int(sizes[j])-20,WINDOWS) for j in take])
    seq = np.repeat(take,WINDOWS)
    ix = (ends-sizes)[seq]+offsets
    frames = offsets+2
    check(np.all(np.diff(ix)>0) and np.all(ix+20<ends[seq]) and
          np.all(frames>=2) and np.all(frames+20<sizes[seq]+22), "episode boundary")
    return dict(rows=ix,frame=frames,episode=np.asarray(ids)[seq],lengths=sizes[seq]+23)


def historical(task, check_ids):
    """All seeds shared this V1.9 roster. Check identity and content, not just names."""
    from science10 import read, verified
    state = read(verified(PREV/"state.json",STATE))
    check(state["status"]=="PASS","V1.9 receipt")
    outputs = state["completed"]["pilot"]["outputs"]
    names,hashes = set(),set()
    for t in TASKS:
        for tag in SUBSETS:
            p = PREV/f"frames_{t}_{tag}.npz"
            with np.load(verified(p,outputs[str(p)]),allow_pickle=False) as z:
                if (t,tag)==(task,"real_check"):
                    check(np.array_equal(z["episode"],check_ids),"V1.9 check partition")
                names.update(z["names"].tolist())
                hashes.update(z["sha256"].tolist())
    check(len(names)==len(hashes)==927,"prior clip count")
    return names,hashes


def roster(task):
    """Check all memberships and revisions before opening the first camera file."""
    from frames11 import INPUTS, META, REAL, membership
    from science10 import FOLDERS, read, split_ids, verified
    check(task in TASKS,"task")
    info = read(verified(ROOT/"v05/data/inputs.json",INPUTS))
    # Reconstruct the full pinned partition digest, including all simulation cells.
    check_ids,_,base,folder,_ = membership(task,"real_check")
    cfg = read(ROOT/"v03/configs/v03.json")
    cfg01 = read(ROOT/"configs/v01.json")
    main = Path(os.path.expandvars(cfg01["main"])).expanduser().resolve()
    train = split_ids(read(verified(main/"artifacts/v01/split.json",
                                    info["references"]["split"]))["partitions"])
    allowed = train if task=="blocks" else range(cfg["counts"]["real"][list(FOLDERS).index(task)])
    ids = fit_ids(task,allowed,check_ids,cfg["seed"],cfg["check_every"])
    check(task!="blocks" or set(ids)<=set(train),"non-training block")
    spec = info["sets"][task+"_real_fit"]
    file = ROOT/"v05/cache"/(task+"_real_fit.npz")
    with np.load(verified(file,spec["sha256"]),allow_pickle=False) as f:
        sizes = f["sizes"]
    check(len(ids)==spec["episodes"] and sizes.sum()==spec["windows"],"V0.5 fit scope")
    meta = base/"real"/folder/"meta/episodes.jsonl"
    lengths = {r["episode_index"]:r["length"] for r in
               map(json.loads,verified(meta,META[task]).read_bytes().splitlines())}
    check(np.array_equal([lengths[i] for i in ids],sizes+22),"V0.5 order")
    rec = select(ids,sizes)
    excluded_names,excluded_hashes = historical(task,check_ids)
    names,hashes = [],[]
    for i in rec["episode"][::WINDOWS]:
        check(i in ids and i not in check_ids,"unapproved camera")
        name = f"real/{folder}/videos/chunk-000/observation.images.faceImg/episode_{i:06d}.mp4"
        stamp = base/".cache/huggingface/download"/(name+".metadata")
        check(stamp.resolve()==stamp and stamp.is_relative_to(base) and
              (base/name).resolve()==base/name and (base/name).is_relative_to(base),"linked camera")
        revision,h = stamp.read_text().splitlines()[:2]
        check(revision==REAL and len(h)==64 and set(h)<=set("0123456789abcdef"),"camera revision")
        names.append(name)
        hashes.append(h)
    check(len(set(names))==len(set(hashes))==SHOTS and not excluded_names.intersection(names)
          and not excluded_hashes.intersection(hashes),"repeated camera")
    rec.update(names=np.repeat(names,WINDOWS),sha256=np.repeat(hashes,WINDOWS))
    return rec,base


def version():
    return digest(Path(__file__))+"_"+tracks.signature()


def token(rec,chunk):
    return tracks.checksum(dict(version=version(),**{k:v[chunk] for k,v in rec.items()}))


def create(task, dest):
    rec,base = roster(task)
    pieces = []
    for j in range(SHOTS):
        lo = j*WINDOWS
        ix = slice(lo,lo+WINDOWS)
        path = CACHE/"parts"/dest.stem/f"{j}.npz"
        key = token(rec,ix)
        if path.exists():
            fields = tracks.read(path)
            check(fields.pop("token").item()==key,"stale shot")
        else:
            p = base/str(rec["names"][lo])
            check(p.resolve()==p,"indirect camera")
            data = p.read_bytes()
            check(hashlib.sha256(data).hexdigest()==rec["sha256"][lo],"changed video")
            fields = tracks.decode(data,rec["frame"][ix],int(rec["lengths"][lo]))
            tracks.save(path,dict(**fields,token=key))
        pieces.append(fields)
        print(task,"real_fit",j+1,"/",SHOTS,flush=True)
    out = {k:np.concatenate([f[k] for f in pieces]) for k in ("tracks","boxes","baseline")}
    static,motion,links = (np.stack(a) for a in zip(*(tracks.features(x) for x in out["tracks"])))
    tracks.save(dest,dict(**out,**rec,version=version(),static=static,motion=motion,links=links))


def verify(x,rec):
    n = SHOTS*WINDOWS
    expected = set(rec)|{"version","baseline","tracks","boxes","static","motion","links"}
    check(set(x)==expected and all(np.array_equal(x[k],v) for k,v in rec.items()),"shot manifest")
    t,b,a = x["tracks"],x["boxes"],x["baseline"]
    check(t.shape==(n,3,12,16) and b.shape==(n,3,12,4) and b.dtype==np.float32
          and a.shape==(n,3,192) and a.dtype==np.float32 and np.isfinite(a).all()
          and np.abs(a).max()<=1.00001 and np.array_equal(t[:,2].reshape(n,192),a[:,2]),
          "frame association")
    check(np.isfinite(b).all() and b.min()>=0 and b.max()<=1 and
          np.allclose(b[...,2:]-b[...,:2],t[...,3:5],atol=1e-7,rtol=0)
          and (b[...,:2]<=t[...,1:3]).all() and (t[...,1:3]<=b[...,2:]).all()
          and not b[t[...,0]==0].any(),"boxes")
    for k,arr in zip(("static","motion","links"),zip(*(tracks.features(a) for a in t))):
        compare = np.stack(arr)
        check(compare.dtype==x[k].dtype and np.array_equal(compare,x[k]), "shot replay "+k)


def validate(task):
    rec,_ = roster(task)
    x = tracks.read(CACHE/f"{task}_real_fit.npz")
    check(x["version"].item()==version(),"extractor fingerprint")
    verify(x,rec)
    return dict(**x,summary=dict(n=SHOTS*WINDOWS,episodes=SHOTS,
                empty=int((x["tracks"][:,2,:,0].sum(1)==0).sum()),
                unmatched=int((x["links"][:,1]<0).all(axis=1).sum())))


if __name__=="__main__":
    import fcntl
    cli = argparse.ArgumentParser()
    cli.add_argument("task",choices=TASKS)
    task = cli.parse_args().task
    check(CACHE.resolve()==CACHE,"shot root")
    CACHE.mkdir(exist_ok=True,parents=True)
    dest = CACHE/f"{task}_real_fit.npz"
    with (CACHE/"extract.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not dest.exists():
            create(task,dest)
        print(task,json.dumps(validate(task)["summary"]),flush=True)
