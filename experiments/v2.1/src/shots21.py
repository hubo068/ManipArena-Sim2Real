"""Read only the frozen real-fit sample. No labels, policies, or score inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from base11 import ROOT, TASKS, SUBSETS, check, digest, midpoint
import tracks19 as tracks
import shots20 as prior
from shots20 import fit_ids, historical

CACHE = ROOT/".sim-work/cache/sim21_scale_01"
PREV = ROOT/".sim-work/runs/sim20_interface_01_verify"
STATE = "99a3190b1373d180c638a28c896ce51895db374d018e5a0fc5b65bb5d2a5de56"
SHOTS, WINDOWS = 48, 64


def select(ids, sizes):
    check(len(ids)==len(sizes)==len(set(ids)) and sizes.ndim==1 and sizes.dtype.kind=="i"
          and np.all(sizes>0), "cache order or lengths")
    # The V2.0 12 are the first block. Add 12 then 24 without replacement.
    take = midpoint(len(ids),12)
    for extra in (12,24):
        pool = np.setdiff1d(np.arange(len(ids)),take)
        take = np.r_[take,pool[midpoint(len(pool),extra)]]
    check(len(set(take))==SHOTS,"repeated trajectory")
    ends = sizes.cumsum()
    offsets = np.concatenate([midpoint(int(sizes[j])-20,WINDOWS) for j in take])
    seq = np.repeat(take,WINDOWS)
    ix = (ends-sizes)[seq]+offsets
    frames = offsets+2
    check(np.all(np.diff(ix.reshape(SHOTS,WINDOWS),axis=1)>0) and np.all(ix+20<ends[seq]) and
          np.all(frames>=2) and np.all(frames+20<sizes[seq]+22), "episode boundary")
    return dict(rows=ix,frame=frames,episode=np.asarray(ids)[seq],lengths=sizes[seq]+23)


def original(task):
    check(digest(PREV/"state.json")==STATE,"V2.0 ledger drift")
    outs = json.loads((PREV/"state.json").read_bytes())["completed"]["pilot"]["outputs"]
    table = PREV/"shots.json"
    check(outs[str(table)]==digest(table),"old shot table")
    record = json.loads(table.read_bytes())[task]
    source = prior.CACHE/f"{task}_real_fit.npz"
    check(source.resolve()==source and record["digest"]==digest(source),"old video cache")
    return tracks.read(source)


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
    old = original(task)
    for k,v in rec.items():
        check(np.array_equal(v[:768],old[k]),"old roster")
    pieces = [old]
    for j in range(12,SHOTS):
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
    old = original(task)
    for k in set(old)-{"version"}:
        check(np.array_equal(x[k][:768],old[k]),"V2.0 subset "+k)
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
