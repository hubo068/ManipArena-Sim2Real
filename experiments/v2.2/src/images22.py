"""Private, restartable, per-episode RGB and action cache. Never enumerate held-out files."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
from frames11 import PROJECT as ROOT, membership, verified, REAL, FOLDERS, RELEASE, check, sha
import shots21
import base21
from study03 import unpack

CACHE = ROOT/".sim-work/cache/sim22_supervision_01"
OLD = ROOT/".sim-work/runs/sim21_scale_01"
TASKS = ("blocks","fruit","buttons")
FOLDS = ("real_fit","new_fit","real_check")
CAMS = ("faceImg","leftImg","rightImg")
LENGTH = (12,12,24)
WINDOWS = 16


def roster(task):
    ledger = json.loads(verified(OLD/"state.json",
        "a838628192af640c67aebd93ea17e7d11f1883d45154c6ccd200218880dddec8").read_bytes())
    check(ledger["status"]=="PASS" and task in TASKS,"reference")
    real,_ = shots21.roster(task)
    checks,sz,base,folder,objects = membership(task,"real_check")
    fit,sizes,*_ = membership(task,"new_fit")
    sim = base21.CACHE/(task+"_new_fit.npz")
    with np.load(verified(sim,ledger["external"][str(sim)]),allow_pickle=False) as z:
        ids = z["episode"][:768].reshape(12,64)
        check((ids==ids[:,:1]).all() and set(ids[:,0])<=set(fit),"simulation membership")
        new = ids[:,0]
    train = real["episode"][:768:64]
    check(not set(train).intersection(checks),"training-check overlap")
    group = task+("_real_train" if task=="blocks" else "_real_official_train")
    path = verified(ROOT/"data/v01/episodes.csv",
                    "80317dab196b64cfd86414012f6d9319fcce040c3bce81b1d9b421092c1174ca")
    with path.open() as fp:
        tables = {int(x["episode"]):x["sha256"] for x in csv.DictReader(fp) if x["key"]==group}
    chosen = [checks[(2*i+1)*len(checks)//48] for i in range(24)]
    records = []
    for tag,ns,n in zip(FOLDS,(train,new,chosen),LENGTH,strict=True):
        check(len(ns)==len(set(ns))==n,"episode count")
        for j,ep in enumerate(ns):
            ep = int(ep)
            simulated = tag=="new_fit"
            if simulated:
                length = int(sizes[fit.index(ep)])+22
            elif tag=="real_fit":
                length = int(real["lengths"][64*j])-1
            else:
                length = int(sz[checks.index(ep)])+22
            root = ROOT/"v02/raw"/RELEASE if simulated else base
            prefix = "sim/"+FOLDERS[task] if simulated else "real/"+folder
            files = []
            for cam in ("table",*CAMS):
                name = prefix+(f"/data/chunk-000/episode_{ep:06d}.parquet" if cam=="table" else
                               f"/videos/chunk-000/observation.images.{cam}/episode_{ep:06d}.mp4")
                path = root/name
                check(path.resolve()==path and path.is_relative_to(root) and path.is_file(),"source")
                if simulated:
                    size,h = objects[name]
                    check(size==path.stat().st_size,"object size")
                elif cam=="table":
                    h = tables[ep]
                else:
                    meta = base/".cache/huggingface/download"/(name+".metadata")
                    check(meta.resolve()==meta,"linked metadata")
                    rev,h = meta.read_text().splitlines()[:2]
                    check(rev==REAL and len(h)==64,"real revision")
                files.append((str(path),h))
            records.append(dict(key=f"{task}_{tag}_{j:02d}",episode=ep,task=task,tag=tag,length=length,files=files))
    return records


def source(item,sim):
    name,expected = item
    path = Path(name)
    check(path.resolve()==path,"linked input")
    buf = path.read_bytes()
    h = sha(buf)
    if sim:
        ptr = f"version https://git-lfs.github.com/spec/v1\noid sha256:{h}\nsize {len(buf)}\n".encode()
        check(any(hashlib.sha1(f"blob {len(a)}\0".encode()+a).hexdigest()==expected
                  for a in (ptr,buf)),"simulation object")
    else:
        check(expected==h,"source hash")
    return buf,h


def decode(data,cam,wanted,total):
    frames = []
    with av.open(io.BytesIO(data),format="mp4") as movie:
        s = movie.streams.video[0]
        s.thread_count = 1
        check(s.frames==total and s.average_rate==20 and s.start_time==0 and
              s.codec.name=="h264" and (s.width,s.height)==((1280,720) if cam==0 else (640,480)),
              "camera clock/size")
        count = 0
        for k,frame in enumerate(movie.decode(s)):
            check(frame.pts is not None and frame.pts*frame.time_base*20==k,"invalid PTS")
            count += 1
            if k in wanted:
                frames.append(frame.reformat(width=160 if cam==0 else 120,height=90,
                                            format="rgb24",interpolation="BILINEAR").to_ndarray())
        check(count==total and len(frames)==len(wanted),"missing image")
    return np.stack(frames)


def indices(n):
    return np.linspace(6,n-21,WINDOWS,dtype=int)//2*2


def signature(row):
    return sha(Path(__file__).read_bytes()+json.dumps(row,sort_keys=True).encode())


def prepare(row):
    path = CACHE/(row["key"]+".npz")
    meta = CACHE/(row["key"]+".json")
    if meta.exists():
        old = json.loads(meta.read_bytes())
        check(old["version"]==signature(row) and sha(path.read_bytes())==old["sha"],"cache changed")
        return old
    check(not path.exists(),"incomplete prior write")
    sim = row["tag"]=="new_fit"
    buf,h = source(row["files"][0],sim)
    x = unpack(buf,row["task"],"new" if sim else "real",row["episode"]).s
    a = pq.ParquetFile(io.BytesIO(buf)).read(columns=["action"],use_threads=False)
    action = np.stack(a["action"].to_numpy())[:,:14].astype(float)
    n = len(x)
    t = indices(n)
    check(n==row["length"] and len(set(t))==WINDOWS and t[0]>=6 and t[-1]+20<n,"size or origin")
    pack = dict(x=x,action=action,t=t)
    hashes = [h]
    for k,item in enumerate(row["files"][1:]):
        data,h = source(item,sim)
        hashes.append(h)
        take = np.arange(0,n,2) if k==0 else np.union1d(t-2,t)
        pack[CAMS[k]] = decode(data,k,set(take),n+int(not sim))
        if k:
            pack["wrist_at"] = take
    check(len(set(hashes))==4,"duplicate source")
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as f:
        np.savez(f,**pack)
    tmp.rename(path)
    stamp = dict(sha=sha(path.read_bytes()),version=signature(row),sources=hashes)
    with meta.open("x") as f:
        json.dump(stamp,f)
    return stamp


if __name__=="__main__":
    import sys
    import fcntl
    check(os.nice(0)>=10 and not os.environ.get("CUDA_VISIBLE_DEVICES"),"CPU only")
    cv2.setNumThreads(1)
    CACHE.mkdir(exist_ok=True)
    with (CACHE/"prepare.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = [r for task in TASKS for r in roster(task)]
        check(len(rows)==144 and len({k for r in rows for k,h in r["files"]})==576,"inventory")
        print("verified selection",len(rows),flush=True)
        for i,row in enumerate(rows,1):
            if len(sys.argv)>1 and not row["key"].endswith("_00"):
                continue
            prepare(row)
            print(i,row["key"],flush=True)
