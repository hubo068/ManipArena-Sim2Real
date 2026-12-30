"""Causal front-camera components and displacement features at 20 Hz.

Component identity is a geometric/RGB correspondence hypothesis, not a class
label. V1.8 sparse annotations are diagnostics only. Never extrapolate a
missing track or use an image after the current origin.
"""
import argparse
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from base11 import ROOT, TASKS, SUBSETS, midpoint, rows, check, digest
from base13 import roles

PREV = ROOT/".sim-work/runs/sim18_semantic_01_verify"
STATE = "ef7f0512db2eb1c900f947795718d8759f7cf9581f4f1f9201cf8dea43621284"
CACHE = ROOT/".sim-work/cache/sim19_value_01"


def match(before, after):
    """One-to-one by increasing cost, deterministic row-major tie breaks."""
    check(before.shape == after.shape == (12,16), "component slots")
    result = np.full(12,-1,np.int8)
    dist = np.linalg.norm(after[:,None,1:3]-before[None,:,1:3],axis=2)
    rgb = np.linalg.norm(after[:,None,7:10]-before[None,:,7:10],axis=2)
    size = np.abs(np.log((after[:,None,5]+1e-8)/(before[None,:,5]+1e-8)))
    ok = ((after[:,None,0]==1) & (before[None,:,0]==1) & (dist<=.12)
          & (rgb<=.35) & (size<=np.log(3.)))
    cost = dist+.20*rgb+.04*size
    i,j = np.nonzero(ok)
    used = set()
    for k in np.argsort(cost[i,j],kind="stable"):
        a,b = i[k],j[k]
        if result[a]<0 and b not in used:
            result[a] = b
            used.add(b)
    return result


def features(x):
    """Aggregate current appearance and two time scales of matched motion."""
    check(x.shape==(3,12,16) and x.dtype==np.float32 and np.isfinite(x).all()
          and np.isin(x[:,:,0], (0,1)).all() and not x[x[:,:,0]==0].any()
          and x.min()>=0 and x.max()<=1.00001, "invalid component input")
    links = np.stack([match(x[i],x[i+1]) for i in range(2)])
    current = x[2,x[2,:,0]==1]
    stat = np.zeros(12,"f")
    motion = np.zeros((2,6),"f")
    if len(current):
        stat[:] = [len(current)/12,*current[:,1:3].mean(0),*current[:,1:3].std(0),
                   *current[:,3:5].mean(0),current[:,5].sum(),current[:,5].max(),
                   *current[:,7:10].mean(0)]
        src = dst = np.flatnonzero(x[2,:,0])
        for lag,k in enumerate((1,0)):
            dst = links[k,dst]
            keep = dst>=0
            src,dst = src[keep],dst[keep]
            if not len(src):
                break
            d = x[2,src,1:3]-x[k,dst,1:3]
            motion[lag] = [len(src)/len(current),*d.mean(0),*np.abs(d).mean(0),
                           np.linalg.norm(d,axis=1).max()]
    return stat,motion.ravel(),links


def frame(rgb):
    """Retain exact bounding rectangles of the V1.2 components for point tests."""
    import cv2
    from frames12 import proposals
    slots = proposals(rgb).reshape(12,16)
    thumb = cv2.resize(rgb,(160,90),interpolation=cv2.INTER_AREA)
    high = thumb.max(2).astype("f")
    spread = high-thumb.min(2)
    mask = ((spread>40)&(spread/np.maximum(high,1)>.25)).astype("uint8")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    for method in (cv2.MORPH_OPEN,cv2.MORPH_CLOSE):
        mask = cv2.morphologyEx(mask,method,kernel)
    n,_,stats,centers = cv2.connectedComponentsWithStats(mask,connectivity=8)
    order = sorted((i for i in range(1,n) if 15<=stats[i,4]<=5040),
                   key=lambda i:(-stats[i,4],centers[i,0],centers[i,1]))[:12]
    boxes = np.zeros((12,4),"f")
    check(len(order)==slots[:,0].sum(), "components changed")
    for j,i in enumerate(order):
        a,b,w,h,area = stats[i]
        point = np.array([centers[i,0]/160,centers[i,1]/90,w/160,h/90,area/14400],"f")
        check(np.array_equal(slots[j,1:6],point), "component geometry")
        boxes[j] = a/160,b/90,(a+w)/160,(b+h)/90
    return slots,boxes


def clock(indices,length):
    check(indices.ndim==1 and len(indices) and 2<=indices[0]<=indices[-1]<length
          and np.all(np.diff(indices)>0), "invalid origins")
    return indices[:,None]+np.array([-2,-1,0],np.int64)


def decode(data, indices, length):
    import av
    from frames11 import features as grid
    from frames12 import temporal
    ticks = clock(indices,length)
    needed = np.unique(ticks)
    found = {}
    with av.open(io.BytesIO(data),format="mp4") as movie:
        stream = movie.streams.video[0]
        stream.thread_count = 1
        check(stream.average_rate==20 and stream.frames==length and stream.start_time==0
              and stream.codec.name=="h264","video timebase")
        if needed[0]>=250:
            movie.seek(int(Fraction(int(needed[0]),20)/stream.time_base),
                       stream=stream, backward=True, any_frame=False)
        previous = -1
        for f in movie.decode(stream):
            check(f.pts is not None,"missing front PTS")
            t = f.pts*f.time_base*20
            want = int(needed[len(found)])
            check(t.denominator==1 and previous<t<=want,"front clock")
            previous = t
            if t==want:
                rgb = f.to_ndarray(format="rgb24")
                found[want] = (*frame(rgb),grid(rgb))
                if len(found)==len(needed):
                    break
    check(len(found)==len(needed),"incomplete history")
    tracks,boxes,baseline = [],[],[]
    for triple in ticks:
        p,b,x = [np.stack(a) for a in zip(*(found[t] for t in triple))]
        tracks.append(p)
        boxes.append(b)
        baseline.append(np.stack([x[2],temporal(x),p[2].ravel()]))
    return dict(tracks=np.stack(tracks),boxes=np.stack(boxes),baseline=np.stack(baseline))


def roster(task, tag):
    from frames11 import membership
    check(task in TASKS and tag in SUBSETS, "scope")
    check(digest(PREV/"state.json")==STATE,"V1.8 state drift")
    ids,sizes,base,folder,objects = membership(task,tag)
    file = PREV/f"frames_{task}_{tag}.npz"
    frozen = json.loads((PREV/"state.json").read_bytes())["completed"]["pilot"]["outputs"]
    check(file.resolve()==file and digest(file)==frozen[str(file)],"V1.8 frame digest")
    ix = rows(sizes,tag)
    seq = np.searchsorted(sizes.cumsum(),ix,side="right")
    frames = ix-(sizes.cumsum()-sizes)[seq]+2
    keys = np.unique(seq)
    episode = np.asarray(ids)[seq]
    lengths = sizes[keys]+22+int(tag=="real_check")
    with np.load(file,allow_pickle=False) as z:
        for k,v in dict(rows=ix,episode=episode,frame=frames,lengths=lengths).items():
            check(np.array_equal(z[k],v),"V1.8 roster "+k)
        names,hashes = z["names"],z["sha256"]
        keep = roles(episode)[1] if tag=="new_fit" else np.ones(len(ix),bool)
        check(keep.sum()==(1024 if tag=="new_fit" else len(ids)),"selection")
        chosen = np.searchsorted(keys,seq[keep])
        check(np.all(frames[keep]<=sizes[seq[keep]]+1),"future margin")
        records = dict(rows=ix[keep],frame=frames[keep],episode=episode[keep],
                       names=names[chosen],sha256=hashes[chosen],lengths=lengths[chosen])
        return records,z["x"][keep],(base,folder,objects)


def signature():
    import frames11, frames12
    return "_".join([digest(Path(k)) for k in (__file__,frames11.__file__,frames12.__file__)]
                    +[frames11.av.__version__,frames11.cv2.__version__,np.__version__])


def checksum(values):
    h = hashlib.sha256()
    for k,v in sorted(values.items()):
        a = np.asarray(v)
        h.update(repr((k,a.shape,a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def read(file):
    check(file.is_file() and file.resolve()==file,"missing or linked track data")
    with np.load(file,allow_pickle=False) as f:
        fields = dict(f)
    stamp = fields.pop("checksum").item()
    check(stamp==checksum(fields),"track bytes")
    return fields


def save(file, values):
    from frames11 import store
    check(not file.exists(),"existing evidence")
    store(file,**values,checksum=checksum(values))


def create(task, tag, target):
    from frames11 import video
    rec,baseline,args = roster(task,tag)
    version = signature()
    parts = []
    unique = np.unique(rec["episode"],return_index=True)[1]
    for k,i in enumerate(sorted(unique),1):
        idx = rec["episode"]==rec["episode"][i]
        length = int(rec["lengths"][i])
        times = rec["frame"][idx]
        path = CACHE/"parts"/target.stem/f"{k}.npz"
        token = checksum(dict(source=rec["sha256"][i],clock=times,length=length,version=version))
        if path.exists():
            piece = read(path)
            check(piece.pop("token").item()==token, "stale episode evidence")
        else:
            name,h,data = video(task,tag,int(rec["episode"][i]),*args)
            check(name==rec["names"][i] and h==rec["sha256"][i],"episode identity")
            piece = decode(data,times,length)
            check(np.array_equal(piece["baseline"],baseline[idx]), "V1.8 RGB origin")
            save(path,dict(**piece,token=token))
        check(np.array_equal(piece["baseline"],baseline[idx]),"cached original feature")
        parts.append(piece)
        if k%12==0 or k==len(unique):
            print(task,tag,k,"/",len(unique),flush=True)
    tracks,boxes = [np.concatenate([v[k] for v in parts]) for k in ("tracks","boxes")]
    static,motion,links = (np.stack(a) for a in zip(*(features(x) for x in tracks)))
    save(target,dict(**rec,version=version,tracks=tracks,boxes=boxes,static=static,
                     motion=motion,links=links))


def summary(task,tag,x):
    present = x["tracks"][:,2,:,0]>0
    recent = x["links"][:,1]
    matched = recent>=0
    full = matched&(np.take_along_axis(x["links"][:,0],recent.clip(0),axis=1)>=0)
    info = dict(n=len(present),episodes=len(np.unique(x["episode"])),
                empty=int((~present.any(1)).sum()),untracked=int((~full.any(1)).sum()),
                proposals=int(present.sum()),matched=int(matched.sum()),full=int(full.sum()),
                fruit_n=0,fruit_hits=0,fruit_tracks=0,background_hits=0)
    if task=="fruit" and tag!="new_fit":
        cfg = json.loads((ROOT/"experiments/v1.8/configs/v18.json").read_bytes())
        labels = cfg["annotation"]["real" if tag=="real_check" else "sim"]
        for i,p in zip(midpoint(len(present),32),labels,strict=True):
            if p is None:
                continue
            info["fruit_n"] += 1
            a,b,c,d = x["boxes"][i,2].T
            for key,u,v in (("fruit_hits",p[1],p[2]),("background_hits",p[3],p[4])):
                u,v = np.float32(u/320),np.float32(v/180)
                hit = (a<=u)&(u<c)&(b<=v)&(v<d)
                info[key] += int(hit.any())
                if key=="fruit_hits":
                    info["fruit_tracks"] += int((hit&full[i]).any())
        check(info["fruit_n"]==31,"sparse labels")
    return info


def validate(task,tag):
    rec,baseline,_ = roster(task,tag)
    x = read(CACHE/f"{task}_{tag}.npz")
    n = len(rec["rows"])
    check(x["version"].item()==signature() and
          all(np.array_equal(x[k],v) for k,v in rec.items()),"track provenance")
    tracks,b = x["tracks"],x["boxes"]
    check(tracks.shape==(n,3,12,16) and b.shape==(n,3,12,4) and b.dtype==np.float32
          and np.array_equal(tracks[:,2].reshape(n,192),baseline[:,2]),"current localization")
    check(np.isfinite(b).all() and b.min()>=0 and b.max()<=1 and
          np.allclose(b[...,2:]-b[...,:2],tracks[...,3:5],atol=1e-7,rtol=0)
          and (b[...,:2]<=tracks[...,1:3]).all() and (tracks[...,1:3]<=b[...,2:]).all()
          and not b[tracks[...,0]==0].any(),"boxes")
    for k,arr in zip(("static","motion","links"),zip(*(features(a) for a in tracks))):
        compare = np.stack(arr)
        check(compare.dtype==x[k].dtype and np.array_equal(compare,x[k]), "track replay "+k)
    return dict(**x,summary=summary(task,tag,x))


if __name__=="__main__":
    import fcntl
    cli = argparse.ArgumentParser()
    cli.add_argument("task",choices=TASKS)
    cli.add_argument("tag",choices=SUBSETS)
    arg = cli.parse_args()
    check(CACHE.resolve()==CACHE,"track root")
    CACHE.mkdir(exist_ok=True,parents=True)
    dest = CACHE/f"{arg.task}_{arg.tag}.npz"
    with (CACHE/"extract.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not dest.exists():
            create(arg.task,arg.tag,dest)
        print(arg.task,arg.tag,json.dumps(validate(arg.task,arg.tag)["summary"]),flush=True)
