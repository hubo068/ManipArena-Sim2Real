"""Identity diagnostics and action provenance. This module exports no policy inputs."""
import os
from pathlib import Path
import numpy as np
from data22 import (ROOT, sha, require, read, FOLDS, TASKS, record, episode,
                    materialize, coverage, load)
import native22
import reliable23
from scope23 import CONFIG, MARKS, OLD22


def align(c):
    x, a, t = c["x"], c["action"], c["t"]
    require(len(x)==len(a) and np.array_equal(a[:-1],x[1:,:14]),"invalid demo shift")
    hist = t[:,None]+np.arange(-5,0)
    require(hist.min()>=0 and np.all(hist<t[:,None]) and
            np.array_equal(a[hist],x[hist+1,:14]),"proxy future leak")
    return len(x)-1


def issued():
    native = native22.measure()
    saved = read(OLD22/"probe.json")["native"]
    require(all(v==saved[k] for k,v in native.items()),"simulation replay")
    main = Path(os.path.expandvars(read(ROOT/"configs/v01.json")["main"])).expanduser()
    path = main/"cache/v055c/train00.npz"
    require(sha(path)==native22.PIN,"source changed")
    with np.load(path,allow_pickle=False) as f:
        d = (f["robot"][...,:14]-f["prev"])*native22.SCALE
        err = np.linalg.norm(d.reshape(-1,2,7)[...,:3],axis=-1)*1000
    require(np.isfinite(err).all() and err.max()>0,"issued and measured collapsed")
    return dict(native, measured_mm=float(err.mean()),arm_ticks=int(err.size))


def label(z,c,mark):
    """One positive probe per identifiable pair of frames, no detector-based selection."""
    kind,x,y,u,v,bx,by = mark
    if kind=="unknown":
        require([x,y,u,v]==[None]*4,"unlabelled fields")
        return None
    i = int(c["t"][7]//2)
    ids, obj = z["ids"],z["objects"]
    xy = obj[:,:,1:3]*[320,180]
    a = np.linalg.norm(xy[i]-[x,y],axis=1)
    a[ids[i]<0] = np.inf
    dist = float(a.min()) if np.isfinite(a).any() else None
    # Each fruit and tray must occupy different slots, with the same role at both ends.
    matched, top, durable = False, False, False
    for j in np.flatnonzero(a<=16):
        k = np.flatnonzero(ids[i+10]==ids[i,j])
        if not len(k) or np.linalg.norm(xy[i+10,k[0]]-[u,v])>16:
            continue
        matched = True
        if j<2 and z["mask"][7,2,8]:
            other = 1-j
            k2 = np.flatnonzero(ids[i+10]==ids[i,other])
            require(len(k2)==1,"pair survival")
            if all(np.linalg.norm(point-[bx,by])<=16
                   for point in (xy[i,other],xy[i+10,k2[0]])):
                top = True
                durable = bool(reliable23.audit(c,z)[1][7,2]==0)
    return dict(distance=dist,hit=bool((a<=16).any()),matched=matched,top=top,durable=durable)


def anchors(marks,items):
    require(len(marks)==len(items)==12,"audit denominator")
    records = [label(z,c,m) for (c,z),m in zip(items,marks,strict=True)]
    rows = [r for r in records if r is not None]
    distances = [r["distance"] for r in rows if r["distance"] is not None]
    return dict(labelled=len(rows),empty=len(rows)-len(distances),
                median=float(np.median(distances)) if distances else None,
                **{k:sum(int(r[k]) for r in rows) for k in ("hit","matched","top","durable")})


def compute(rows):
    require(sha(MARKS)==CONFIG["anchors"],"manual annotation drift")
    notes = read(MARKS)
    require(set(notes)==set(FOLDS[:2]),"labels only on fitting folds")
    result = dict(native=issued(),points={},quality={},adjacent={},errors={},strict={})
    for t in TASKS:
        err = materialize(OLD22,t,rows,verify=True)
        require(read(OLD22/f"audit_{t}.json")==dict(error=err,sha=sha(OLD22/f"{t}.npz")),"targets")
        result["errors"][t] = err
        reference = coverage(load(OLD22/f"{t}.npz"))
        for tag in FOLDS:
            name = t+"_"+tag
            items = []
            for row in rows:
                if (row["task"],row["tag"])==(t,tag):
                    c = record(row)
                    items.append((c,episode(c,tag=="new_fit",probe=not items)))
            result["adjacent"][name] = sum(align(c) for c,_ in items)
            q = reliable23.summarize(items)
            require(q["pairs"]==reference[tag]["pairs"] and q["windows"]==reference[tag]["windows"],
                    "coverage mismatch")
            result["quality"][name] = q
            if tag=="real_check":
                result["strict"][t] = np.concatenate([reliable23.audit(c,z)[1][:,2]==0
                                                       for c,z in items]).tolist()
            if t=="fruit" and tag in notes:
                result["points"][tag] = anchors(notes[tag],items)
        print(t, "labels and proxy verified",err)
    return result
