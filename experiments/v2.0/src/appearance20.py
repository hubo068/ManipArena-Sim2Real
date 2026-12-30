"""Locked current-point diagnostics under causal RGB interventions.

No labels enter the detector or the matcher. Complete linkage means the
current point lies in a box with predecessors at both past ticks. Historical
identity and localization are not annotated.
"""
import hashlib
import json

import numpy as np

from base11 import ROOT, check, digest, midpoint
from shots20 import PREV as RUN19, STATE as SHA19
import tracks19 as tracks

LABELS = ROOT/"experiments/v1.8/configs/v18.json"
PANELS = ROOT/".sim-work/cache/sim18_semantic_01"
SOURCE = RUN19/"source.json"
TAGS = {"sim":"new_check","real":"real_check"}
CONDITIONS = ("original","light","gray")
COUNTS = ("fruit_hits","fruit_tracks","background_hits")


def files():
    return [tracks.PREV/"state.json",RUN19/"state.json",SOURCE,LABELS,
            *[tracks.CACHE/f"fruit_{tag}.npz" for tag in TAGS.values()],
            *[PANELS/f"{dom}_{j}.npz" for dom in TAGS for j in range(32)]]


def pinned(path,sha):
    check(path.resolve()==path and digest(path)==sha,"changed diagnostic input "+path.name)
    return path


def edit(rgb,condition):
    import cv2
    check(rgb.ndim==3 and rgb.shape[2]==3 and rgb.dtype==np.uint8
          and condition in CONDITIONS,"RGB intervention")
    if condition=="light":
        return cv2.convertScaleAbs(rgb,alpha=.70)
    if condition=="gray":
        return cv2.cvtColor(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
    return rgb


def extract(rgb,condition):
    check(rgb.shape==(3,720,1280,3) and rgb.dtype==np.uint8,"three-frame input")
    slots,boxes = (np.stack(v) for v in zip(*(tracks.frame(edit(r,condition)) for r in rgb)))
    static,motion,links = tracks.features(slots)
    return dict(tracks=slots,boxes=boxes,links=links,static=static,motion=motion)


def coverage(boxes,links,point):
    check(boxes.shape==(3,12,4) and links.shape==(2,12)
          and np.all((links>=-1)&(links<12)),"track axes")
    a,b,c,d = boxes[2].T

    def hit(x,y):
        x,y = np.float32(x/320),np.float32(y/180)
        return (a<=x)&(x<c)&(b<=y)&(y<d)

    _,x,y,u,v = point
    fruit = hit(x,y)
    current = np.flatnonzero(fruit & (links[1]>=0))
    full = (links[0,links[1,current]]>=0).any()
    return bool(fruit.any()),bool(full),bool(hit(u,v).any()),not bool((a<c).any())


def paired(records):
    """Paired losses and gains for the same fruit/background points."""
    x = np.asarray(records)
    check(x.shape==(31,3,4) and x.dtype==bool and np.all(x[:,:,1]<=x[:,:,0])
          and not np.any(x[:,:,3] & x[:,:,:3].any(-1)),"coverage roster")
    result = {}
    for i,key in enumerate(CONDITIONS):
        row = dict(fruit_n=len(x),empty=int(x[:,i,3].sum()))
        for j,stem in enumerate(("fruit","track","background")):
            ref,now = x[:,0,j],x[:,i,j]
            row[COUNTS[j]] = int(now.sum())
            row[stem+"_lost"] = int((ref&~now).sum())
            row[stem+"_gained"] = int((~ref&now).sum())
        result[key] = row
    return result


def measure():
    state18 = json.loads(pinned(tracks.PREV/"state.json",tracks.STATE).read_bytes())
    state19 = json.loads(pinned(RUN19/"state.json",SHA19).read_bytes())
    check(state18["status"]==state19["status"]=="PASS","approved archives")
    sha = state19["completed"]["preflight"]["outputs"][str(SOURCE)]
    prior = json.loads(pinned(SOURCE,sha).read_bytes())["tracks"]["fruit"]
    labels = json.loads(pinned(LABELS,state18["external"][str(LABELS)]).read_bytes())["annotation"]
    result = {}
    for dom,tag in TAGS.items():
        path = tracks.CACHE/f"fruit_{tag}.npz"
        cache = tracks.read(pinned(path,state19["external"][str(path)]))
        check(len(labels[dom])==32 and labels[dom].count(None)==1,"annotated roster")
        records = []
        for j,i in enumerate(midpoint(len(cache["rows"]),32)):
            path = PANELS/f"{dom}_{j}.npz"
            with np.load(pinned(path,state18["external"][str(path)]),allow_pickle=False) as f:
                rgb = f["rgb"]
                check(f["anchor"].item()==i and f["video"].item()==cache["sha256"][i]
                      and f["key"].item()==hashlib.sha256(rgb.tobytes()).hexdigest(),
                      "panel ordering or pixels")
            candidates = [extract(rgb,condition) for condition in CONDITIONS]
            check(all(np.array_equal(data,cache[k][i]) for k,data in candidates[0].items()),
                  "V1.9 component replay")
            point = labels[dom][j]
            if point is not None:
                records.append([coverage(v["boxes"],v["links"],point) for v in candidates])
        result[dom] = paired(records)
        check(all(result[dom]["original"][k]==prior[tag][k] for k in ("fruit_n",*COUNTS)),
              "V1.9 coverage changed")
    return result


if __name__=="__main__":
    print(json.dumps(measure(),allow_nan=False))
