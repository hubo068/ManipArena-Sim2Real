"""Sparse two-reader supervision. Pixel locations, IDs and future frames stay off the policy path."""
import numpy as np

CLASSES = dict(blocks=("green","yellow","red"), fruit=("apple","banana","grapes","pear"),
               buttons=("button",))
SIZE = np.array([320.,180.])


def _xy(point):
    if point is None:
        return None
    p = np.asarray(point)
    if p.shape!=(4,) or p.dtype.kind not in "iu" or (p<0).any() or (p>=np.tile(SIZE,2)).any():
        raise ValueError("invalid point")
    return p.reshape(2,2).astype(float)


def pair(task,a,b,radius=16):
    if any(len(x)!=5 or x[0] not in (*CLASSES[task],"unknown") for x in (a,b)):
        raise ValueError("role or category")
    accepted = []
    for pa,pb in zip(a[1:],b[1:],strict=True):
        u,v = _xy(pa),_xy(pb)
        if u is None or v is None or np.linalg.norm(u-v,axis=1).max()>radius:
            accepted.append(None)
        else:
            accepted.append((u+v)/2)
    category = a[0] if a[0]==b[0] and accepted[0] is not None else "unknown"
    y = np.zeros((3,2))
    mask = np.zeros_like(y,dtype=bool)
    if category!="unknown":
        obj = accepted[0]
        for j,ref in enumerate(accepted[1:]):
            if ref is None or (task=="buttons" and j==0):
                continue  # Button centre and its press zone coincide. No trivial supervision.
            y[j] = ((obj[1]-ref[1])-(obj[0]-ref[0]))/SIZE
            mask[j] = True
    return y.ravel(),mask.ravel(),category


def fold(task,tag,n,marks,config):
    y = np.zeros((16*n,6))
    mask = np.zeros_like(y,dtype=bool)
    identities = []
    for i in range(n):
        key = f"{task}_{tag}_{12*(i//12)}"
        a,b = (d[key][i%12] for d in marks)
        k = 16*i+config["window"]
        y[k],mask[k],name = pair(task,a,b,config["agreement_px"])
        identities.append(name)
        # Alternative order: take endpoint differences for each rater, then average.
        for j in range(3):
            p = slice(2*j,2*j+2)
            enabled = task!="buttons" or j!=0
            for slot in (1,2+j):
                if a[slot] is None or b[slot] is None:
                    enabled = False
                else:
                    for u in (0,2):
                        delta = np.subtract(a[slot][u:u+2],b[slot][u:u+2])
                        enabled &= delta@delta <= config["agreement_px"]**2
            enabled &= a[0]==b[0] and a[0]!="unknown"
            if np.any(mask[k,p]!=enabled):
                raise ValueError("relation availability")
            if enabled:
                diff = lambda r: np.subtract(r[2:],r[:2])
                raw = sum(diff(r[1])-diff(r[2+j]) for r in (a,b))/2
                np.testing.assert_allclose(raw,y[k,p]*SIZE,rtol=0,atol=1e-10)
    stats = dict(episodes=n, agreed=n-identities.count("unknown"), active=int(mask.any(-1).sum()),
                 counts=mask[:,::2].sum(0).tolist(), categories=identities)
    return y,mask,stats


def summarize(y,mask,forecast,threshold=8):
    """Report the same visible pairs for the static reference and all predictors."""
    y = y.reshape(-1,3,2)*SIZE
    valid = mask[:,::2].astype(bool)
    motion = np.linalg.norm(y,axis=-1)
    groups = dict(all=valid,moving=valid & (motion>=threshold),still=valid & (motion<threshold))
    out = {}
    for name,selected in groups.items():
        values = dict(zero=motion[selected])
        for arm,est in forecast.items():
            pred = np.asarray(est).reshape(-1,len(y),3,2)*SIZE
            values[arm] = np.linalg.norm(pred-y,axis=-1)[:,selected].mean(0)
        out[name] = dict(n=int(selected.sum()),**{k:float(x.mean()) if x.size else None
                                                  for k,x in values.items()})
    return out
