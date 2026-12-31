"""Reconstruct V2.2 labels from episode arrays without calling the trainer."""
import numpy as np


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _array(source, name, shape, kinds="fiub"):
    a = np.asarray(source[name])
    _check(a.shape == shape and a.dtype.kind in kinds and np.isfinite(a).all(), name)
    return a


def _error(a, b, title):
    err = float(np.abs(a.astype(float)-b).max())
    _check(np.isfinite(err) and err <= 2e-6, title)
    return err


def _euler(a):
    """Extrinsic XYZ Euler angles via Rz Ry Rx."""
    x,y,z = np.moveaxis(a, -1, 0)
    c,d,e = np.cos(x),np.cos(y),np.cos(z)
    s,u,v = np.sin(x),np.sin(y),np.sin(z)
    return np.stack((e*d, e*u*s-v*c, e*u*c+v*s, v*d, v*u*s+e*c,
                     v*u*c-e*s, -u, d*s, d*c), -1).reshape(a.shape[:-1]+(3,3))


def _matrix(v):
    """Rodrigues formula with analytic zero limit."""
    angle = np.linalg.norm(v, axis=-1)
    _check(np.all(angle <= np.pi+2e-6), "not shortest arc")
    a,b,c = np.moveaxis(v, -1, 0)
    z = 0.*a
    K = np.stack((z,-c,b,c,z,-a,-b,a,z),-1).reshape(v.shape[:-1]+(3,3))
    return (np.eye(3)+np.sinc(angle/np.pi)[...,None,None]*K
            +.5*np.sinc(angle/(2*np.pi))[...,None,None]**2*(K@K))


def _geometry(now, target, predicted, sim):
    a = now.reshape(16,1,2,7).astype(float)
    b = target.reshape(predicted.shape).astype(float)
    start, span = (4.5,2.6) if sim else (2.8,1.28)
    return max(_error(predicted[...,:3], b[...,:3]-a[...,:3], "relative position"),
               _error(predicted[...,6], (start-b[...,6])/span, "absolute jaw closure"),
               _error(_matrix(predicted[...,3:6].astype(float))@_euler(a[...,3:6]),
                      _euler(b[...,3:6]), "rotation reconstruction"))


def _relations(objects, ids, t):
    by_id = [{int(k):obs[s,1:3].astype(float) for s,k in enumerate(row) if k>=0}
             for row,obs in zip(ids,objects)]
    rel = np.zeros((16,3,5,2))
    mask = np.zeros_like(rel)
    for i,a in enumerate(t//2):
        for j,h in enumerate((1,5,10)):
            b = a+h
            for slot,key in enumerate(ids[a]):
                if all(key in m for m in by_id[a:b+1]):
                    rel[i,j,slot] = by_id[b][key]-by_id[a][key]
                    mask[i,j,slot] = 1
            if mask[i,j,:2].all():
                left,right = ids[a,:2]
                rel[i,j,4] = ((by_id[b][right]-by_id[b][left])
                              -(by_id[a][right]-by_id[a][left]))
                mask[i,j,4] = 1
    return rel.reshape(16,3,10), mask.reshape(16,3,10)


def validate(cache, pack):
    """Validate one episode. Return maximum absolute position/closure/rotation discrepancy."""
    sim = bool(_array(pack,"sim",(),"b"))
    n = len(cache["x"])
    x = _array(cache,"x",(n,28)).astype(float)
    y = _array(cache,"action",(n,14)).astype(float)
    t = _array(cache,"t",(16,),"i").astype(int)
    _check(n>=57 and np.array_equal(t,(6+(n-27)*np.arange(16)//15)//2*2)
           and (np.diff(t)>0).all() and t[0]>=6 and t[-1]+20<n, "window schedule")
    _check(np.array_equal(x[1:,:14],y[:-1]),"action clock")
    _check(np.array_equal(x[:,[6,13]],x[:,[20,27]]),"duplicated gripper channels")
    frames = _array(cache,"faceImg",((n+1)//2,90,160,3),"u")
    times = np.unique(np.concatenate([t-2,t]))
    _check(np.array_equal(_array(cache,"wrist_at",times.shape,"i"),times),"wrist timeline")
    for name in ("leftImg","rightImg"):
        _check(_array(cache,name,(len(times),90,120,3),"u").dtype==np.uint8,"wrist RGB")
    _check(frames.dtype==np.uint8,"front RGB")
    past = _array(pack,"history",(16,5,14))
    _error(past,np.stack([x[k-4:k+1,:14] for k in t]),"history clock")
    _error(_array(pack,"q",(16,12)),x[t-int(sim)][:,np.r_[14:20,21:27]],"joint lag")
    future = x[t[:,None]+[2,10,20],:14]
    packet = np.stack([y[k:k+5] for k in t])
    sg_err = _geometry(x[t,:14],future,_array(pack,"sg",(16,3,2,7)),sim)
    pkt_err = _geometry(x[t,:14],packet,_array(pack,"packet",(16,5,2,7)),sim)
    # Replay the frozen detector on the original video. Only the label
    # reconstruction is independent of this shared measurement algorithm.
    from object22 import extract
    measured = extract(frames)
    obj,ids = measured["object"],measured["ids"]
    _error(_array(pack,"objects",obj.shape),obj,"front components")
    _check(np.array_equal(_array(pack,"ids",ids.shape,"i"),ids),"track identities")
    rel,mask = _relations(obj,ids,t)
    _check(np.array_equal(_array(pack,"mask",mask.shape),mask),"future supervision mask")
    _error(_array(pack,"rel",rel.shape),rel,"object displacement or pair relation")
    return max(sg_err,pkt_err)
