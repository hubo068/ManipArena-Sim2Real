"""Frozen contrasts and a separate direct-index check, final 16 trajectories only."""
import numpy as np
from pairs23 import _counts

VIEWS = ("full","face","dual","motion","cls","reg","actor")
ARMS = ("R","A","E")
PAIRS = ("face-full","dual-full","motion-full","cls-full","reg-full","motion-cls",
         "motion-reg","actor-motion","actor-full","actor-face","actor-dual","motion-face")
BOOT = 261685


def paired(values):
    """Dimensions are seed, trajectory, window. Never resample correlated windows."""
    x = np.asarray(values)
    n = len(x)
    if x.shape!=(n,16,16) or n not in (2,3) or x.dtype!=np.float64 or not np.isfinite(x).all():
        raise ValueError("shape, type or invalid estimate")
    d = x.mean(2)
    i,j = np.random.SeedSequence(BOOT).spawn(2)
    draws = np.einsum("bi,ij,bj->b",_counts(i,n),d,_counts(j,16))/(n*16)
    return dict(diff=float(d.mean()),ci=np.percentile(draws,[2.5,97.5]).tolist(),
                seeds=d.mean(1).tolist(),worse=int((d.mean(0)>0).sum()))


def check(x,r):
    n = len(x)
    i = np.random.default_rng(np.random.SeedSequence(261685,spawn_key=(0,))).integers(0,n,(4000,n))
    j = np.random.default_rng(np.random.SeedSequence(261685,spawn_key=(1,))).integers(0,16,(4000,16))
    d = x.sum(-1)/16
    samples = np.sort(d[i[:,:,None],j[:,None,:]].mean(2).mean(1))
    ci = np.interp([.025*3999,.975*3999],np.arange(4000),samples)
    if set(r)!={"diff","seeds","worse","ci"} or r["worse"]!=(d.sum(0)>0).sum():
        raise ValueError("count")
    for value,expected in ((r["diff"],d.mean()),(r["seeds"],d.sum(1)/16),(r["ci"],ci)):
        np.testing.assert_allclose(value,expected,rtol=0,atol=1.e-8)


def compare(scores):
    if set(scores)!={"goal","packet"} or scores["goal"].shape!=scores["packet"].shape:
        raise ValueError("metrics")
    out = {}
    for field,x in scores.items():
        if x.shape[1:]!=(7,3,16,16):
            raise ValueError("population")
        groups = dict(zip(VIEWS,x.transpose(1,2,0,3,4),strict=True))
        for name,(r,a,e) in groups.items():
            for key,v in (("EA",e-a),("ER",e-r),("AR",a-r)):
                out[f"{field}_{name}_{key}"] = paired(v)
        for term in PAIRS:
            l,r = term.split("-")
            for k,g in zip(ARMS,groups[l]-groups[r],strict=True):
                out[f"{field}_{term}_{k}"] = paired(g)
    return out


def verify_pairs(scores,out):
    expected = set()
    pairs = [(1,0),(2,0),(3,0),(4,0),(5,0),(3,4),(3,5),(6,3),(6,0),(6,1),(6,2),(3,1)]
    for field,x in scores.items():
        for idx,name in enumerate(("full","face","dual","motion","cls","reg","actor")):
            for a,b in ((2,1),(2,0),(1,0)):
                k = f"{field}_{name}_{ARMS[a]}{ARMS[b]}"
                expected.add(k)
                check(x[:,idx,a]-x[:,idx,b],out[k])
        for a,b in pairs:
            for j,arm in enumerate("RAE"):
                k = f"{field}_{VIEWS[a]}-{VIEWS[b]}_{arm}"
                expected.add(k)
                check(x[:,a,j]-x[:,b,j],out[k])
    if set(out)!=expected or len(expected)!=114:
        raise ValueError("contrasts")
