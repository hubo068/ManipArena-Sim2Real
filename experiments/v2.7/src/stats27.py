"""Frozen contrasts and a separate direct-index check, final 16 trajectories only."""
import numpy as np
from pairs23 import _counts

BOOT = 261685


def paired(values):
    """Dimensions are seed, trajectory, window. Never resample correlated windows."""
    x = np.asarray(values)
    n = len(x)
    if x.shape!=(n,16,16) or n not in (1,2,3) or x.dtype!=np.float64 or not np.isfinite(x).all():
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
