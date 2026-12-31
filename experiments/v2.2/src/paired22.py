"""V2.2 paired estimates on seven seeds and 24 whole-trajectory clusters.

Rows are indexed by seed, branch (R,A,E), trajectory, window. No window
resampling and no reduction of the population for invalid scores.
"""
import numpy as np


def _scores(scores):
    if not isinstance(scores, dict) or not scores:
        raise ValueError("empty score panel")
    for name, x in scores.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("metric name")
        if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x)
                or x.shape != (7,3,24,16) or x.dtype != np.float64
                or not np.isfinite(x).all()):
            raise ValueError("expected finite float64[7,3,24,16] for "+name)


def _counts(stream, n):
    indices = np.random.default_rng(stream).integers(n, size=(4000,n))
    counts = np.zeros((4000,n))
    np.add.at(counts, (np.arange(4000)[:,None], indices), 1)
    return counts


def compare(scores, draw_seed=261285):
    """Negative differences favor the first branch for error metrics."""
    _scores(scores)
    a, b = np.random.SeedSequence(draw_seed).spawn(2)
    seed_count, path_count = _counts(a,7), _counts(b,24)
    out = {}
    for metric, x in scores.items():
        cells = dict(zip("RAE", x.mean(-1).transpose(1,0,2), strict=True))
        for first, ref in ("EA","ER","AR"):
            delta = cells[first]-cells[ref]
            sample = np.einsum("bi,ij,bj->b",seed_count,delta,path_count)/(7*24)
            trajectories = delta.mean(0)
            out[f"{metric}_{first}_{ref}"] = dict(
                diff=float(delta.mean()),
                ci=np.percentile(sample,[2.5,97.5],method="linear").tolist(),
                seeds=delta.mean(1).tolist(),
                worst=float(trajectories.max()),best=float(trajectories.min()))
    return out


def verify_pairs(scores, result):
    """Rebuild the frozen draws by direct indexing, including repeated roots."""
    _scores(scores)
    keys = {name+suffix for name in scores for suffix in ("_E_A","_E_R","_A_R")}
    if not isinstance(result,dict) or set(result) != keys:
        raise ValueError("contrast coverage")
    # spawn_key explicitly identifies the two children of SeedSequence(261285).
    i = np.random.default_rng(np.random.SeedSequence(261285,spawn_key=(0,))).integers(
        0,7,size=(4000,7))
    j = np.random.default_rng(np.random.SeedSequence(261285,spawn_key=(1,))).integers(
        0,24,size=(4000,24))
    for metric, x in scores.items():
        for suffix, left, right in (("_E_A",2,1),("_E_R",2,0),("_A_R",1,0)):
            key = metric+suffix
            got = result[key]
            # Pair each window first, then average all 16 within each trajectory.
            d = np.sum(x[:,left]-x[:,right],axis=2)/16
            draws = np.empty(4000)
            for start in range(0,4000,200):
                part = slice(start,start+200)
                draws[part] = d[i[part,:,None],j[part,None,:]].mean(2).mean(1)
            draws.sort()
            limits = np.interp([.025*3999,.975*3999],np.arange(4000),draws)
            means = d.sum(0)/7
            expected = dict(diff=means.sum()/24, ci=limits, seeds=d.sum(1)/24,
                            worst=max(means), best=min(means))
            if not isinstance(got,dict) or set(got)!=set(expected):
                raise ValueError("result fields "+key)
            for field,value in expected.items():
                actual = np.asarray(got[field])
                if (actual.dtype.kind not in "fiu" or actual.shape!=np.shape(value)
                        or not np.isfinite(actual).all()
                        or not np.allclose(actual,value,atol=1e-9,rtol=0)):
                    raise ValueError("paired replay mismatch "+key+" "+field)
    return True
