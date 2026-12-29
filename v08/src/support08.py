"""Right-arm pose and past motion support in the simulation training sample."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from coords03 import fk

_RADIUS = .025
_ROT_SCALE2 = np.sin(np.deg2rad(15.)/2)**2
_EPS = 1.e-7  # Relative gate tolerance for float32 cache inputs.


def _sample(group, chain, simulation):
    x, sizes = (np.asarray(group[key]) for key in ("x", "sizes"))
    if (sizes.ndim != 1 or sizes.dtype.kind not in "iu" or not sizes.size or
            np.any(sizes < 3) or x.shape != (sum(map(int, sizes)), 52) or
            x.dtype.kind != "f" or not np.isfinite(x).all()):
        raise ValueError("expected finite aligned V0.5 windows with two neighbours")
    sizes = sizes.astype(np.int64)
    starts = np.cumsum(sizes)-sizes
    count = min(32, int(sizes.min())-2)
    offset = np.linspace(1, sizes-2, count).round().astype(int)
    ix = (offset+starts).T.ravel()
    # At the first simulation origin, aligned q[1] minus dq recovers q[0]
    # modulo 2*pi. Real positions and orientations use the zero-joint pose.
    home = np.zeros((len(sizes), 6))
    if simulation:
        home = x[starts, 20:26].astype(float)-x[starts, 46:52]
    base = np.repeat(fk(chain, home), count, axis=0)
    p = x[ix, 7:10]+base[:, :3, 3]
    r = Rotation.from_euler("xyz", x[ix, 10:13]).as_matrix() @ base[:, :3, :3]
    # The fixed positional reference cancels from the previous XYZ increment.
    step = x[ix, 33:36].astype(float)
    mag = np.linalg.norm(step, axis=1)
    moving = mag > .001*(1+_EPS)
    unit = np.divide(step, mag[:, None], out=np.zeros_like(step), where=moving[:, None])
    return dict(ix=ix, count=count, p=p, rot=Rotation.from_matrix(r).as_quat(),
                q=x[ix][:, [21, 25]].astype(float), moving=moving,
                fast=mag > .005*(1+_EPS), unit=unit)


def _matches(pool, query):
    """Gate every neighbour before minimizing the sum of squared scaled distances.

    Use a 25 mm radius, rotation matrix chord at 15 degrees and unit-vector
    chord at 60 degrees. Static-static pairs contribute zero direction cost.
    Break exact ties by training sample order. Do not use either model's error.
    """
    p = query["p"]
    tree = cKDTree(pool["p"])
    matches = {k: np.full(len(p), -1, dtype=int) for k in ("xyz", "pose", "motion")}
    for start in range(0, len(p), 32):
        near = tree.query_ball_point(p[start:start+32], _RADIUS*(1+_EPS),
                                     workers=1, return_sorted=True)
        for i, candidates in enumerate(near, start):
            if not candidates:
                continue
            j = np.asarray(candidates)
            delta = pool["p"][j]-p[i]
            cost = np.einsum("ij,ij->i", delta, delta)/_RADIUS**2
            matches["xyz"][i] = j[cost.argmin()]
            dot = np.einsum("ij,j->i", pool["rot"][j], query["rot"][i])
            rotation = np.maximum(0., 1.-dot**2)/_ROT_SCALE2
            ok = rotation <= 1.+2*_EPS
            if not ok.any():
                continue
            j, cost = j[ok], (cost+rotation)[ok]
            matches["pose"][i] = j[cost.argmin()]
            if query["moving"][i]:
                cosine = np.einsum("ij,j->i", pool["unit"][j], query["unit"][i])
                ok = pool["moving"][j] & (cosine >= .5-_EPS)
                cost += 2.*(1.-np.minimum(1., cosine))
            else:
                ok = ~pool["moving"][j]
            if ok.any():
                matches["motion"][i] = j[ok][cost[ok].argmin()]
    return matches


def _errors(errors, mask):
    if not mask.any():
        return dict(n=0, ee=None, dq=None, gap=None)
    ee, dq = (float(errors[k][mask].mean()) for k in ("ee", "dq"))
    return dict(n=int(mask.sum()), ee=ee, dq=dq, gap=dq-ee)


def _row(pool, query, nearest, mask, errors):
    hit = mask & (nearest >= 0)
    j = nearest[hit]
    row = dict(total=int(mask.sum()), n=len(j), distinct=int(np.unique(j).size),
               pct=100*len(j)/int(mask.sum()) if mask.any() else None,
               hit=_errors(errors, hit), miss=_errors(errors, mask & ~hit),
               median=None, before=None, after=None, abs_gap=None)
    if len(j):
        distance = 1000*np.linalg.norm(query["p"][hit]-pool["p"][j], axis=1)
        dot = np.einsum("ij,ij->i", query["rot"][hit], pool["rot"][j])
        angle = np.rad2deg(2*np.arccos(np.minimum(1., np.abs(dot))))
        q = query["q"][hit]
        delta = q-pool["q"][j]
        wrapped = (delta+np.pi) % (2*np.pi)-np.pi
        row.update(median=[float(np.median(distance)), float(np.median(angle))],
                   before=(q.mean(0)-pool["q"].mean(0)).tolist(),
                   after=delta.mean(0).tolist(), abs_gap=np.abs(wrapped).mean(0).tolist())
    return row


def analyze(fit, z, domain, chains, errors):
    """Fit is new_fit only. Pass one disjoint check group and its seed-mean errors.

    Samples are equally weighted after taking up to 32 uniformly spaced
    interior points per episode. Use all eligible training points with
    replacement. 'fast' (>5 mm in 50 ms) is a subset of 'moving' (>1 mm).
    Errors are the larger-side t+10 XYZ distance in mm. Joint gap arrays
    report R2/R6 in radians. Scores never enter the neighbour search.
    """
    if domain not in ("new", "real") or set(errors) != {"ee", "dq"}:
        raise ValueError("unknown domain or error keys")
    chain = chains["right_arm"]
    pool = _sample(fit, chain, True)
    query = _sample(z, chain, domain == "new")
    e = {}
    for name, x in errors.items():
        x = np.asarray(x)
        if (x.shape != (len(z["x"]),) or x.dtype.kind not in "fiu" or
                not np.isfinite(x).all() or np.any(x < 0)):
            raise ValueError("expected one nonnegative error per window")
        e[name] = x[query["ix"]].astype(float)
    moving = query["moving"]
    groups = dict(all=np.ones_like(moving), still=~moving, moving=moving, fast=query["fast"])
    out = dict(samples=query["count"], pool_samples=pool["count"], pool=len(pool["ix"]),
               episodes=len(z["sizes"]), n=len(moving))
    for name, nearest in _matches(pool, query).items():
        out[name] = {g: _row(pool, query, nearest, mask, e) for g, mask in groups.items()}
    return out
