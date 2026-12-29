"""Fruit right-arm audit using the unmodified V0.3 USD chain and aligned V0.5 windows."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from coords03 import fk, error, stats


_Q = slice(20, 26)  # right-arm angles in the aligned 52-column feature matrix


def _input(group):
    x, sizes = np.asarray(group["x"]), np.asarray(group["sizes"])
    if (sizes.ndim != 1 or sizes.dtype.kind not in "iu" or not sizes.size or
            np.any(sizes < 3) or x.shape != (sum(map(int, sizes)), 52) or
            x.dtype.kind not in "iuf" or not np.isfinite(x).all()):
        raise ValueError("expected finite V0.5 windows, at least three per episode")
    return x, sizes.astype(np.int64)


def _sample(group, chain, shift, count, simulation):
    x, sizes = group
    start = np.cumsum(sizes)-sizes
    # Leave both neighbours in the same episode, exclude the fixed reference.
    offsets = np.linspace(1, sizes-2, count).round().astype(int)
    ix = (offsets+start).T.ravel()
    ref = np.repeat(start, count)
    xyz = x[ix, 7:10].astype(float)
    r = Rotation.from_euler("xyz", x[ix, 10:13]).as_matrix()
    r0 = Rotation.from_euler("xyz", x[ref, 10:13]).as_matrix()
    # V0.5 starts at t=2. First simulation angles are q[1] and the
    # corresponding wrapped increment is q[1]-q[0]. Multiples of 2*pi
    # cancel under FK. Real records instead use the zero-joint pose.
    first = x[start, _Q].astype(float)
    home = first-x[start, 46:52] if simulation else np.zeros_like(first)
    base = np.repeat(fk(chain, home), count, axis=0)
    p, rot = xyz+base[:, :3, 3], r @ base[:, :3, :3]
    # Independent of the above reference, also compare to the first cache row.
    t0 = np.repeat(fk(chain, first), count, axis=0)
    rel_p = xyz-x[ref, 7:10]+t0[:, :3, 3]
    rel_r = r @ r0.swapaxes(1, 2) @ t0[:, :3, :3]
    q = x[ix, _Q].astype(float)
    def residual(angles, pos=p, rotation=rot):
        t = fk(chain, angles)
        return stats(error(t[:, :3, 3], t[:, :3, :3], pos, rotation))

    axes = [dict(mean=float(v.mean()), sd=float(v.std()), p05=float(np.percentile(v, 5)),
                 p95=float(np.percentile(v, 95))) for v in q.T]
    report = dict(episodes=len(start), n=len(ix), axes=axes, aligned=residual(q),
                  previous=residual(x[ix-1, _Q]), next=residual(x[ix+1, _Q]),
                  shifted=residual(q+shift), relative=residual(q, rel_p, rel_r))
    return report, (p, rot, q)


def _match(sim, real, pose):
    """One nearest simulation neighbour per real point, with replacement.

    A 25 mm displacement or 15 degree rotation has unit feature length.
    Orientation uses the Frobenius chord between rotation matrices. A match
    is retained only if each requested physical tolerance is met.
    """
    def features(p, r):
        if not pose:
            return p/.025
        chord = np.sqrt(8)*np.sin(np.deg2rad(15)/2)
        return np.column_stack([p/.025, r.reshape(-1, 9)/chord])

    p, r, q = real
    a, b, c = sim
    _, ix = cKDTree(features(a, b)).query(features(p, r), k=1, workers=1)
    distance = error(p, r, a[ix], b[ix])
    good = distance[:, 0] <= 25
    if pose:
        good &= distance[:, 1] <= 15
    # Compare to all sim points on the same retained real subset. Joint
    # means follow the model's linear angles. Pairwise gaps wrap to [-pi, pi).
    out = dict(n=int(good.sum()), available=len(ix), pct=float(100*good.mean()),
               distinct_sim=len(np.unique(ix[good])), median=None, before=None,
               after=None, abs_gap=None)
    if good.any():
        delta = q[good]-c[ix[good]]
        short = (delta+np.pi) % (2*np.pi)-np.pi
        out.update(median=np.median(distance[good], 0).tolist(),
                   before=(q[good].mean(0)-c.mean(0)).tolist(),
                   after=delta.mean(0).tolist(), abs_gap=np.abs(short).mean(0).tolist())
    return out


def audit(fit, real, simcheck, realcheck, geometry):
    """Return aggregate right-arm statistics, no per-episode outputs.

    Shift is the observed real_fit minus new_fit mean over all windows, in
    radians. Apply only R2/R6 to checks, leaving the FK reference untouched.
    Recorded poses are mapped back to base coordinates with V0.3 references.
    They do not constitute independent ground truth or calibrated robot data.
    """
    a, b = _input(fit)[0], _input(real)[0]
    sc, rc = _input(simcheck), _input(realcheck)
    count = min(32, int(sc[1].min())-2, int(rc[1].min())-2)
    shift = b[:, _Q].mean(0, dtype=float)-a[:, _Q].mean(0, dtype=float)
    moved = shift*np.array([0, 1, 0, 0, 0, 1])
    chain = geometry["right_arm"]
    sim, src = _sample(sc, chain, moved, count, True)
    obs, dst = _sample(rc, chain, -moved, count, False)
    return dict(samples=count, shift=shift.tolist(), sim=sim, real=obs,
                match=dict(xyz=_match(src, dst, False), pose=_match(src, dst, True)))
