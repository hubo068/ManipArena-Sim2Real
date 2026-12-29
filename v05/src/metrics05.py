"""Four-horizon pose errors and paired, equal-episode comparisons for Sim V0.5."""
import numpy as np


def _sqnorm(v):
    return np.einsum("...i,...i->...", v, v)


def _quat(v):
    half = .5 * np.sqrt(_sqnorm(v))
    scale = .5 * np.sinc(half / np.pi)
    return v * scale[..., None], np.cos(half)


def _angle(p, t):
    # Both increments premultiply the same current rotation, which cancels.
    # Use the shorter quaternion chord to handle wrap and very small angles.
    u, c = _quat(p)
    v, d = _quat(t)
    chord2 = np.minimum(_sqnorm(u-v) + (c-d)**2, _sqnorm(u+v) + (c+d)**2)
    return np.degrees(4 * np.arcsin(np.minimum(.5 * np.sqrt(chord2), 1.)))


def errors(pred, y):
    """Compare [N,56] increments. Return [N,4,3] mm, degrees and raw jaw.

    Each horizon contains two arms with XYZ (m), rotation vector (rad) and
    jaw displacement. Reduce the arms independently for each metric.
    """
    pred, y = np.asarray(pred), np.asarray(y)
    if (pred.ndim != 2 or pred.shape[1] != 56 or len(pred) == 0 or pred.shape != y.shape
            or pred.dtype.kind not in "iuf" or y.dtype.kind not in "iuf"):
        raise ValueError("expected two matching real [N,56] arrays with N > 0")
    out = np.empty((len(pred), 4, 3), np.float64)
    # Bound all float64 temporaries independently of evaluation set size.
    for start in range(0, len(pred), 4096):
        sl = slice(start, start+4096)
        p, t = (a[sl].astype(np.float64, copy=False).reshape(-1, 4, 2, 7) for a in (pred, y))
        if not (np.isfinite(p).all() and np.isfinite(t).all()):
            raise ValueError("non-finite prediction or target")
        out[sl, :, 0] = 1000 * np.sqrt(_sqnorm(p[..., :3]-t[..., :3]).max(axis=2))
        out[sl, :, 1] = _angle(p[..., 3:6], t[..., 3:6]).max(axis=2)
        out[sl, :, 2] = np.abs(p[..., 6]-t[..., 6]).max(axis=2)
    if not np.isfinite(out).all():
        raise ValueError("non-finite errors")
    return out


def episode_mean(err, sizes):
    """Average contiguous windows within episodes, retaining all trailing axes."""
    err, sizes = np.asarray(err), np.asarray(sizes)
    if (err.ndim < 1 or err.dtype.kind not in "iuf" or sizes.ndim != 1
            or sizes.dtype.kind not in "iu" or not sizes.size or np.any(sizes < 1)
            or sum(map(int, sizes)) != len(err) or not np.isfinite(err).all()):
        raise ValueError("finite scores and matching positive integer episode sizes required")
    starts = np.cumsum(sizes, dtype=np.intp) - sizes.astype(np.intp)
    sums = np.add.reduceat(err, starts, axis=0, dtype=np.float64)
    return sums / sizes.reshape((-1,) + (1,)*(err.ndim-1))


def paired(a, b, seed=261230, reps=2000):
    """Compare [3,episodes,4] errors on the same seeds, episodes and horizons.

    Negative A-B favors A. CIs are marginal percentile intervals conditional
    on the three seeds. Pool seeds, then resample entire paired episodes with
    replacement, sharing draws across horizons. Ties count in the denominator.
    """
    for val, lower in ((seed, 0), (reps, 1)):
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or val < lower:
            raise ValueError("integer seed >= 0 and reps >= 1 required")
    a, b = np.asarray(a), np.asarray(b)
    if (a.ndim != 3 or a.shape[0] != 3 or a.shape[1] < 1 or a.shape[2] != 4
            or b.shape != a.shape or any(x.dtype.kind not in "iuf" or
            not np.isfinite(x).all() or (x < 0).any() for x in (a, b))):
        raise ValueError("expected matching finite nonnegative [3,episodes,4] scores")
    delta = np.subtract(a, b, dtype=np.float64)
    per_episode = delta.mean(axis=0)
    n, reps = len(per_episode), int(reps)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    boot = np.empty((reps, 4))
    chunk = max(1, 32768 // n)
    for start in range(0, reps, chunk):
        stop = min(start+chunk, reps)
        ix = rng.integers(n, size=(stop-start, n))
        boot[start:stop] = per_episode[ix].mean(axis=1)
    return dict(mean=per_episode.mean(axis=0).tolist(),
                ci=np.percentile(boot, [2.5, 97.5], axis=0).T.tolist(),
                seeds=delta.mean(axis=1).tolist(),
                win_pct=(100 * (per_episode < 0).mean(axis=0)).tolist())
