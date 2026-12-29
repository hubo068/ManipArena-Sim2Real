"""Descriptive jaw statistics for unscaled V0.5 windows. No fitted transforms."""
import numpy as np


def _windows(group):
    x, start, sizes = (np.asarray(group[k]) for k in ("x", "start", "sizes"))
    if x.ndim != 2 or x.shape[1] != 52 or start.shape != (len(x), 2):
        raise ValueError("expected x[N,52] and start[N,2]")
    if (sizes.ndim != 1 or not sizes.size or sizes.dtype.kind not in "iu"
            or np.any(sizes <= 0) or sum(map(int, sizes)) != len(x)):
        raise ValueError("expected positive whole-episode window counts summing to N")
    if x.dtype.kind not in "iuf" or start.dtype.kind not in "iuf":
        raise ValueError("expected real jaw readings")
    sizes = sizes.astype(np.int64, copy=False)
    offsets = np.cumsum(sizes) - sizes
    if not np.array_equal(start, np.repeat(start[offsets], sizes, axis=0)):
        raise ValueError("initial jaw readings vary within episode")
    raw = x[:, [6, 13]].astype(np.float64, copy=False)
    delta = x[:, [32, 39]].astype(np.float64, copy=False)
    values = dict(raw=raw, relative=raw-start.astype(np.float64, copy=False), delta=delta)
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("non-finite jaw input")
    return values, sizes, offsets


def _quantiles(x):
    rows = np.percentile(x, [0, 5, 50, 95, 100], axis=0)
    return dict(zip(("min", "p05", "p50", "p95", "max"), rows.tolist()))


def _w1(a, b):
    """Integral of the absolute CDF gap between adjacent pooled observations."""
    a, b = np.sort(a), np.sort(b)
    grid = np.sort(np.concatenate((a, b)))
    gap = a.searchsorted(grid[:-1], side="right") / len(a)
    gap -= b.searchsorted(grid[:-1], side="right") / len(b)
    return float(np.sum(np.abs(gap) * np.diff(grid)))


def profile(fit, z):
    """Report z against same-side simulation-fit ranges for each representation.

    Side pairs are left, right. Quantiles, W1 and side_pct weight every window
    equally. window_pct pools windows with either side out of range. episode_pct
    averages this rate across episodes. All percentages use the 0 to 100 scale.
    """
    ref, _, _ = _windows(fit)
    values, sizes, offsets = _windows(z)
    result = {}
    for key, a in ref.items():
        b = values[key]
        q = _quantiles(a)
        outside = (b < q["min"]) | (b > q["max"])
        any_side = outside.any(axis=1)
        rates = np.add.reduceat(any_side, offsets, dtype=np.int64) / sizes
        result[key] = dict(fit=q, z=_quantiles(b),
                           window_pct=float(100 * any_side.mean()),
                           episode_pct=float(100 * rates.mean()),
                           side_pct=(100 * outside.mean(axis=0)).tolist(),
                           w1=[_w1(ref_side, obs_side) for ref_side, obs_side in zip(a.T, b.T)])
    return result
