"""Offline simulation-to-real gripper statistics. No hardware commands or physical units.

Fit a separate readout map per arm, weighting tasks equally and episodes
equally within tasks. Endpoints and polarity are hypotheses, never proof
of finger spacing. The button task is a low-excursion negative control.
"""
import numpy as np


GRASP = ("blocks", "fruit")
TASKS = (*GRASP, "buttons")
ARMS = {"left": 6, "right": 13}
MODES = ("raw", "fixed", "robust", "quantile", "reverse")
LEVELS = np.r_[.01, np.arange(1, 20) / 20, .99]


def _values(rows, col):
    clips = [np.asarray(e.s[:, col], dtype=float) for e in rows]
    if not clips or any(x.ndim != 1 or x.size < 2 or not np.isfinite(x).all() for x in clips):
        raise ValueError("missing clips, short clip, or invalid jaw values")
    return clips


def _distribution(groups):
    """Each list of clips has equal mass. Each clip has equal mass within its group."""
    samples, weights = [], []
    for clips in groups:
        if not clips:
            raise ValueError("empty group")
        for clip in clips:
            samples.append(clip)
            weights.append(np.full(len(clip), 1. / (len(clip) * len(clips))))
    x = np.concatenate(samples)
    order = np.argsort(x, kind="stable")
    cdf = np.cumsum(np.concatenate(weights)[order])
    return x[order], cdf / cdf[-1]


def _q(dist, p):
    x, cdf = dist
    return x[np.searchsorted(cdf, p, side="left")]


def _gap(a, b):
    """Exact W1 via integral of absolute difference of weighted empirical CDFs."""
    grid = np.union1d(a[0], b[0])
    def cdf_at(d):
        return np.r_[0., d[1]][np.searchsorted(d[0], grid[:-1], side="right")]
    return float(np.dot(np.diff(grid), np.abs(cdf_at(a) - cdf_at(b))))


def _knots(src, dst):
    # Keep both anchors. Avoid extremely steep slopes from tied or near-tied inputs.
    margin = .01 * (src[-1] - src[0])
    keep = [0]
    for i in range(1, len(src) - 1):
        if src[i] - src[keep[-1]] >= margin and src[-1] - src[i] >= margin:
            keep.append(i)
    keep.append(len(src) - 1)
    return dict(x=src[keep].tolist(), y=dst[keep].tolist())


def fit_maps(episodes):
    """Accept only a prefiltered fit partition of both grasp tasks."""
    groups = {(t, d): [] for t in GRASP for d in ("new", "real")}
    for e in episodes:
        if e.fold != "fit" or (e.task, e.domain) not in groups:
            raise ValueError("gripper fitting requires fit clips from both grasp tasks")
        groups[e.task, e.domain].append(e)
    maps = {}
    for arm, col in ARMS.items():
        src, dst = [_q(_distribution([_values(groups[t, d], col) for t in GRASP]), LEVELS)
                    for d in ("new", "real")]
        if min(src[-1] - src[0], dst[-1] - dst[0]) < 1.:
            raise ValueError("insufficient jaw excursion for calibration")
        a, b = src[[0, -1]].tolist(), dst[[0, -1]].tolist()
        maps[arm] = {
            "raw": None,
            # Stress-test a rounded target scale. No claim about mechanical stops.
            "fixed": dict(x=[0., 4.5], y=[0., 5.]),
            "robust": dict(x=a, y=b),
            "quantile": _knots(src, dst),
            "reverse": dict(x=a, y=b[::-1]),
        }
    return maps


def map_jaw(values, maps, *, arm, mode):
    """Return (real-scale proxy, strict out-of-range mask), saturating without extrapolation."""
    if arm not in ARMS or mode not in MODES:
        raise ValueError("invalid arm or mode")
    v = np.asarray(values, dtype=float)
    if not v.size or not np.isfinite(v).all():
        raise ValueError("expected finite jaw readings")
    if mode == "raw":
        return v.copy(), np.zeros_like(v, dtype=bool)
    spec = maps[arm][mode]
    x, y = (np.asarray(spec[k], dtype=float) for k in ("x", "y"))
    sign = -1 if mode == "reverse" else 1
    if (x.ndim != 1 or x.shape != y.shape or x.size < 2
            or not (np.isfinite(x).all() and np.isfinite(y).all())
            or (np.diff(x) <= 0).any() or (sign * np.diff(y) < 0).any()
            or sign * (y[-1] - y[0]) <= 0):
        raise ValueError("invalid or nonmonotone calibration knots")
    return np.interp(v, x, y), (v < x[0]) | (v > x[-1])


def _motion(clips, anchors):
    """Time from last sample in one end band to first in the other. Never cross episodes."""
    lo, hi = anchors
    a, b = lo + .2 * (hi - lo), lo + .8 * (hi - lo)
    up, down = [], []
    for v in clips:
        idx = np.flatnonzero((v <= a) | (v >= b))
        side = (v[idx] >= b).astype(int)
        direction, ms = np.diff(side), 50 * np.diff(idx)
        up.extend(ms[direction == 1])
        down.extend(ms[direction == -1])

    def summary(x):
        return dict(n=len(x), median_ms=float(np.median(x)) if x else None,
                    p95_ms=float(np.percentile(x, 95)) if x else None)
    return dict(rising=summary(up), falling=summary(down))


def run(episodes):
    """Evaluate the locked candidates on unpaired check clips. No choice made on check."""
    rows = list(episodes)
    groups = {(t, d, f): [] for t in TASKS for d in ("new", "real") for f in ("fit", "check")}
    for e in rows:
        key = e.task, e.domain, e.fold
        if key not in groups:
            raise ValueError("unexpected evaluation group")
        groups[key].append(e)
    maps = fit_maps(e for e in rows if e.fold == "fit" and e.task in GRASP)
    result = dict(maps=maps, source="new", target="real", units="raw readings",
                  fit_counts={t: {d: len(groups[t, d, "fit"]) for d in ("new", "real")}
                              for t in GRASP}, tasks={})
    for task in TASKS:
        arms = {}
        for arm, col in ARMS.items():
            new, real = [_values(groups[task, d, "check"], col) for d in ("new", "real")]
            ref = _distribution([real])
            anchors = maps[arm]["robust"]["y"]
            tests = {}
            for mode in MODES:
                values, masks = zip(*(map_jaw(x, maps, arm=arm, mode=mode) for x in new))
                mapped = _distribution([values])
                tests[mode] = dict(
                    w1=_gap(mapped, ref),
                    clipped_pct=100 * float(np.mean([np.mean(m) for m in masks])),
                    outside_real_pct=100 * float(np.mean([
                        np.mean((v < anchors[0]) | (v > anchors[1])) for v in values])),
                    q01_q50_q99=_q(mapped, [.01, .5, .99]).tolist(),
                    motion=_motion(values, anchors))
            arms[arm] = dict(real_q01_q50_q99=_q(ref, [.01, .5, .99]).tolist(),
                             real_motion=_motion(real, anchors), methods=tests)
        means = {mode: {k: float(np.mean([arms[a]["methods"][mode][k] for a in ARMS]))
                        for k in ("w1", "clipped_pct", "outside_real_pct")} for mode in MODES}
        result["tasks"][task] = dict(n_new=len(new), n_real=len(real), arms=arms, mean=means)
    return result
