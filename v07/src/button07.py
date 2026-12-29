"""Causal button reference and input-only perturbations on V0.5 windows."""
import numpy as np

_LEVEL = [6, 13]
_DELTA = [32, 39]
_LIMIT = .05


def _guard(g):
    # Bootstrap at the first prediction (t=2). Do not infer a missing history
    # from any samples beyond that origin. With no usable reference, stop.
    valid = np.isfinite(g)
    if not valid[:3].any(0).all():
        raise ValueError("no finite initial reference for at least one jaw")
    clean = g.copy()
    clean[~valid] = np.nan
    ref = np.nanmedian(clean[:3], axis=0)
    for t in (0, 1):
        clean[t] = np.where(valid[t], clean[t], ref)
    clean[1] = np.where(np.abs(clean[1]-ref) > _LIMIT, ref, clean[1])
    # A single large departure is replaced by the three-point median.
    # Two consecutive levels on a new plateau establish that level.
    for arm in range(2):
        a = g[:, arm].tolist()
        a[0:2] = np.where(valid[:2, arm], g[:2, arm], ref[arm]).tolist()
        last = clean[1, arm]
        for i in range(2, len(a)):
            if not valid[i, arm]:
                a[i] = last
            else:
                med = sorted((a[i-2], a[i-1], a[i]))[1]
                # Retain finite raw history, including rejected candidates.
                # Otherwise a sustained change would never be admitted.
                last = med if abs(a[i] - med) > _LIMIT else a[i]
            clean[i, arm] = last
    return clean


def adapt(z, method, scenario, amount=.10):
    """Return a shallow copy with new x/start and window-level diagnostics.

    'initial' changes only t=0. 'bias' changes all readings. 'spike' and
    'drop' affect t=10,30,... on both sides. 'step' starts at t=10.
    The statistics count any-side interventions at legal origins t>=2.
    References use t=0 or the prefix through min(t,4), frozen thereafter.
    """
    if method not in ("first", "median", "guard") or not np.isfinite(amount):
        raise ValueError("invalid method or offset")
    if scenario not in ("clean", "initial", "bias", "spike", "drop", "step"):
        raise ValueError("unknown perturbation")
    if scenario == "drop" and method != "guard":
        raise ValueError("drop requires guard")
    x, start, sizes = (np.asarray(z[k]) for k in ("x", "start", "sizes"))
    if (sizes.ndim != 1 or not sizes.size or sizes.dtype.kind not in "iu"
            or (sizes <= 0).any() or x.shape != (sum(map(int, sizes)), 52)
            or start.shape != (len(x), 2) or x.dtype.kind != "f" or start.dtype.kind != "f"):
        raise ValueError("expected floating V0.5 features and complete episodes")
    out = dict(z, x=x.copy(), start=start.copy())
    triggered = affected = missing = lo = 0
    for n in map(int, sizes):
        sl = slice(lo, lo+n)
        orig = np.empty((n+2, 2), float)
        orig[0] = start[lo]
        orig[2:] = x[sl, :][:, _LEVEL]
        orig[1] = orig[2] - x[lo, _DELTA]
        g = orig.copy()
        if scenario == "bias":
            g += amount
        elif scenario == "initial":
            g[0] += amount
        elif scenario == "step":
            g[10:] += amount
        elif scenario == "spike":
            g[10::20] += amount
        elif scenario == "drop":
            g[10::20] = np.nan
        missing += int((~np.isfinite(g[2:])).any(1).sum())
        affected += int((g[2:] != orig[2:]).any(1).sum())
        if method == "guard":
            used = _guard(g)
            triggered += int((used[2:] != g[2:]).any(1).sum())
        else:
            if not np.isfinite(g).all():
                raise ValueError("nonfinite observations require guard")
            used = g
        if method == "first":
            out["start"][sl] = g[0]
        else:
            for i in range(min(n, 3)):
                out["start"][lo+i] = np.median(used[:i+3], axis=0)
            if n > 3:
                out["start"][lo+3:lo+n] = out["start"][lo+2]
        # Preserve cached increments exactly when neither adjacent reading
        # changed. Repair both the event and the following increment.
        d = np.asarray(x[sl, :][:, _DELTA], dtype=float)
        delta = np.diff(used[1:], axis=0)
        with np.errstate(invalid="ignore"):
            correction = np.diff(used[1:] - orig[1:], axis=0)
        corrected = np.where(np.isfinite(d) & np.isfinite(correction), d+correction, delta)
        out["x"][sl, _LEVEL] = used[2:]
        out["x"][sl, _DELTA] = corrected
        lo += n
    stats = dict(n=len(sizes), windows=len(x), affected=affected, triggered=triggered,
                 missing=missing, initial_episodes=len(sizes) if scenario in ("bias", "initial") else 0,
                 affected_pct=100*affected/len(x), trigger_pct=100*triggered/len(x),
                 missing_pct=100*missing/len(x))
    return out, stats
