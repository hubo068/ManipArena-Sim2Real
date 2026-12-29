"""V0.8 button gates after temporary faults and at invalid startup."""
import numpy as np
from button07 import adapt, _LIMIT
from gate08 import _lengths, _ramp, _mm, summarize as baseline

SCENARIOS = ("clean", "step", "chatter", "near")
_SPAN = 10
_MS = 50


def startup(z):
    """Inject a missing t=0,1,2 in one or both jaws, per episode.

    Use the same guard as the inference path. Include the next origin where
    available to catch accidental use of t=3 in deciding whether to abstain.
    """
    size = _lengths(z)
    out = dict(episodes=len(size), blocked=0, left_blocked=0, right_blocked=0)
    for lo, n in zip(size.cumsum()-size, size):
        count = min(2, n)
        sl = slice(lo, lo+count)
        for name, sides in (("blocked", [0, 1]), ("left_blocked", [0]), ("right_blocked", [1])):
            start = z["start"][sl].copy()
            x = z["x"][sl].copy()
            start[:, sides] = np.nan
            x[0, np.array([6, 13])[sides]] = np.nan
            # q[1] is reconstructed by the guard from q[2] - delta[2].
            x[:, np.array([32, 39])[sides]] = np.nan
            try:
                adapt(dict(x=x, start=start, sizes=np.array([count])), "guard", "clean")
            except ValueError as exc:
                if str(exc) != "no finite initial reference for at least one jaw":
                    raise
                out[name] += 1
    return out


def prepare(z, scenario):
    """Inject both jaw levels and their differences, preserving clean targets."""
    if scenario not in SCENARIOS:
        raise ValueError("unknown scenario")
    size = _lengths(z)
    t = np.arange(len(z["x"]))-np.repeat(size.cumsum()-size, size)+2
    offset = np.zeros(len(t))
    if scenario in ("step", "near"):
        offset[(t >= 10) & (t < 30)] = .10
        if scenario == "near":
            offset[(t >= 30) & (t < 50)] = .04
    elif scenario == "chatter":
        offset = np.where((t >= 10) & (t < 50), np.where((t-10) % 20 < 10, .04, .06), 0.)
    x = z["x"].copy()
    inc = np.diff(offset, prepend=0.)
    inc[t == 2] = 0.
    x[:, [6, 13]] += offset[:, None]
    x[:, [32, 39]] += inc[:, None]
    v, _ = adapt(dict(z, x=x), "guard", "clean")
    distance = np.max(np.abs(v["x"][:, [6, 13]]-v["start"]), axis=1)
    if not np.isfinite(distance).all():
        raise ValueError("guard failed to repair a reading")
    state, smooth = _ramp(distance, size)
    return v, dict(hard=distance > _LIMIT, smooth=smooth, state=state, fault=offset != 0.)


def _latency(active, post):
    """First off in 10 clean origins. Continuing through the last is censored."""
    off = ~active[post]
    recovered = off.any(axis=1)
    ms = _MS*np.argmax(off[recovered], axis=1)
    return dict(median_ms=float(np.median(ms)) if len(ms) else None,
                p95_ms=float(np.percentile(ms, 95)) if len(ms) else None,
                unrecovered_pct=float(100*(~recovered).mean()) if len(post) else None)


def summarize(z, info, p, q):
    """Score the 10 clean origins immediately after each fault, t+10 targets.

    post_n counts full post-fault spans, equally weighted. For switched
    methods, recovery_n keeps episodes with at least one request during
    injection and a complete post-fault span. Latencies start at zero
    on the first clean origin. Quantiles include observed resets only.
    """
    result = baseline(z, info, p, q)
    size = _lengths(z)
    fault = info["fault"]
    # Each profile contains at most one contiguous injected span per episode.
    last = np.maximum.reduceat(np.where(fault, np.arange(len(fault)), -1),
                               size.cumsum()-size)
    full = (last >= 0) & (last+_SPAN < size.cumsum())
    post = last[full, None]+np.arange(1, _SPAN+1)

    def xyz(a):
        return a[post, 28:42].astype(float).reshape(-1, 2, 7)[:, :, :3]

    d, masked, truth = map(xyz, (p, q, z["y"]))
    for name, row in result.items():
        if name in ("hard", "smooth"):
            request = info["hard" if name == "hard" else "state"]
            weight = info[name]
            triggered = np.logical_or.reduceat(fault & request, size.cumsum()-size)
            selected = post[triggered[full]]
        else:
            request = weight = np.full(len(fault), name == "mask")
            selected = post[:0]
        w = weight[post].astype(float).reshape(-1, 1, 1)
        err = _mm((1-w)*d+w*masked-truth)
        row.update(post_n=len(post), post_xyz=float(err.mean()) if len(post) else None,
                   recovery_n=len(selected))
        for key, active in (("request", request), ("weight", weight > 0)):
            row.update({key+"_"+k: v for k, v in _latency(active, selected).items()})
    return result
