"""Causal button fallback on guarded V0.5 observations; labels are scoring-only."""
import numpy as np
from button07 import adapt, _LIMIT


def _lengths(z):
    n = np.asarray(z["sizes"])
    if (n.ndim != 1 or not n.size or n.dtype.kind not in "iu" or np.any(n < 1)
            or sum(map(int, n)) != len(z["x"])):
        raise ValueError("positive complete episode lengths required")
    return n.astype(np.int64)


def _ramp(distance, lengths):
    """Latch above .05, release after three consecutive readings <= .025."""
    request = np.zeros(len(distance), bool)
    thirds = np.zeros(len(distance), np.int8)
    start = 0
    for size in lengths:
        on, low, level = False, 0, 0
        for i in range(start, start+size):
            low = low+1 if distance[i] <= .025 else 0
            if distance[i] > _LIMIT:
                on = True
            elif low >= 3:
                on = False
            request[i] = on
            level = min(3, level+1) if on else max(0, level-1)
            thirds[i] = level
        start += size
    return request, thirds/3.


def prepare(z, scenario):
    """Inject both jaws before filtering. The fault mask never drives the gate."""
    sizes = _lengths(z)
    t = np.arange(len(z["x"])) - np.repeat(sizes.cumsum()-sizes, sizes) + 2
    if scenario in ("clean", "spike", "step"):
        fault = {"clean": np.zeros(t.shape, bool), "spike": t % 20 == 10,
                 "step": t >= 10}[scenario]
        v, _ = adapt(z, "guard", scenario, .10)
    elif scenario in ("chatter", "burst"):
        x = z["x"].copy()
        if scenario == "chatter":
            fault = t >= 10
            offset = np.where(fault, np.where((t-10) % 20 < 10, .04, .06), 0.)
            inc = np.diff(offset, prepend=0.)
            inc[t == 2] = 0.  # No previous episode's offset.
            x[:, [6, 13]] += offset[:, None]
            x[:, [32, 39]] += inc[:, None]
        else:
            fault = (t-10) % 40 < 3
            x[fault, 6] = x[fault, 13] = np.nan
            # The guard reconstructs both neighboring increments from levels.
            bad = fault | ((t > 2) & np.roll(fault, 1))
            x[bad, 32] = x[bad, 39] = np.nan
        v, _ = adapt(dict(z, x=x), "guard", "clean")
    else:
        raise ValueError("unknown scenario")
    distance = np.max(np.abs(v["x"][:, [6, 13]]-v["start"]), axis=1)
    if not np.isfinite(distance).all():
        raise ValueError("guard failed to repair a reading")
    state, smooth = _ramp(distance, sizes)
    return v, dict(hard=distance > _LIMIT, smooth=smooth, state=state, fault=fault)


def _p95(values):
    return float(np.percentile(values, 95)) if len(values) else None


def _mm(xyz):
    return 1000*np.linalg.norm(xyz, axis=2).max(axis=1)


def summarize(z, info, p, q):
    """Score t+10 increments in raw units. p is D, q is masked D.

    The transition metric isolates the change in mixture weight, using
    same-origin D versus masked-D predictions. The separate absolute jump
    includes the change of forecast origin, observations and target time.
    """
    size = _lengths(z)
    n = len(z["x"])
    start = np.cumsum(size)-size
    adjacent = np.ones(n, bool)
    adjacent[start] = False
    pairs = n-len(size)

    def ten(a):
        a = np.asarray(a)
        if a.shape != (n, 56) or not np.isfinite(a[:, 28:42]).all():
            raise ValueError("finite t+10 predictions and labels required")
        return a[:, 28:42].astype(float).reshape(n, 2, 7)

    d, mask, truth = map(ten, (p, q, z["y"]))
    origin = z["x"][:, :14].reshape(n, 2, 7)[:, :, :3]
    active = np.abs(truth[:, :, 6]).max(1) >= .25
    count = np.add.reduceat(active, start, dtype=np.int64)
    eligible = count > 0

    def event_mean(value):
        if not eligible.any():
            return None
        num = np.add.reduceat(value*active, start)
        return float(np.mean(num[eligible]/count[eligible]))

    result = {}
    off = ~info["fault"]
    disagreement = _mm(mask[:, :, :3]-d[:, :, :3])
    for name, request, w in (("normal", np.zeros(n, bool), np.zeros(n)),
                             ("mask", np.ones(n, bool), np.ones(n)),
                             ("hard", info["hard"], info["hard"].astype(float)),
                             ("smooth", info["state"], info["smooth"])):
        pred = (1-w[:, None, None])*d+w[:, None, None]*mask
        err = _mm(pred[:, :, :3]-truth[:, :, :3])
        jaw = np.abs(pred[:, :, 6]-truth[:, :, 6]).max(1)
        jump = _mm(np.diff(origin+pred[:, :, :3], axis=0)[adjacent[1:]])
        switched = int(np.sum(np.diff(request)[adjacent[1:]]))
        dw = np.abs(np.diff(w, prepend=0.))
        changed = (dw > 0) & adjacent
        result[name] = dict(
            mean=float(np.mean(np.add.reduceat(err, start)/size)), p95=_p95(err),
            active=event_mean(jaw), active_xyz=event_mean(err),
            active_n=int(active.sum()), active_episodes=int(eligible.sum()),
            weight=float(w.mean()), trigger_pct=float(100*request.mean()),
            off_pct=float(100*request[off].mean()) if off.any() else None,
            switches=switched, switch_per_k=1000*switched/pairs if pairs else None,
            changes=int(changed.sum()), gate_p95=_p95(dw[changed]*disagreement[changed]),
            jump_p95=_p95(jump))
    return result
