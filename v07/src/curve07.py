"""Offline Cartesian reference curves. Times are in 20 Hz source intervals."""
import numpy as np

KNOTS = np.array([0., 1., 5., 10., 20.])
METHODS = ("linear", "hermite", "carry", "short")


def clock(sizes):
    """Disjoint five-step packets, globally phased 30 Hz ticks per episode."""
    sizes = np.asarray(sizes)
    if sizes.ndim != 1 or sizes.dtype.kind not in "iu" or not len(sizes) or np.min(sizes) < 6:
        raise ValueError("need a complete packet per episode")
    packets = (sizes-1)//5
    local = np.arange(packets.sum())-np.repeat(packets.cumsum()-packets, packets)
    ix = np.repeat(sizes.cumsum()-sizes, packets)+5*local
    lengths = (15*packets)//2
    tick = 2*(np.arange(lengths.sum())-np.repeat(lengths.cumsum()-lengths, lengths)+1)
    k = (tick-1)//15
    row = np.repeat(packets.cumsum()-packets, lengths)+k
    u = tick-15*k
    if not np.array_equal(np.bincount(row), 7+local%2) or not np.all((u > 0) & (u <= 15)):
        raise ValueError("tick schedule drift")
    return ix, local, lengths, row, u


def anchors(pred, x, weights):
    """Relative XYZ positions at 0/1/5/10/20. No access to future labels."""
    p = pred.reshape(-1, 4, 2, 7)[..., :3].reshape(-1, 4, 6).astype(float)
    v = x[:, [26, 27, 28, 33, 34, 35]].astype(float)
    w = np.asarray(weights, dtype=float)
    if w.shape != (4,) or not np.all((w >= 0) & (w <= 1)) or len(x) != len(p):
        raise ValueError("invalid anchors")
    a = (1.-w[None, :, None])*p + (w*KNOTS[1:])[None, :, None]*v[:, None]
    return np.concatenate([np.zeros_like(a[:, :1]), a], axis=1)


def slopes(knots):
    """Shared derivatives, weighted harmonic mean on monotone coordinates."""
    spans = np.diff(KNOTS)
    d = np.diff(knots, axis=1)/spans[None, :, None]
    a, b = d[:, :-1], d[:, 1:]
    w1 = (2*spans[1:] + spans[:-1])[None, :, None]
    w2 = (spans[1:] + 2*spans[:-1])[None, :, None]
    mid = np.divide((w1+w2)*a*b, w1*b+w2*a, out=np.zeros_like(a), where=a*b > 0)
    return np.concatenate([d[:, :1], mid, d[:, -1:]], axis=1)


def sample(knots, v, row, time, method, correction=None):
    """Piecewise linear or cubic Hermite, with optional packet boundary repair."""
    if method not in METHODS or not np.all((time >= 0) & (time <= 20)):
        raise ValueError("curve domain")
    j = np.searchsorted(KNOTS[1:-1], time)
    h = (KNOTS[j+1]-KNOTS[j])[:, None]
    f = (time-KNOTS[j])[:, None]/h
    a, b = knots[row, j], knots[row, j+1]
    if method == "linear":
        return (1-f)*a+f*b
    k = f*f*(3-2*f)
    p = (1-k)*a + k*b + h*f*(1-f)*((1-f)*v[row, j]-f*v[row, j+1])
    if method in ("carry", "short"):
        dp, dv = correction
        length = 2. if method == "short" else 5.
        g = np.minimum(1., time[:, None]/length)
        p += (1-g)**2*((1+2*g)*dp[row]+length*g*dv[row])
    return p


def handoff(knots, v, local):
    """Match the previous forecast at h=5, supplying errors for both fade durations."""
    dp, dv = np.zeros_like(knots[:, 0]), np.zeros_like(v[:, 0])
    i = np.where(local > 0)[0]
    dp[i] = knots[i-1, 2]-knots[i, 0]
    dv[i] = v[i-1, 2]-v[i, 0]
    return dp, dv


def dist(delta):
    return 1000*np.linalg.norm(delta.reshape(-1, 2, 3), axis=2).max(1)


def jumps(knots, v, local, method, correction):
    """Analytical mismatch at replan boundaries in mm and mm/s."""
    i = np.flatnonzero(local > 0)
    if method == "linear":
        prev = (knots[i-1, 2]-knots[i-1, 1])/4
        now = knots[i, 1]-knots[i, 0]
    else:
        prev, now = v[i-1, 2], v[i, 0]
    start = knots[i, 0]
    if method in ("carry", "short"):
        dp, dv = correction
        start = start+dp[i]
        now = now+dv[i]
    return dist(start-knots[i-1, 2]), 20*dist(now-prev)
