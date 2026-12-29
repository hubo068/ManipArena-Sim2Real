"""Causal packet playback on a 60 Hz integer clock. Only XYZ is transported."""
import numpy as np
from scipy.signal import lfilter
from curve07 import KNOTS, sample, dist


def schedule(clock, profile):
    idx, local, lengths, row, u = clock
    if profile not in ("ideal", "late", "loss", "mixed"):
        raise ValueError("profile")
    lost = ((local+1) % 10 == 0) & (profile in ("loss", "mixed"))
    delay = np.zeros_like(local)
    if profile == "late":
        delay[local > 0] = 2
    elif profile == "mixed":
        delay = 2*(local % 3)
    # Concatenate timelines but reset the first packet and the phase per episode.
    take = np.flatnonzero(~lost)
    origin = 15*np.arange(len(idx))
    arrive = origin[take]+delay[take]
    ticks = 15*row+u
    # A tick exactly at reception uses the outgoing command, as in V0.7.
    k = np.searchsorted(arrive, ticks, side="left")-1
    active = take[k]
    age = (ticks-origin[active])/3.
    if (np.any(k < 0) or np.any(active > row) or np.any(row-active > local[row])
            or np.any(age > 20) or np.any(age <= 0) or not np.all(np.diff(arrive) > 0)):
        raise ValueError("non-causal or expired packet")
    valid = np.flatnonzero(local[take] > 0)
    return dict(take=take, valid=valid, arrive=arrive, origin=origin, k=k,
                active=active, age=age, elapsed=(ticks-arrive[k])/3.)


def evaluate(p, v, row, t, linear=False, right=False):
    """Position and derivative per 50 ms, using the correct one-sided limit."""
    mode = "linear" if linear else "hermite"
    f = sample(p, v, row, t, mode)
    j = np.searchsorted(KNOTS[1:-1], t, side="right" if right else "left")
    h = (KNOTS[j+1]-KNOTS[j])[:, None]
    d = (p[row, j+1]-p[row, j])/h
    if not linear:
        a = ((t-KNOTS[j])[:, None])/h
        d = (6*a*(1-a)*d+(1-a)*(1-3*a)*v[row, j]+a*(3*a-2)*v[row, j+1])
    return f, d


def fade(dp, dv, elapsed, length):
    u = np.minimum(1., elapsed[:, None]/length)
    return ((1-u)**2*((1+2*u)*dp+length*u*dv),
            6*u*(u-1)*dp/length+(1-u)*(1-3*u)*dv)


def splice(p, v, plan, length):
    """Carry prior forecast at actual arrival, including any unfinished correction."""
    i, take = plan["valid"], plan["take"]
    at, start = plan["arrive"], plan["origin"]
    old, new = take[i-1], take[i]
    x, dx = evaluate(p, v, old, (at[i]-start[old])/3., not length)
    y, dy = evaluate(p, v, new, (at[i]-start[new])/3., not length, right=True)
    dp = np.zeros((len(take), 6))
    dv = np.zeros_like(dp)
    if length:
        dt = (at[i]-at[i-1])/3.
        # With the 0/1/2 tick pattern, short gaps are isolated.
        short = np.flatnonzero(dt < length)
        j = i[short]
        if np.any(np.diff(j) == 1):
            raise ValueError("overlap recursion needed for this profile")
        dp[i], dv[i] = x-y, dx-dy
        add, speed = fade(dp[j-1], dv[j-1], dt[short], length)
        x[short] += add
        dx[short] += speed
        dp[j], dv[j] = x[short]-y[short], dx[short]-dy[short]
    return dp, dv, dist(y+dp[i]-x), 20*dist(dy+dv[i]-dx)


def curves(p, v, plan):
    a, age, k = plan["active"], plan["age"], plan["k"]
    for length in (0, 2, 5):
        dp, dv, pos, vel = splice(p, v, plan, length)
        if length == 0:
            cmd = sample(p, v, a, age, "linear")
        else:
            if length == 2:
                base = sample(p, v, a, age, "hermite")
            cmd = base.copy()
            ix = np.flatnonzero(plan["elapsed"] < length)
            u = plan["elapsed"][ix, None]/length
            cmd[ix] += (1-u)**2*((1+2*u)*dp[k[ix]]+length*u*dv[k[ix]])
        yield str(length), cmd, pos, vel


def follower(cmd, start, lengths, alpha=1/3):
    """Simple per-axis lag sensitivity. No new forecasts from the lagged state."""
    res = np.empty_like(cmd, dtype=float)
    a = 0
    for x, n in zip(start, lengths, strict=True):
        res[a:a+n], _ = lfilter([alpha], [1., alpha-1.], cmd[a:a+n], axis=0,
                                 zi=(1-alpha)*x[None, :])
        a += n
    if a != len(cmd):
        raise ValueError("length mismatch")
    return res
