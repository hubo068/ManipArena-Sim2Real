"""Causal aligned inputs and direct, common-origin targets for one episode."""
import numpy as np
from scipy.spatial.transform import Rotation

HORIZONS = (1, 5, 10, 20)


def _validate(a, width, minimum):
    a = np.asarray(a)
    if (a.ndim != 2 or a.shape[1] != width or len(a) < minimum
            or a.dtype.kind not in "fiu" or not np.isfinite(a).all()):
        raise ValueError(f"expected finite numeric (N, {width}) with N >= {minimum}")
    return a


def build(s, domain):
    """Build t=2..N-21 inclusive from canonical states, preserving V0.4 alignment.

    Columns of x are EE14, q12, previous EE14 increment and wrapped dq12.
    Only simulated q and dq use a lag. Each target is relative to t, in
    base coordinates, with a rotation vector for R[t+h] @ R[t].T.
    """
    if domain not in ("new", "real"):
        raise ValueError("unknown domain")
    s = _validate(s, 28, 23).astype(np.float64, copy=False)
    n = len(s)
    count = n - 2 - HORIZONS[-1]
    ee = s[:, :14].reshape(n, 2, 7)
    r = Rotation.from_euler("xyz", ee[:, :, 3:6].reshape(-1, 3)).as_matrix()
    r = r.reshape(n, 2, 3, 3)
    q = s[:, 14:].reshape(n, 2, 7)[:, :, :6].reshape(n, 12)
    first = 1 if domain == "new" else 2
    now = q[first:first+count]
    prev = q[first-1:first-1+count]

    def delta(i, h, size):
        a, b = slice(i, i+size), slice(i+h, i+h+size)
        d = ee[b] - ee[a]
        relative = r[b] @ r[a].swapaxes(-1, -2)
        v = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()
        d[:, :, 3:6] = v.reshape(size, 2, 3)
        return d.reshape(size, 14)

    with np.errstate(over="raise", invalid="raise"):
        one = delta(1, 1, count+1)
        x = np.empty((count, 52), np.float32)
        x[:, :14] = s[2:2+count, :14]
        x[:, 14:26] = now
        x[:, 26:40] = one[:-1]
        x[:, 40:] = (now-prev+np.pi) % (2*np.pi) - np.pi
        start = np.empty((count, 2), np.float32)
        start[:] = s[0, [6, 13]]
        y = np.empty((count, len(HORIZONS), 14), np.float32)
        y[:, 0] = one[1:]
        for k, h in enumerate(HORIZONS[1:], 1):
            y[:, k] = delta(2, h, count)
    return dict(x=x, start=start, y=y.reshape(count, -1))


def velocity(x):
    """Extrapolate the last observed EE increment, without clipping or wrapping."""
    x = _validate(x, 52, 1)
    with np.errstate(over="raise", invalid="raise"):
        v = x[:, None, 26:40].astype(np.float32, copy=False)
        return (v * np.asarray(HORIZONS, np.float32)[:, None]).reshape(len(x), -1)
