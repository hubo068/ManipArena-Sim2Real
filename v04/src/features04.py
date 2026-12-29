"""Per-episode V0.4 features and two-horizon relative pose errors.

Input is the V0.3 canonical N x 28 state sequence. Predictions are offsets in
the current base frame. Left and right arms are kept in this order throughout.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def _array(a, minimum):
    a = np.asarray(a)
    if (a.ndim != 2 or a.shape[1] != 28 or len(a) < minimum
            or a.dtype.kind not in "fiu" or not np.isfinite(a).all()):
        raise ValueError(f"expected finite real (N, 28) array, N >= {minimum}")
    return a.astype(np.float64, copy=False)


def _delta(earlier, later, r0, r1):
    result = later - earlier
    relative = r1 @ r0.swapaxes(-1, -2)
    rotvec = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()
    result[:, :, 3:6] = rotvec.reshape(-1, 2, 3)
    return result.reshape(-1, 14)


def build(s, domain):
    """Return independent float32 arrays for t = 2,..,N-6 in a single episode.

    Each input row consists of EE14, q12, previous EE14 increment and previous
    wrapped q12 increment. The simulation alignment shifts only joint channels
    back one sample. EE14 poses use XYZ, extrinsic xyz Euler angles and raw
    jaw per arm. Increments use base-frame rotation vectors instead of Euler
    differences. Labels concatenate increments to t+1 and t+5, respectively.
    """
    if domain not in ("real", "new"):
        raise ValueError("unknown domain")
    s = _array(s, 8)
    n = len(s)
    ee = s[:, :14].reshape(n, 2, 7)
    q = s[:, 14:].reshape(n, 2, 7)[:, :, :6].reshape(n, 12)
    r = Rotation.from_euler("xyz", ee[:, :, 3:6].reshape(-1, 3)).as_matrix()
    r = r.reshape(n, 2, 3, 3)
    # The last increment in this array is needed for the one-step label only.
    one = _delta(ee[1:n-5], ee[2:n-4], r[1:n-5], r[2:n-4])
    five = _delta(ee[2:n-5], ee[7:], r[2:n-5], r[7:])
    with np.errstate(over="raise", invalid="raise"):
        x = np.zeros((n-7, 52), dtype=np.float32)
        x[:, :14] = s[2:n-5, :14]
        x[:, 26:40] = one[:-1]

        def with_joints(lag):
            result = x.copy()
            now = q[2-lag:n-5-lag]
            prev = q[1-lag:n-6-lag]
            result[:, 14:26] = now
            result[:, 40:] = (now-prev+np.pi) % (2*np.pi) - np.pi
            return result

        raw = with_joints(0)
        aligned = with_joints(1) if domain == "new" else raw.copy()
        y = np.concatenate((one[1:], five), axis=1).astype(np.float32)
    return {"ee": x, "aligned": aligned, "raw": raw, "y": y}


def _quaternion(v):
    # exp(rotvec) as XYZW. np.sinc is normalized, including sinc(0) = 1.
    half = np.linalg.norm(v, axis=-1, keepdims=True)*.5
    return np.concatenate([v*(.5*np.sinc(half/np.pi)), np.cos(half)], axis=-1)


def errors(pred, y):
    """Float64 [row, horizon (1,5), metric (mm, degrees, jaw raw)].

    The common current pose cancels from position and jaw differences. For
    rotations, comparing exp(pred) R_t and exp(label) R_t on SO(3) gives the
    same angle as comparing exp(pred) with exp(label). Take each metric's
    maximum over arms separately, allowing different arms to dominate.
    """
    pred, y = _array(pred, 1), _array(y, 1)
    if pred.shape != y.shape:
        raise ValueError("prediction and target shapes differ")
    p, t = (v.reshape(-1, 2, 2, 7) for v in (pred, y))
    xyz = 1000*np.linalg.norm(p[..., :3]-t[..., :3], axis=-1)
    jaw = np.abs(p[..., 6]-t[..., 6])
    qp, qt = _quaternion(p[..., 3:6]), _quaternion(t[..., 3:6])
    # Shorter quaternion chord avoids acos precision loss near zero error.
    chord = np.minimum(np.linalg.norm(qp-qt, axis=-1), np.linalg.norm(qp+qt, axis=-1))
    angle = np.degrees(4*np.arcsin(np.minimum(chord*.5, 1.)))
    out = np.stack([xyz.max(axis=2), angle.max(axis=2), jaw.max(axis=2)], axis=-1)
    if not np.isfinite(out).all():
        raise ValueError("non-finite relative error")
    return out
