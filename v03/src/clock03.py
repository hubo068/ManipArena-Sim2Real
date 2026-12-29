"""V0.3 offline timing study. No simulator or robot access.

Only the adapter accepts predictions. The diagnostic runner substitutes recorded
references to isolate timing, not to measure prediction or closed-loop quality.
All rails use integer units of 1/60 s to avoid packet-wise rounding.
"""
from collections import defaultdict
from numbers import Integral

import numpy as np
from scipy.spatial.transform import Rotation


def _encode(ee):
    """[XYZ, extrinsic xyz radians, jaw] twice -> two [XYZ, jaw, xyzw] rows."""
    ee = np.asarray(ee, dtype=float)
    if (ee.ndim != 2 or ee.shape[1] != 14 or len(ee) == 0
            or not np.isfinite(ee).all()):
        raise ValueError("expected finite (N, 14) targets")
    arms = ee.reshape(-1, 2, 7)
    q = Rotation.from_euler("xyz", arms[:, :, 3:6].reshape(-1, 3)).as_quat()
    return np.concatenate([arms[:, :, [0, 1, 2, 6]], q.reshape(-1, 2, 4)], axis=2)


def _mix(a, b, f):
    """SLERP on the short arc, linear XYZ and jaw. All arrays are batched."""
    f = np.asarray(f, dtype=float).reshape(-1, 1, 1)
    if np.any((f < 0) | (f > 1)) or not np.isfinite(f).all():
        raise ValueError("extrapolation")
    p, q = a[..., 4:], b[..., 4:]
    dot = (p*q).sum(axis=-1, keepdims=True)
    q = np.where(dot < 0, -q, q)
    theta = np.arccos(np.minimum(1., np.abs(dot)))
    # The common SLERP denominator cancels when normalizing the weighted sum.
    near = theta < 1e-7
    v = np.where(near, 1-f, np.sin((1-f)*theta))*p + np.where(near, f, np.sin(f*theta))*q
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return np.concatenate([(1-f)*a[..., :4]+f*b[..., :4], v], axis=-1)


def _rail(x, phase):
    """Evaluate one packet or an entire contiguous run without crossing a forecast."""
    # A 20 Hz target spacing is 3 units, 30 Hz tick spacing is 2 units.
    # When the origin is odd the first tick is only one unit away.
    units = np.arange(2-phase, 3*(len(x)-1)+1, 2)
    i, r = np.divmod(units, 3)
    j = i + (r != 0)
    return units, _mix(x[i], x[j], r/3), i


def resample_packet(anchor, predicted, packet_index, *, jaw_mode="linear"):
    """Return (seconds after anchor, EE14 targets) at the next 7 or 8 global ticks.

    packet_index counts contiguous 250 ms windows from episode start, zero based.
    All five absolute targets must already be available at the anchor. Requires
    a common pose frame and consistent jaw units, no jaw calibration is implied.
    No late packet fallback, left padding, cross-episode state or extrapolation.
    """
    if (isinstance(packet_index, bool) or not isinstance(packet_index, Integral)
            or packet_index < 0 or jaw_mode not in ("linear", "hold")
            or np.shape(anchor) != (14,) or np.shape(predicted) != (5, 14)):
        raise ValueError("invalid packet, clock or jaw mode")
    x = _encode(np.vstack([anchor, predicted]))
    units, out, i = _rail(x, packet_index % 2)
    if jaw_mode == "hold":
        out[:, :, 3] = x[i, :, 3]
    rpy = Rotation.from_quat(out[:, :, 4:].reshape(-1, 4)).as_euler("xyz")
    y = np.concatenate([out[:, :, :3], rpy.reshape(-1, 2, 3), out[:, :, 3:4]], axis=2)
    return units/60., y.reshape(-1, 14)


def _error(a, b):
    """Per-time larger arm error, independently for each of the three quantities."""
    distance = np.linalg.norm(a[..., :3]-b[..., :3], axis=-1)*1000.
    p, q = a[..., 4:], b[..., 4:]
    chord = np.minimum(np.linalg.norm(p-q, axis=-1), np.linalg.norm(p+q, axis=-1))
    angle = np.degrees(4*np.arcsin(np.clip(chord/2, 0., 1.)))
    jaw = abs(a[..., 3]-b[..., 3])
    return np.stack([distance.max(1), angle.max(1), jaw.max(1)], axis=1)


def _measure(ee):
    packets, tail = divmod(len(ee)-1, 5)
    if not packets:
        raise ValueError("no complete packet")
    x = _encode(ee[:5*packets+1])
    units, path, i = _rail(x, 0)
    if len(path) != 15*packets//2:
        raise ValueError("control clock drift")
    # Same packet-local comparison as V0.2. Reset only this diagnostic's origin.
    start = np.arange(0, len(x)-1, 5)
    out = {"direct5": _error(x[start+5], _mix(x[start+3], x[start+4], 1/3))}
    # Odd 20 Hz frames have no coincident 30 Hz tick. Exclude both endpoints.
    # Reconstruct from neighboring ticks. The odd target contributed to the
    # upsampled path, so this is a roundtrip measure and not independent truth.
    odd = np.arange(1, len(x)-1, 2)
    left = (3*odd)//2-1
    out["roundtrip"] = _error(_mix(path[left], path[left+1], .5), x[odd])
    hold = path.copy()
    hold[:, :, 3] = x[i, :, 3]
    out["roundtrip_hold_jaw"] = _error(_mix(hold[left], hold[left+1], .5), x[odd])
    # Independent midpoint test. Neither endpoint interpolation nor the hold
    # baseline receives any odd samples. It simulates 10 to 20 Hz only.
    out["midpoint"] = _error(_mix(x[odd-1], x[odd+1], .5), x[odd])
    out["midpoint_hold"] = _error(x[odd-1], x[odd])
    # Compare all delays on exactly the same target ticks. No pre-episode fill.
    for k in (1, 2, 3):
        out[f"stale{k}"] = _error(path[3-k:len(path)-k], path[3:])
    return np.array([1, packets, len(units), tail], dtype=np.int64), out


def _summarize(rows):
    sizes = np.sum([z[0] for z in rows], axis=0)
    stats = dict(zip(("episodes", "packets", "ticks", "tail_steps"), map(int, sizes)))
    for key in rows[0][1]:
        d = np.concatenate([z[1][key] for z in rows])
        if not np.isfinite(d).all():
            raise ValueError("non-finite timing metric")
        median, p95 = np.percentile(d, [50, 95], axis=0)
        stats[key] = dict(n=len(d), median=median.tolist(), p95=p95.tolist(),
                          xyz_gt10_pct=float(100*np.mean(d[:, 0] > 10)))
    return stats


def run(episodes):
    """Pool within each group by event, with no fitting or episode crossing."""
    groups = defaultdict(list)
    for ep in episodes:
        if ep.fold != "check":
            continue
        if ((ep.domain == "real" and ep.segment != "all")
                or (ep.domain == "new" and ep.segment not in {"early", "late"})
                or ep.domain not in {"real", "new"}):
            raise ValueError("undefined segment")
        measurement = _measure(ep.s[:, :14])
        key = f"{ep.task}_{ep.domain}"
        groups[key].append(measurement)
        if ep.domain == "new":
            groups[f"{key}_{ep.segment}"].append(measurement)
    if not groups:
        raise ValueError("no check episodes")
    return {"columns": ["xyz_mm", "so3_deg", "jaw_raw"],
            "delay_ticks_30hz": [1, 2, 3],
            "groups": {key: _summarize(rows) for key, rows in sorted(groups.items())}}
