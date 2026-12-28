"""Sim V0.1 offline adapters. No file, simulator, network or actuator access.

Inputs use seconds on one episode clock. Canonical vectors use left then right,
each [x_m, y_m, z_m, roll_rad, pitch_rad, yaw_rad, closure_0_to_1].
Predictions are absolute targets in this canonical representation, never deltas.
"""
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _finite(values, name, shape=None):
    a = np.asarray(values, dtype=float)
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError(f"invalid {name}, shape={a.shape}")
    return a


def _times(values, name):
    t = _finite(values, name)
    if t.ndim != 1 or not t.size or np.any(np.diff(t) <= 0):
        raise ValueError(f"{name} must be strictly increasing within one episode")
    return t


def split_native(values, *, layout):
    """Split verified native layouts before any numerical or temporal conversion.

    Apply separately to observation.state and action. Joint fields are retained
    in native units only. Do not infer a frame or sampling rate from a width.
    """
    widths = {"real56_7x6": 56, "real56_tail_unverified": 56, "sim28": 28, "ee14": 14}
    if layout not in widths:
        raise ValueError("unknown record layout")
    x = _finite(values, layout)
    if x.shape[-1:] != (widths[layout],) or not x.size:
        raise ValueError("record width mismatch")
    parts = {"ee": x[..., :14].copy()}
    if layout == "real56_tail_unverified":
        parts["unmapped_raw"] = x[..., 14:].copy()
    elif layout in {"real56_7x6", "sim28"}:
        fields = ("joints", "velocity", "current") if layout == "real56_7x6" else ("joints",)
        groups = x[..., 14:].reshape(*x.shape[:-1], 2, len(fields), 7)
        for k, what in enumerate(fields):
            parts[what + "_raw"] = groups[..., k, :6].copy()
            parts[what + "_jaw_raw"] = groups[..., k, 6].copy()
    return parts


@dataclass(frozen=True)
class Stream:
    """Samples ordered by acquisition, possibly delivered out of order."""
    episode: str
    capture_s: Sequence[float]
    available_s: Sequence[float]
    # Data or references, e.g. row indices and video PTS. No frame decoding needed.
    items: Sequence[object]


@dataclass(frozen=True)
class Aligned:
    time_s: float
    age_s: dict
    items: dict | None  # None masks the entire tick, never a negative array index.


def observations(streams: Mapping[str, Stream], episode: str, decision_s, ticks_s,
                 *, max_age_s, max_skew_s):
    """Strict as-of join. No interpolation of recorded observations or commands."""
    ticks = _times(ticks_s, "observation ticks")
    _finite([decision_s, max_age_s, max_skew_s], "clock and tolerances", (3,))
    if not episode or ticks[-1] > decision_s or min(max_age_s, max_skew_s) < 0:
        raise ValueError("invalid episode, future query or negative tolerance")
    required = {"state", "front", "left", "right"}
    if not required <= set(streams) or set(streams) - required - {"joints"}:
        raise ValueError("expected state, front, left, right and optional joints")
    clocks = {}
    for key, stream in streams.items():
        if stream.episode != episode:
            raise ValueError("mixed episode IDs")
        if len(stream.items) == len(stream.capture_s) == len(stream.available_s) == 0:
            clocks[key] = (np.empty(0), np.empty(0))
            continue
        ts = _times(stream.capture_s, key)
        ready = _finite(stream.available_s, key, ts.shape)
        if len(stream.items) != len(ts) or np.any(ready < ts):
            raise ValueError("clock mismatch or availability before capture")
        clocks[key] = (ts, ready)

    out = []
    for t in ticks:
        ages, indices = {}, {}
        for key, (ts, ready) in clocks.items():
            i = np.searchsorted(ts, t, side="right") - 1
            while i >= 0 and ready[i] > t:
                i -= 1
            ages[key] = None if i < 0 else float(t - ts[i])
            if i >= 0 and ages[key] <= max_age_s:
                indices[key] = i
        items = None
        if len(indices) == len(streams) and max(ages.values()) - min(ages.values()) <= max_skew_s:
            items = {k: streams[k].items[i] for k, i in indices.items()}
        out.append(Aligned(float(t), ages, items))
    return out


def _rigid(matrices, name):
    T = _finite(matrices, name, (2, 4, 4))
    R = T[:, :3, :3]
    if not (np.allclose(T[:, 3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            and np.allclose(R.swapaxes(-1, -2) @ R, np.eye(3), atol=1e-6, rtol=0)
            and np.allclose(np.linalg.det(R), 1, atol=1e-6, rtol=0)):
        raise ValueError(f"{name} must contain two proper rigid transforms")
    return T


def _poses(x):
    """[..., 6] xyz + extrinsic xyz Euler -> [..., 4, 4]."""
    T = np.zeros((*x.shape[:-1], 4, 4))
    T[..., 3, 3] = 1.
    T[..., :3, 3] = x[..., :3]
    T[..., :3, :3] = Rotation.from_euler("xyz", x[..., 3:6].reshape(-1, 3)).as_matrix().reshape(
        *x.shape[:-1], 3, 3)
    return T


def _closure(u):
    if np.any((u < -1e-7) | (u > 1. + 1e-7)):
        raise ValueError("jaw outside calibrated interval")
    return np.clip(u, 0., 1.)


@dataclass(frozen=True)
class Calibration:
    """One explicit calibration per source and channel; no guessed defaults."""
    reference: str  # calibration artifact ID
    channel: str  # 'state' or 'action'
    model_from_base: np.ndarray  # [2, 4, 4]
    reported_from_tcp: np.ndarray  # [2, 4, 4]
    jaw_open: Sequence[float]  # raw readings, left then right
    jaw_closed: Sequence[float]
    convention: str  # 'absolute' or 'world_delta'
    home: np.ndarray | None = None  # [2, 6] required only for 'world_delta'


def convert(ee, calibration: Calibration, *, channel: str, inverse=False):
    """Convert native to model; inverse maps model targets back to native units."""
    c = calibration
    if (not isinstance(c, Calibration) or not isinstance(c.reference, str) or not c.reference.strip()
            or channel not in ("state", "action") or c.channel != channel):
        raise ValueError("missing or mismatched calibration")
    B = _rigid(c.model_from_base, "model_from_base")
    W = _rigid(c.reported_from_tcp, "reported_from_tcp")
    start = _finite(c.jaw_open, "jaw_open", (2,))
    span = _finite(c.jaw_closed, "jaw_closed", (2,)) - start
    if np.any(np.abs(span) < 1e-9):
        raise ValueError("indistinguishable jaw endpoints")
    if c.convention == "world_delta":
        H = _poses(_finite(c.home, "absolute home", (2, 6)))
    elif c.convention != "absolute" or c.home is not None:
        raise ValueError("ambiguous pose convention")

    raw = _finite(ee, "bimanual pose")
    if raw.shape[-1:] != (14,) or not raw.size:
        raise ValueError("expected left/right 14-vector(s)")
    x = raw.reshape(-1, 2, 7)
    T = _poses(x)
    if inverse:
        T = np.linalg.inv(B) @ T @ np.linalg.inv(W)
        if c.convention == "world_delta":
            T[..., :3, 3] -= H[:, :3, 3]
            T[..., :3, :3] = T[..., :3, :3] @ H[:, :3, :3].swapaxes(-1, -2)
        jaw = start + _closure(x[..., 6]) * span
    else:
        if c.convention == "world_delta":
            T[..., :3, 3] += H[:, :3, 3]
            T[..., :3, :3] = T[..., :3, :3] @ H[:, :3, :3]
        T = B @ T @ W
        jaw = _closure((x[..., 6] - start) / span)
    # Compare rotations, not Euler components, across branch cuts and singularities.
    rpy = Rotation.from_matrix(T[..., :3, :3].reshape(-1, 3, 3)).as_euler("xyz")
    out = np.concatenate((T[..., :3, 3], rpy.reshape(-1, 2, 3), jaw[..., None]), axis=-1)
    return out.reshape(raw.shape)


def grid(n, hz, *, elapsed_s=0.):
    """Times of the next n ticks, in seconds from the prediction's anchor."""
    _finite([hz, elapsed_s], "frequency and latency", (2,))
    if hz <= 0 or elapsed_s < 0 or not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("invalid clock parameters")
    return elapsed_s + np.arange(1, n + 1) / hz


def resample(anchor, predicted, predicted_s, requested_s, *, jaw_mode):
    """Interpolate an already predicted packet. No extrapolation or padding."""
    p = _times(predicted_s, "prediction times")
    q = _times(requested_s, "target times")
    if p[0] <= 0 or q[0] <= 0 or q[-1] > p[-1]:
        raise ValueError("query outside the prediction horizon")
    a = _finite(anchor, "measured anchor", (14,))
    y = _finite(predicted, "forecast", (len(p), 14))
    x = np.vstack((a, y)).reshape(-1, 2, 7)
    x[..., 6] = _closure(x[..., 6])
    t = np.r_[0., p]
    out = np.empty((len(q), 2, 7))
    if jaw_mode not in ("linear", "hold"):
        raise ValueError("jaw_mode must be linear or hold")
    for arm in range(2):
        for k in (0, 1, 2, 6):
            out[:, arm, k] = np.interp(q, t, x[:, arm, k])
        if jaw_mode == "hold":
            out[:, arm, 6] = x[np.searchsorted(t, q, side="right") - 1, arm, 6]
        rot = Rotation.from_euler("xyz", x[:, arm, 3:6])
        out[:, arm, 3:6] = Slerp(t, rot)(q).as_euler("xyz")
    return out.reshape(len(q), 14)


def check_absolute_packet(packet, policy_config):
    """Offline preflight for the single-pass absolute, pre-resampled route only.

    Checks config compatibility, not calibration, feasibility or physical safety.
    """
    x = _finite(packet, "native absolute packet")
    if x.ndim != 2 or x.shape[1] != 14 or not len(x):
        raise ValueError("expected a nonempty N by 14 packet")
    if policy_config.get("ee_pose_normalize") is not False:
        raise ValueError("absolute packet requires ee_pose_normalize=false")
    expected = {"action_horizon": len(x), "action_chunk_length": len(x),
                "interpolation_multiplier": 1, "pos_gain": 1., "rot_gain": 1.}
    for key, value in expected.items():
        if isinstance(policy_config.get(key), bool) or policy_config.get(key) != value:
            raise ValueError(f"expected {key}={value} for a prepared absolute packet")
