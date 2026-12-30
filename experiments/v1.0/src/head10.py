"""Residual translation head. All online inputs precede or equal the update."""
import numpy as np
import torch
from torch import nn
from base09 import feature
from evaluate08 import predict

XYZ = np.array([0, 1, 2, 7, 8, 9])
FIVE = XYZ+14
TWENTY = XYZ+42
SCALE = .05
GOAL_SCALE = .15
SIGMA = .012


def make(seed):
    torch.manual_seed(int(seed))
    return nn.Sequential(nn.Linear(67, 64), nn.SiLU(), nn.Linear(64, 64),
                         nn.SiLU(), nn.Linear(64, 6))


def design(x_norm, d5, goal_gap, phase, enabled):
    """The two ablations share slots and dimensions; only columns 58:64 vary."""
    x, d, g, p = map(np.asarray, (x_norm, d5, goal_gap, phase))
    n = len(x)
    if (x.shape != (n, 52) or d.shape != (n, 6) or g.shape != d.shape
            or p.shape != (n,) or p.dtype.kind not in "iu" or np.any((p < 1) | (p > 3))):
        raise ValueError("expected one state, D5, goal gap and phase 1..3 per row")
    f = np.zeros((n, 67), np.float32)
    f[:, :52] = x
    f[:, 52:58] = d/SCALE
    if enabled:
        f[:, 58:64] = g/GOAL_SCALE
    f[np.arange(n), 63+p.astype(np.int64)] = 1.
    if not np.isfinite(f).all():
        raise ValueError("invalid observation")
    return f


def origins(sizes, seed):
    sizes = np.asarray(sizes)
    if sizes.ndim != 1 or sizes.dtype.kind not in "iu" or np.any(sizes < 1):
        raise ValueError("invalid episode lengths")
    sizes = sizes.astype(np.int64)
    lengths = np.maximum(sizes-15, 0)
    if not lengths.sum():
        raise ValueError("no complete update horizon")
    first = np.arange(lengths.sum())+np.repeat((sizes-lengths).cumsum()-(sizes-lengths), lengths)
    rng = np.random.default_rng([seed, 10])
    phase = rng.integers(1, 4, size=len(first))
    shift = rng.normal(0., SIGMA, (len(first), 6)).astype(np.float32)
    return first, phase, shift


def examples(fit, seed, t, s, model):
    """Build training examples from one simulation fit cache and a fixed D.

    Every initial origin supports all three phases in the same trajectory.
    A common shift at the current and previous pose leaves past deltas intact.
    Demonstration labels are used only to form the regression response.
    """
    first, phase, shift = origins(fit["sizes"], seed)
    current = first+5*phase
    if fit["x"].shape != (sum(map(int, fit["sizes"])), 52):
        raise ValueError("episode boundaries")
    f = np.empty((len(first), 67), np.float32)
    target = np.empty((len(first), 6), np.float32)
    for lo in range(0, len(first), 16384):
        sl = slice(lo, lo+16384)
        i, j = first[sl], current[sl]
        init = dict(x=fit["x"][i], start=fit["start"][i])
        initial_d = predict(model, feature(init, s, t, "dq"), s)
        goal = init["x"][:, XYZ]+initial_d[:, TWENTY]
        now = dict(x=fit["x"][j], start=fit["start"][j])
        now["x"][:, XYZ] += shift[sl]
        norm = feature(now, s, t, "dq")
        d5 = predict(model, norm, s)[:, FIVE]
        f[sl] = design(norm, d5, goal-now["x"][:, XYZ], phase[sl], True)
        target[sl] = (fit["y"][j[:, None], FIVE]-shift[sl]-d5)/SCALE
    if not np.isfinite(target).all():
        raise ValueError("invalid residual labels")
    return f, target


@torch.inference_mode()
def correct(head, x_norm, pred56, goal_gap, phase, enabled):
    """Apply a 50 mm Euclidean cap per arm to the five-step XYZ residual."""
    out = np.asarray(pred56).copy()
    if out.shape != (56,) or out.dtype.kind != "f" or not np.isfinite(out).all():
        raise ValueError("expected finite D forecast")
    f = design(x_norm, out[None, FIVE], np.asarray(goal_gap)[None], np.array([phase]), enabled)
    delta = head(torch.from_numpy(f)).numpy().reshape(2, 3).astype(float)
    if not np.isfinite(delta).all():
        raise ValueError("nonfinite head output")
    delta *= SCALE/np.maximum(1., np.linalg.norm(delta, axis=1, keepdims=True))
    out[FIVE] += delta.ravel()
    return out
