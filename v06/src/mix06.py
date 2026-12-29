"""Causal multi-horizon position fusion and paired interval summaries."""
import numpy as np
from base06 import CFG, check


def combine(pred, cv, rule):
    """Blend only XYZ at the fixed knots. Rotation and jaw come from the model."""
    check(rule in CFG["velocity_weight"] and pred.ndim == 2 and pred.shape[1] == 56
          and pred.shape == cv.shape and pred.dtype.kind == "f", "anchor format")
    out = pred.copy().reshape(-1, 4, 2, 7)
    a = out[..., :3]
    b = cv.reshape(out.shape)[..., :3]
    w = np.asarray(CFG["velocity_weight"][rule], dtype=pred.dtype)[None, :, None, None]
    a[:] = (1-w)*a+w*b
    return out.reshape(pred.shape)


def pair(a, b):
    """Compare per-episode errors [seeds, episodes], negative favors a."""
    d = np.asarray(a, dtype=float)-np.asarray(b, dtype=float)
    check(d.ndim == 2 and d.shape[0] == 3 and d.shape[1] > 0 and np.isfinite(d).all(), "pair")
    avg = d.mean(0)
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    take = rng.integers(len(avg), size=(CFG["bootstrap"], len(avg)))
    ci = np.percentile(avg[take].mean(1), [2.5, 97.5])
    return dict(diff=avg.mean(), ci=ci, win=100*(avg < 0).mean(), seeds=d.mean(1))


def xyz10(pred, labels):
    def xyz(a):
        return a[:, 28:42].astype(float).reshape(-1, 2, 7)[..., :3]
    return 1000*np.linalg.norm(xyz(pred)-xyz(labels), axis=2).max(axis=1)
