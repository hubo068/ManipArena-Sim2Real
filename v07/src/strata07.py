"""Paired t+10 XYZ error by motion and joint-increment strata."""
import numpy as np

_MODELS = ("ee", "dq", "aligned")


def _array(value, shape):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("expected finite real values with the specified dimensions")
    return a


def _motion(group, mu, sd):
    sizes = np.asarray(group["sizes"])
    if sizes.ndim != 1 or sizes.dtype.kind not in "iu" or not sizes.size or (sizes <= 0).any():
        raise ValueError("expected positive integer episode lengths")
    x = _array(group["x"], (sum(map(int, sizes)), 52))
    # Largest arm displacement over the preceding 50 ms, millimetres.
    speed = 1000*np.maximum(*(np.linalg.norm(x[:, j:j+3].astype(float), axis=1)
                              for j in (26, 33)))
    dq = (x[:, 40:52].astype(float)-mu)/sd
    return speed, np.sqrt(np.mean(dq*dq, axis=1)), sizes.astype(np.intp)


def _row(mask, scores, offsets):
    counts = np.add.reduceat(mask, offsets, dtype=np.int64)
    keep = counts > 0
    if not keep.any():
        return dict(n=0, windows=0, ee=None, dq=None, aligned=None,
                    diff=None, seeds=[None]*3, ci=[None]*2, win=None)
    # Only eligible starts enter each episode mean. Each eligible episode
    # then contributes exactly once, regardless of its number of such starts.
    means = {}
    for k, x in scores.items():
        sums = np.add.reduceat(x*mask, offsets, axis=1, dtype=np.float64)
        means[k] = sums[:, keep]/counts[keep]
    delta = means["dq"]-means["ee"]
    avg = delta.mean(axis=0)
    take = np.random.default_rng(261250).integers(len(avg), size=(2000, len(avg)))
    ci = np.percentile(avg[take].mean(1), [2.5, 97.5])
    return dict(n=len(avg), windows=int(counts.sum()), diff=float(avg.mean()),
                seeds=delta.mean(1).tolist(), ci=ci.tolist(), win=float(100*(avg < 0).mean()),
                **{k: float(a.mean()) for k, a in means.items()})


def strata(fit, z, errors):
    """Use only simulation fit windows for both cuts and joint normalization.

    errors[k] has shape [three paired seeds, evaluation windows] in mm.
    The percentile interval resamples whole eligible episodes after pooling
    the fixed seeds. The separate P95 is window-pooled within each seed.
    """
    mu, sd = (_array(fit[k], (52,))[40:52].astype(float) for k in ("xm", "xs"))
    if (sd <= 0).any() or set(errors) != set(_MODELS):
        raise ValueError("invalid scale or methods")
    speed_fit, rms_fit, _ = _motion(fit, mu, sd)
    speed, rms, sizes = _motion(z, mu, sd)
    scores = {k: _array(errors[k], (3, len(speed))).astype(float, copy=False) for k in _MODELS}
    if any((a < 0).any() for a in scores.values()):
        raise ValueError("expected nonnegative errors")
    cut = np.quantile(speed_fit, [1/3, 2/3])
    high = float(np.percentile(rms_fit, 95))
    bins = np.searchsorted(cut, speed, side="left")
    masks = dict(all=np.ones(len(speed), bool), slow=bins == 0, mid=bins == 1,
                 fast=bins == 2, inside=rms <= high, outside=rms > high)
    if "early" in z:
        flag = np.asarray(z["early"])
        if flag.shape != sizes.shape or flag.dtype.kind != "b":
            raise ValueError("expected one boolean early flag per episode")
        if flag.any() and not flag.all():
            early = np.repeat(flag, sizes)
            masks.update(early=early, late=~early)
    offsets = np.cumsum(sizes)-sizes
    return dict(speed_cut=cut.tolist(), dq_cut=high,
                p95={k: float(np.percentile(a, 95, axis=1).mean()) for k, a in scores.items()},
                rows={k: _row(mask, scores, offsets) for k, mask in masks.items()})
