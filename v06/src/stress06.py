"""Input-only offset probes and signed t+10 jaw events on V0.5 windows."""
import numpy as np

_JAWS = (6, 13)
_TEN = (28 + 6, 28 + 13)


def perturb(z, kind, amount=0.1):
    """Offset both observed levels and references, or only the stored references.

    Windows start at t >= 2, so the first frame never enters the past increment.
    Labels are increments. Neither perturbation changes the target or the source.
    """
    if kind not in ("bias", "reference") or not np.isfinite(amount):
        raise ValueError("expected bias or reference and a finite offset")
    x, start = np.asarray(z["x"]), np.asarray(z["start"])
    if x.ndim != 2 or x.shape[1] != 52 or start.shape != (len(x), 2):
        raise ValueError("expected x[N,52] and repeated first-frame levels[N,2]")
    out = dict(z)
    out["start"] = start + amount
    if kind == "bias":
        out["x"] = x.astype(np.result_type(x.dtype, np.float32), copy=True)
        out["x"][:, _JAWS] += amount
    return out


def jaw_events(pred, z, threshold=0.25):
    """Micro-average over arm-window pairs, counting reversed events as FP and FN.

    events_episodes counts trajectories with at least one actual active arm.
    An undefined ratio is returned as None, not as a perfect or zero score.
    """
    pred, y, sizes = map(np.asarray, (pred, z["y"], z["sizes"]))
    if (pred.ndim != 2 or pred.shape[1] != 56 or y.shape != pred.shape or
            sizes.ndim != 1 or (sizes.size and sizes.dtype.kind not in "iu") or
            (sizes <= 0).any() or sum(map(int, sizes)) != len(y)):
        raise ValueError("expected matching [N,56] predictions and labels with episode lengths")
    if threshold <= 0 or not np.isfinite(threshold):
        raise ValueError("expected a positive finite threshold")

    def classify(a):
        v = a[:, _TEN]
        if not np.isfinite(v).all():
            raise ValueError("nonfinite t+10 jaw increment")
        return (v >= threshold).astype(np.int8) - (v <= -threshold)

    p, t = classify(pred), classify(y)
    tp = int(np.count_nonzero((p == t) & (t != 0)))
    fp = int(np.count_nonzero(p)) - tp
    fn = int(np.count_nonzero(t)) - tp
    wrong = int(np.count_nonzero(p * t == -1))
    starts = np.cumsum(sizes, dtype=np.intp) - sizes.astype(np.intp)
    episodes = int(np.count_nonzero(np.logical_or.reduceat((t != 0).any(axis=1), starts)))
    return dict(tp=tp, fp=fp, fn=fn, active=tp+fn, wrong_direction=wrong,
                events_episodes=episodes, precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)
