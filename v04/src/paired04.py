"""Paired V0.4 differences in mean per-episode XYZ error (mm)."""
import numpy as np

METHODS = ("ee", "aligned", "raw", "switch", "inject")
CONTRASTS = (("raw", "aligned"), ("aligned", "ee"), ("raw", "ee"),
             ("switch", "raw"), ("switch", "aligned"), ("inject", "aligned"))


def paired(scores, seed=261230, reps=2000):
    """Use identical episode and training-seed ordering across all input arrays.

    A-B is negative when A improves. win_pct counts strictly lower errors for A
    on a 0-100 scale, including ties in the denominator. Each interval is a
    marginal percentile interval over episodes conditional on the three seeds.
    No multiplicity correction. No frames, models or seeds are resampled.
    """
    if not isinstance(scores, dict) or set(scores) != set(METHODS):
        raise ValueError("expected the five V0.4 methods")
    for val, lower in ((seed, 0), (reps, 1)):
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or val < lower:
            raise ValueError("integer seed >= 0 and integer reps >= 1 required")
    reps = int(reps)
    data = {}
    n = None
    for name in METHODS:
        x = np.asarray(scores[name])
        if x.ndim != 2 or x.shape[0] != 3 or x.shape[1] < 1:
            raise ValueError("expected 3 seeds by N nonempty episodes")
        if n is not None and x.shape[1] != n:
            raise ValueError("episode count mismatch")
        n = x.shape[1]
        if x.dtype.kind not in "iuf":
            raise ValueError("errors must be real numbers")
        x = x.astype(np.float64, copy=False)
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError("errors must be finite and nonnegative")
        data[name] = x

    # First pool the fixed training seeds, then give each episode equal weight.
    avg = {k: x.mean(axis=0) for k, x in data.items()}
    delta = np.column_stack([avg[a] - avg[b] for a, b in CONTRASTS])
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    boot = np.empty((reps, len(CONTRASTS)), dtype=np.float64)
    chunk = max(1, 32768 // n)
    for start in range(0, reps, chunk):
        stop = min(reps, start + chunk)
        idx = rng.integers(n, size=(stop - start, n))
        boot[start:stop] = delta[idx].mean(axis=1)
    bounds = np.percentile(boot, [2.5, 97.5], axis=0)
    diffs = {}
    for i, (a, b) in enumerate(CONTRASTS):
        diffs[f"{a}-{b}"] = dict(mean=float(delta[:, i].mean()),
                                ci=bounds[:, i].tolist(),
                                seeds=(data[a] - data[b]).mean(axis=1).tolist(),
                                win_pct=float(100 * np.mean(delta[:, i] < 0)))
    return dict(means={k: float(x.mean()) for k, x in avg.items()}, diffs=diffs)
