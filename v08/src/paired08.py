"""Paired contrasts on a complete crossed seed-by-episode evaluation grid."""
import numpy as np


def _errors(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] == 0 or x.dtype.kind not in "iuf":
        raise ValueError("expected real [seeds >= 2, episodes >= 1] scores")
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("expected finite nonnegative episode errors")
    return x


def paired(a, b, seed=261260, reps=4000):
    """Contrast A minus B with each seed and each trajectory weighted equally.

    The caller supplies matching seeds and whole episodes in identical order.
    The two-way bootstrap independently samples seed and episode indices with
    replacement. All drawn seeds see the SAME episode draw in that replicate.
    episode_ci reuses those episode draws while retaining all original seeds.
    Both intervals are marginal percentile summaries for the observed grid.
    Sparse seed coverage or a single episode limits uncertainty estimation.
    """
    a, b = _errors(a), _errors(b)
    if a.shape != b.shape:
        raise ValueError("seed and episode dimensions must match")
    for v, minimum in ((seed, 0), (reps, 1)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < minimum:
            raise ValueError("expected integer seed >= 0 and integer reps >= 1")
    reps = int(reps)
    seeds_rng, episodes_rng = [
        np.random.Generator(np.random.PCG64(child))
        for child in np.random.SeedSequence(int(seed)).spawn(2)
    ]
    delta = a-b
    s, n = delta.shape
    per_seed, per_episode = delta.mean(1), delta.mean(0)
    loo = (per_seed.sum()-per_seed)/(s-1)
    boot = np.empty((reps, 2))
    # Row multiplicities avoid a [replicates, seeds, episodes] temporary.
    chunk = max(1, 65536//(s+n))
    for lo in range(0, reps, chunk):
        hi = min(reps, lo+chunk)
        rows = seeds_rng.integers(s, size=(hi-lo, s))
        cols = episodes_rng.integers(n, size=(hi-lo, n))
        weights = np.zeros((hi-lo, s))
        np.add.at(weights, (np.arange(hi-lo)[:, None], rows), 1.)
        reduced = (weights/s) @ delta
        boot[lo:hi, 0] = np.take_along_axis(reduced, cols, axis=1).mean(1)
        boot[lo:hi, 1] = per_episode[cols].mean(1)
    bounds = np.percentile(boot, [2.5, 97.5], axis=0)
    return dict(a=float(a.mean()), b=float(b.mean()), diff=float(delta.mean()),
                ci=bounds[:, 0].tolist(), episode_ci=bounds[:, 1].tolist(),
                seeds=per_seed.tolist(), seed_win=int(np.count_nonzero(per_seed < 0)),
                win=float(100*np.mean(per_episode < 0)),
                loo=[float(loo.min()), float(loo.max())])
