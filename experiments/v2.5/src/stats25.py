"""Paired view and budget comparisons for one V2.5 task.

Axes are seed, view, training arm, trajectory and window. Each bootstrap
sample draws seeds and whole trajectories independently and applies the
same indices to every paired arm, view and metric.
"""
import numpy as np

from pairs23 import _counts, _check

VIEWS = ("full", "face", "dual", "motion", "coord", "joint")
ARMS = ("R", "A", "E")
PAIRS = (("face", "full"), ("dual", "full"), ("motion", "full"), ("coord", "full"),
         ("joint", "motion"), ("joint", "coord"), ("joint", "full"), ("joint", "face"), ("joint", "dual"))


def _validate(arr):
    if not isinstance(arr, dict) or set(arr) != {"goal", "packet"}:
        raise ValueError("expected goal and packet errors")
    for label, x in arr.items():
        if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x)
                or x.dtype != np.float64 or x.ndim != 5
                or x.shape[0] not in (2, 3) or x.shape[1:] != (6, 3, 24, 16)
                or not np.isfinite(x).all()):
            raise ValueError("expected finite float64[n,6,3,24,16] for "+label)
    if arr["goal"].shape != arr["packet"].shape:
        raise ValueError("different seed rosters")
    return arr["goal"].shape[0]


def compare(arr):
    """A positive error difference favors the second view or arm."""
    n = _validate(arr)
    s, t = np.random.SeedSequence(261585).spawn(2)
    seeds, paths = _counts(s, n), _counts(t, 24)
    stats = {}

    def add(key, delta):
        d = delta.mean(-1)
        draws = np.einsum("bi,ij,bj->b", seeds, d, paths)/(n*24)
        stats[key] = dict(diff=float(d.mean()), seeds=d.mean(1).tolist(),
                          ci=np.percentile(draws, [2.5, 97.5], method="linear").tolist(),
                          worse=int(np.count_nonzero(d.mean(0) > 0)))

    for metric, panel in arr.items():
        views = dict(zip(VIEWS, panel.transpose(1, 2, 0, 3, 4), strict=True))
        for view, (r, a, e) in views.items():
            for term, delta in (("EA", e-a), ("ER", e-r), ("AR", a-r)):
                add(f"{metric}_{view}_{term}", delta)
        for left, right in PAIRS:
            for arm, delta in zip(ARMS, views[left]-views[right], strict=True):
                add(f"{metric}_{left}-{right}_{arm}", delta)
    return stats


def verify_pairs(arr, stats):
    """Replay all 90 estimates by direct indexing rather than count weights."""
    n = _validate(arr)
    if not isinstance(stats, dict):
        raise ValueError("contrast mapping required")
    i = np.random.default_rng(np.random.SeedSequence(261585, spawn_key=(0,))).integers(
        0, n, size=(4000, n))
    j = np.random.default_rng(np.random.SeedSequence(261585, spawn_key=(1,))).integers(
        0, 24, size=(4000, 24))
    expected = set()
    for metric, x in arr.items():
        for v, view in enumerate(("full", "face", "dual", "motion", "coord", "joint")):
            for term, a, b in (("EA", 2, 1), ("ER", 2, 0), ("AR", 1, 0)):
                key = f"{metric}_{view}_{term}"
                expected.add(key)
                d = (x[:, v, a] - x[:, v, b]).sum(-1)/16
                _check(key, stats.get(key), d, i, j)
        for term, a, b in (("face-full", 1, 0), ("dual-full", 2, 0),
                           ("motion-full", 3, 0), ("coord-full", 4, 0),
                           ("joint-motion", 5, 3), ("joint-coord", 5, 4), ("joint-full", 5, 0),
                           ("joint-face", 5, 1), ("joint-dual", 5, 2)):
            for branch, arm in enumerate("RAE"):
                key = f"{metric}_{term}_{arm}"
                expected.add(key)
                d = (x[:, a, branch] - x[:, b, branch]).sum(-1)/16
                _check(key, stats.get(key), d, i, j)
    if set(stats) != expected:
        raise ValueError("unexpected contrasts")
    return True
