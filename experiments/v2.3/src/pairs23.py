"""V2.3 paired errors for one task, with seed and trajectory resampling.

Axes: seed, removal (full, wrist, relation, history), arm (R,A,E),
trajectory, window. All 16 windows always travel with their trajectory.
An increase in error has positive sign. dEA and dER are differences of
contrasts, for example (E-A) after a removal minus (E-A) with full inputs.
"""
import numpy as np

VARIANTS = ("full", "wrist", "relation", "history")
ARMS = ("R", "A", "E")


def _validate(scores):
    if not isinstance(scores, dict) or set(scores) != {"goal", "packet"}:
        raise ValueError("expected both goal and packet errors")
    for label, x in scores.items():
        if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x)
                or x.dtype != np.float64 or x.ndim != 5
                or x.shape[0] not in (2, 3) or x.shape[1:] != (4, 3, 24, 16)
                or not np.isfinite(x).all()):
            raise ValueError("expected finite float64[n,4,3,24,16] for "+label)
    if scores["goal"].shape != scores["packet"].shape:
        raise ValueError("unequal seed rosters")
    return scores["goal"].shape[0]


def _counts(stream, n):
    draw = np.random.default_rng(stream).integers(n, size=(4000, n))
    counts = np.zeros((4000, n))
    np.add.at(counts, (np.arange(4000)[:, None], draw), 1)
    return counts


def compare(scores):
    """Use the same seed and trajectory draws across all 54 contrasts."""
    n = _validate(scores)
    a, b = np.random.SeedSequence(261385).spawn(2)
    seeds, paths = _counts(a, n), _counts(b, 24)
    results = {}
    for metric, x in scores.items():
        cells = dict(zip(VARIANTS, x.transpose(1, 2, 0, 3, 4), strict=True))
        for variant, panel in cells.items():
            r, a, e = panel
            deltas = {"EA": e-a, "ER": e-r, "AR": a-r}
            if variant != "full":
                r0, a0, e0 = cells["full"]
                deltas.update(R=r-r0, A=a-a0, E=e-e0,
                              dEA=(e-a)-(e0-a0), dER=(e-r)-(e0-r0))
            for name, paired in deltas.items():
                d = paired.mean(-1)
                draws = np.einsum("bi,ij,bj->b", seeds, d, paths)/(n*24)
                results[f"{metric}_{variant}_{name}"] = dict(
                    diff=float(d.mean()), seeds=d.mean(1).tolist(),
                    ci=np.percentile(draws, [2.5, 97.5], method="linear").tolist(),
                    worse=int(np.count_nonzero(d.mean(0) > 0)))
    return results


def _check(key, record, d, i, j):
    """Direct Cartesian indexing for all repeated seeds and trajectories."""
    draws = d[i[:, :, None], j[:, None, :]].mean(2).mean(1)
    draws.sort()
    limits = np.interp([.025*3999, .975*3999], np.arange(4000), draws)
    expected = dict(diff=d.sum()/d.size, seeds=d.sum(1)/24, ci=limits)
    if not isinstance(record, dict) or set(record) != {*expected, "worse"}:
        raise ValueError("invalid result fields "+key)
    if type(record["worse"]) is not int or record["worse"] != int((d.sum(0) > 0).sum()):
        raise ValueError("wrong trajectory count "+key)
    for field, value in expected.items():
        actual = np.asarray(record[field])
        if (actual.dtype.kind not in "fiu" or actual.shape != np.shape(value)
                or not np.isfinite(actual).all()
                or not np.allclose(actual, value, rtol=0, atol=1.e-9)):
            raise ValueError("paired replay mismatch "+key+" "+field)


def verify_pairs(scores, result):
    """Reconstruct contrasts by index, then independently replay all draws."""
    n = _validate(scores)
    i = np.random.default_rng(np.random.SeedSequence(261385, spawn_key=(0,))).integers(
        0, n, size=(4000, n))
    j = np.random.default_rng(np.random.SeedSequence(261385, spawn_key=(1,))).integers(
        0, 24, size=(4000, 24))
    if not isinstance(result, dict):
        raise ValueError("contrast mapping required")
    expected = set()
    for metric, x in scores.items():
        for v, variant in enumerate(("full", "wrist", "relation", "history")):
            terms = ("EA", "ER", "AR") + (("R", "A", "E", "dEA", "dER") if v else ())
            for term in terms:
                key = f"{metric}_{variant}_{term}"
                expected.add(key)
                if len(term) == 1:
                    arm = "RAE".index(term)
                    difference = x[:, v, arm]-x[:, 0, arm]
                else:
                    first, ref = ("RAE".index(k) for k in term[-2:])
                    difference = x[:, v, first]-x[:, v, ref]
                    if term.startswith("d"):
                        difference -= x[:, 0, first]-x[:, 0, ref]
                _check(key, result.get(key), difference.sum(-1)/16, i, j)
    if set(result) != expected:
        raise ValueError("unexpected contrasts")
    return True
