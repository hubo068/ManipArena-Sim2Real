"""Window-weighted fruit diagnostics for seed-averaged ten-step XYZ errors."""
import numpy as np


METHODS = ("ee", "aligned", "q", "dq")


def _array(values, shape):
    x = np.asarray(values)
    if x.shape != shape or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("unexpected shape or non-finite numeric input")
    return x


def _windows(data):
    lengths = np.asarray(data["sizes"])
    if (lengths.ndim != 1 or lengths.dtype.kind not in "iu"
            or not lengths.size or np.any(lengths < 1)):
        raise ValueError("positive integer window counts required")
    return _array(data["x"], (sum(map(int, lengths)), 52))


def _motion(x):
    # Left and right XYZ changes over the previous 50 ms, in millimetres.
    return 1000 * np.maximum(*(np.linalg.norm(x[:, j:j+3].astype(float), axis=1)
                               for j in (26, 33)))


def _channel(a, b, center, scale):
    a, b = a.astype(float), b.astype(float)
    za, zb = (a-center)/scale, (b-center)/scale
    low, high = np.percentile(a, [1, 99], axis=0)
    outside = (b < low) | (b > high)
    axes = []
    for i in range(12):
        axes.append(dict(name=("L" if i < 6 else "R")+str(i % 6 + 1),
                         fit_mean=float(a[:, i].mean()), fit_sd=float(a[:, i].std()),
                         scale=float(scale[i]), p01=float(low[i]), p99=float(high[i]),
                         mean=float(b[:, i].mean()), sd=float(b[:, i].std()),
                         shift=float(zb[:, i].mean()),
                         outside_pct=float(100*outside[:, i].mean())))
    fit_rms, eval_rms = (np.sqrt(np.mean(v*v, axis=1)) for v in (za, zb))
    cut = float(np.percentile(fit_rms, 95))
    stats = dict(axes=axes, worst=max(axes, key=lambda v: abs(v["shift"])),
                 widest=max(axes, key=lambda v: v["outside_pct"]),
                 any_pct=float(100*outside.any(axis=1).mean()), cut=cut)
    return stats, (fit_rms > cut, eval_rms > cut)


def analyze(fit, z, errs):
    """Describe each domain against the same simulation training distribution.

    Use the model's training scales (including floors) and raw linear angles
    as seen by the predictor. Exposure, errors and contributions weight each
    window equally. Positive gap means higher error with aligned joints.
    Percentages use 0 to 100. Ties at a threshold stay in the lower group.
    """
    a, b = _windows(fit), _windows(z)
    mu, sd = (_array(fit[k], (52,)).astype(float) for k in ("xm", "xs"))
    if (sd <= 0).any() or set(errs) != set(METHODS):
        raise ValueError("invalid training scales or error keys")
    loss = {k: _array(errs[k], (len(b),)).astype(float) for k in METHODS}
    if any((v < 0).any() for v in loss.values()):
        raise ValueError("errors must be nonnegative")

    def row(train, test):
        n = int(test.sum())
        means = {k: float(v[test].mean()) if n else None for k, v in loss.items()}
        gap = means["aligned"] - means["ee"] if n else None
        return dict(n=n, pct=100*n/len(b), fit_pct=float(100*train.mean()), **means,
                    gap=gap, contribution=gap*n/len(b) if n else 0.)

    out = dict(overall=row(np.ones(len(a), bool), np.ones(len(b), bool)))
    flags = []
    for key, s in (("q", slice(14, 26)), ("dq", slice(40, 52))):
        stats, (u, v) = _channel(a[:, s], b[:, s], mu[s], sd[s])
        stats.update(inside=row(~u, ~v), outside=row(u, v))
        out[key] = stats
        flags.append((u, v))
    # Joint tails overlap. This four-cell partition counts every window once.
    train, test = (q.astype(int)+2*dq.astype(int) for q, dq in zip(*flags))
    out["joint"] = {k: row(train == i, test == i)
                    for i, k in enumerate(("none", "q", "dq", "both"))}

    ref, obs = _motion(a), _motion(b)
    cut = np.quantile(ref, [1/3, 2/3])
    u, v = (np.searchsorted(cut, x, side="left") for x in (ref, obs))
    bins = {k: row(u == i, v == i) for i, k in enumerate(("low", "mid", "high"))}
    # Empty bins carry no mass on common support. Report both denominators.
    common = [g for g in bins.values() if g["n"] and g["fit_pct"]]
    mass = sum(g["fit_pct"] for g in common)
    gap = sum(g["fit_pct"]*g["gap"] for g in common)/mass if mass else None
    out["speed"] = dict(cut=cut.tolist(), **bins, fit_coverage_pct=mass,
                        coverage_pct=sum(g["pct"] for g in common), standardized_gap=gap)
    return out
