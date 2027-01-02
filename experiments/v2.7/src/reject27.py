"""Frozen postprocessing for the one-second auxiliary 2-D displacement only.

Fit one bounded slope on the calibration prefix, with no model updates. Neither
the adjustment nor its labels enter goal generation, actions or the simulator.
Trajectory totals (including counts) allow sparse labels without assigning a
zero error to an unobserved relation.
"""
import math
import numpy as np
import cal26


STRATA = ("still", "moving")
FIELDS = ("zero", "soft", "reject", "cal_reject", "guard", "cal_accept", "guard_accept")
CUT = 8*16


def _slope(v, y):
    # Normalize both vectors by the same scale to cap each pair's influence.
    # One unit of ridge penalty toward half amplitude regularizes tiny splits.
    vv = (v*v).sum(-1)
    vy = (v*y).sum(-1)
    scale2 = np.maximum(32.**2, np.maximum(vv, (y*y).sum(-1)))
    return float(np.clip((.5+(vy/scale2).sum())/(1.+(vv/scale2).sum()), 0., 1.))


def _audit(v, y, valid, gain, rows):
    """Recompute the new gate from individual valid pairs and check each total."""
    num, den = [.5], [1.]
    for i, j in zip(*np.nonzero(valid[:CUT]), strict=True):
        a, b = v[i, j]
        x, z = y[i, j]
        w = 1./max(1024., a*a+b*b, x*x+z*z)
        num.append(w*(a*x+b*z))
        den.append(w*(a*a+b*b))
    fit = min(1., max(0., math.fsum(num)/math.fsum(den)))
    if not math.isclose(gain, fit, rel_tol=1.e-12, abs_tol=1.e-12):
        raise ValueError("guard calibration replay")
    ref = {s+"_"+k: np.zeros(16) for s in STRATA for k in ("guard", "guard_accept", "n")}
    for offset, j in zip(*np.nonzero(valid[CUT:]), strict=True):
        i, track = offset+CUT, offset//16
        x, z = y[i, j].astype(np.float32)
        s = "moving_" if np.float32(math.sqrt(float(x*x+z*z))) >= 8 else "still_"
        a, b = gain*v[i, j]
        if math.sqrt(a*a+b*b) < 8.:
            a = b = 0.
        else:
            ref[s+"guard_accept"][track] += 1
        ref[s+"guard"][track] += math.hypot(a-x, b-z)
        ref[s+"n"][track] += 1
    for k, values in ref.items():
        np.testing.assert_allclose(rows[k], values, rtol=1.e-12, atol=1.e-10)


def evaluate(output, sem, arm):
    """Return 16 per-track sums per metric, with *_n as denominators."""
    # V2.6 validates shapes, masks, finite values and replays its own scores
    # independently. Only the per-seed temperature uses labels for calibration.
    base = cal26.evaluate(sem, [output], arm)
    temp, = base["1000"]["temperatures"]
    valid = sem["real_check_mask"][:, 2, ::2].astype(bool)
    y = sem["real_check_y"][:, 2].astype(np.float32).reshape(-1, 3, 2)*cal26.SIZE
    moving = np.linalg.norm(y, axis=-1) >= 8.
    y = y.astype(float)
    p = output[arm+"_prob"][:, 2].astype(float)
    q = cal26._scale(p, temp)
    d = output[arm+"_delta"][:, 2].astype(float).reshape(-1, 3, 2)*cal26.SIZE
    v = np.maximum(2.*q-1., 0.)[..., None]*d
    fit = valid[:CUT]
    gain = _slope(v[:CUT][fit], y[:CUT][fit])
    guard = gain*v
    accept = np.linalg.norm(guard, axis=-1) >= 8.

    def error(prediction):
        return np.linalg.norm(prediction-y, axis=-1)

    values = dict(zero=error(0.), soft=error(p[..., None]*d),
                  reject=error((p*(p >= .75))[..., None]*d),
                  cal_reject=error((q*(q >= .75))[..., None]*d),
                  guard=error(guard*accept[..., None]), cal_accept=q >= .75,
                  guard_accept=accept)
    rows = {}
    for s in STRATA:
        use = valid & (moving == (s == "moving"))
        for k, value in dict(n=use, **values).items():
            rows[s+"_"+k] = np.where(use, value, 0.)[CUT:].reshape(16, -1).sum(1)
    _audit(v, y, valid, gain, rows)
    for key, row in summarize([rows]).items():
        ref = base["1000" if key == "all" else key]
        if row["n"] != ref["n"]:
            raise ValueError("V2.6 valid pair count")
        if row["n"]:
            for k in ("zero", "soft", "reject", "cal_reject", "cal_accept"):
                np.testing.assert_allclose(row[k], ref[k], rtol=1.e-10, atol=1.e-9)
    return rows


def summarize(series):
    """Average seeds first and weight equally per labeled pair, as in V2.6."""
    if not series:
        raise ValueError("no seeds")
    result = {}
    for s in STRATA:
        n = np.stack([r[s+"_n"] for r in series])
        if (n.shape != (len(series), 16) or not np.all(n == n[0])
                or not np.isin(n, np.arange(49)).all()):
            raise ValueError("inconsistent relation counts across seeds")
        row = dict(n=int(n[0].sum()))
        for k in FIELDS:
            column = np.stack([r[s+"_"+k] for r in series])
            if (column.shape != n.shape or not np.isfinite(column).all() or (column < 0).any()
                    or column[n == 0].any() or (k.endswith("accept") and (column > n).any())):
                raise ValueError("invalid trajectory totals")
            row[k] = float(column.mean(0).sum())
        result[s] = row
    result["all"] = {k: result["still"][k]+result["moving"][k] for k in result["still"]}
    for row in result.values():
        for k in FIELDS:
            row[k] = row[k]/row["n"] if row["n"] else None
    return result
