"""Calibration and abstention for an auxiliary relation forecast only.

The first 8 internal trajectories set the temperature. All reported errors
cover the remaining 16 trajectories. Rejected pairs predict zero displacement
and stay in every applicable denominator. No model parameter is updated.
"""
import math

import numpy as np


SPLIT = 8 * 16
TEMPERATURES = (1, 2, 4, 8)
CUTOFF = .75
SIZE = np.array([320, 180], dtype=np.float32)


def _array(row, name, shape):
    x = row.get(name)
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x)
            or x.shape != shape or x.dtype.kind not in "fiub" or not np.isfinite(x).all()):
        raise ValueError("invalid field " + name)
    return x


def _scale(p, t):
    q = np.clip(p, 1.e-6, 1.-1.e-6)
    # Preserve the exact inclusive rejection boundary at T=1.
    return q if t == 1 else 1./(1.+np.exp((np.log1p(-q)-np.log(q))/t))


def _choose(p, moving):
    if not p.size:
        return 1
    losses = [np.square(_scale(p, t)-moving).mean() for t in TEMPERATURES]
    return TEMPERATURES[int(np.argmin(losses))]


def _measure(valid, y, p, d, key):
    moving = np.linalg.norm(y, axis=-1) >= 8.
    use = valid[:SPLIT]
    temps = [_choose(seed[:SPLIT][use], moving[:SPLIT][use]) for seed in p]
    take = valid.copy()
    take[:SPLIT] = False
    if key == "moving":
        take &= moving
    elif key == "still":
        take &= ~moving
    target = y[take].astype(float)
    truth = moving[take]
    raw = p[:, take]
    adj = np.stack([_scale(v, t) for v, t in zip(raw, temps, strict=True)])
    delta = d[:, take]

    def error(weight):
        return np.linalg.norm(delta*weight[..., None]-target, axis=-1)

    values = dict(
        brier=(raw-truth)**2, cal_brier=(adj-truth)**2,
        constant=(.5-truth)**2, zero=np.linalg.norm(target, axis=-1),
        soft=error(raw), cal_soft=error(adj),
        reject=error(raw*(raw >= CUTOFF)), cal_reject=error(adj*(adj >= CUTOFF)),
        accept=raw >= CUTOFF, cal_accept=adj >= CUTOFF,
        conditional=error(np.ones_like(raw)), accuracy=(raw >= .5) == truth,
        prob=raw, cal_prob=adj)
    summary = {k: float(v.mean()) if v.size else None for k, v in values.items()}
    return dict(n=len(truth), moving=int(truth.sum()), cal_n=int(use.sum()),
                temperatures=temps, **summary)


def _verify(sem, series, arm, rows):
    """Check the vectorized fit and every reported mean by direct scalar arithmetic."""
    def temperature(v, t):
        v = min(max(v, 1.e-6), 1.-1.e-6)
        return v if t == 1 else 1./(1.+((1.-v)/v)**(1./t))

    def entries(h, lo, hi):
        for i in range(lo, hi):
            for j in range(3):
                if sem["real_check_mask"][i, h, 2*j]:
                    x, y = sem["real_check_y"][i, h, 2*j:2*j+2].astype(np.float32)*SIZE
                    # Keep the motion threshold on the same f32 scale as training.
                    move = bool(np.float32(math.sqrt(float(x*x+y*y))) >= 8.)
                    yield i, j, float(x), float(y), move

    for key, row in rows.items():
        h = {"100": 0, "500": 1}.get(key, 2)
        fit = list(entries(h, 0, 128))
        test = list(entries(h, 128, 384))
        if key in ("moving", "still"):
            test = [e for e in test if e[-1] == (key == "moving")]
        if (row["n"], row["moving"], row["cal_n"]) != (
                len(test), sum(e[-1] for e in test), len(fit)):
            raise ValueError("calibration split or stratum count")
        pairs = []
        for seed, t in zip(series, row["temperatures"], strict=True):
            scores = seed[arm+"_prob"]
            loss = {k: math.fsum((temperature(float(scores[i, h, j]), k)-m)**2
                                  for i, j, _, _, m in fit) for k in (1, 2, 4, 8)}
            best = min(loss, key=loss.get)
            if t != best and abs(loss[t]-loss[best]) > 1.e-12:
                raise ValueError("calibration temperature")
            for i, j, x, y, move in test:
                u, v = seed[arm+"_delta"][i, h, 2*j:2*j+2].astype(float)*[320., 180.]
                p = float(scores[i, h, j])
                q = temperature(p, t)
                def dist(w):
                    return math.hypot(w*u-x, w*v-y)
                pairs.append(dict(brier=(p-move)**2, cal_brier=(q-move)**2, constant=.25,
                                  zero=math.hypot(x, y), soft=dist(p), cal_soft=dist(q),
                                  reject=dist(p if p >= .75 else 0.),
                                  cal_reject=dist(q if q >= .75 else 0.),
                                  accept=p >= .75, cal_accept=q >= .75,
                                  conditional=dist(1.), accuracy=(p >= .5) == move,
                                  prob=p, cal_prob=q))
        for name in row.keys()-{"temperatures", "cal_n", "n", "moving"}:
            if not pairs:
                if row[name] is not None:
                    raise ValueError("metric without labels")
                continue
            ref = math.fsum(pair[name] for pair in pairs)/len(pairs)
            if not math.isfinite(ref) or not math.isclose(row[name], ref, rel_tol=1.e-10, abs_tol=1.e-9):
                raise ValueError("calibration replay " + key + "/" + name)


def evaluate(sem, series, arm):
    """Aggregate seed-pair errors, counting each valid relation once in n.

    conditional scores the displacement head alone on the selected stratum.
    Only the moving stratum is restricted to one-second true movers.
    """
    if arm not in ("R", "A", "E") or not series:
        raise ValueError("training arm or seed roster")
    shape = (384, 3, 6)
    mask = _array(sem, "real_check_mask", shape)
    if not np.isin(mask, (0, 1)).all() or not np.array_equal(mask[..., ::2], mask[..., 1::2]):
        raise ValueError("non-binary or unpaired mask")
    valid = mask[..., ::2].astype(bool)
    y = _array(sem, "real_check_y", shape).astype(np.float32).reshape(384, 3, 3, 2)*SIZE
    p = np.stack([_array(q, arm+"_prob", (384, 3, 3)) for q in series]).astype(float)
    d = np.stack([_array(q, arm+"_delta", shape) for q in series]).astype(float)
    d = d.reshape(len(series), 384, 3, 3, 2)*SIZE
    if not np.isfinite(y).all() or not np.isfinite(d).all() or not np.all((p >= 0.) & (p <= 1.)):
        raise ValueError("invalid normalized labels or predictions")
    rows = {}
    for k, h in (("100", 0), ("500", 1), ("1000", 2), ("moving", 2), ("still", 2)):
        rows[k] = _measure(valid[:, h], y[:, h], p[:, :, h], d[:, :, h], k)
    _verify(sem, series, arm, rows)
    return rows
