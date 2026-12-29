"""20 Hz demonstrations to 30 Hz offline reference replay; no control transport."""
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from base07 import CFG, DATA, inputs, save, scales, obs, check
from base05 import cache
from evaluate07 import snapshot, record, predict, load
from train05 import setup
from metrics05 import episode_mean
from clock03 import _encode, _mix, _error
from curve07 import METHODS, anchors, clock, slopes, sample, handoff, jumps, dist

XYZ = [0, 1, 2, 7, 8, 9]


def common(pred, x, idx, row, units, lengths):
    """All methods share jaw and rotation. Interpolate rotations on the short arc."""
    ref = _encode(x[:, :14])
    j, r = divmod(units, 3)
    i = idx[row]+j
    y = _mix(ref[i], ref[i+(r != 0)], r/3.)
    base = ref[idx]
    states = [base]
    origin = Rotation.from_quat(base[:, :, 4:].reshape(-1, 4))
    for h in (0, 1):
        offset = pred[:, 14*h:14*h+14].reshape(-1, 2, 7)
        target = base.copy()
        target[..., :3] += offset[..., :3]
        target[..., 3] += offset[..., 6]
        angle = Rotation.from_rotvec(offset[..., 3:6].reshape(-1, 3))
        target[..., 4:] = (angle*origin).as_quat().reshape(-1, 2, 4)
        states.append(target)
    states = np.stack(states, axis=1)
    left = (units > 3).astype(int)
    alpha = np.where(units <= 3, units/3, (units-3)/12.)
    estimated = _mix(states[row, left], states[row, left+1], alpha)
    angle_jaw = _error(estimated, y)[:, 1:]
    return y[:, :, :3].reshape(-1, 6), episode_mean(angle_jaw, lengths).mean(0)


def packet_scores(z, prediction, schedule):
    idx, local, lengths, row, units = schedule
    x = z["x"]
    truth, aux = common(prediction, x, idx, row, units, lengths)
    knots = anchors(prediction, x[idx], CFG["velocity"])
    knots += x[idx][:, XYZ][:, None]
    v = slopes(knots)
    correction = handoff(knots, v, local)
    keep = np.ones(len(row), bool)
    first = np.cumsum(lengths)-lengths
    keep[first] = keep[first+1] = False
    rows = {}
    for method in METHODS:
        pos = sample(knots, v, row, units/3., method, correction)
        d = dist(pos-truth)
        ep = episode_mean(d, lengths)
        dp, dv = jumps(knots, v, local, method, correction)
        # Suppress both differences that would cross an episode boundary.
        acc = dist(np.diff(pos, n=2, axis=0)[keep[2:]])
        other = dist(np.diff(pos-truth, n=2, axis=0)[keep[2:]])
        rows[method] = dict(mean=ep.mean(), p95=np.percentile(d, 95),
                            pos_jump=np.percentile(dp, 95), vel_jump=np.percentile(dv, 95),
                            d2=np.percentile(acc, 95), d2_error=np.percentile(other, 95),
                            rotation=aux[0], jaw=aux[1])
        if method in ("carry", "short"):
            check(dp.max() < 1e-9 and dv.max() < 1e-8, "boundary mismatch")
    return rows


def fixed(z, prediction, schedule):
    """One-second forecasts scored at 20 Hz, no splicing or second observation."""
    idx, local = schedule[:2]
    n = z["sizes"]
    chosen = 5*local+20 < np.repeat(n, (n-1)//5)
    start = idx[chosen]
    sizes = np.maximum(0, (n-21)//5+1)
    sizes = sizes[sizes > 0]
    check(len(start) == sum(sizes), "one-second origins")
    x = z["x"][:, XYZ]
    prediction = prediction[chosen]
    accum = defaultdict(list)
    for lo in range(0, len(start), 4096):
        ix = start[lo:lo+4096]
        row = np.repeat(np.arange(len(ix)), 20)
        h = np.tile(np.arange(1., 21.), len(ix))
        actual = x[ix[row]+h.astype(int)].astype(float)-x[ix[row]]
        for name, weight, curve in (("model", [0]*4, "linear"),
                                    ("linear", CFG["velocity"], "linear"),
                                    ("hermite", CFG["velocity"], "hermite")):
            p = anchors(prediction[lo:lo+len(ix)], z["x"][ix], weight)
            pred = sample(p, slopes(p), row, h, curve)
            residual = (pred-actual).reshape(-1, 20, 6)
            e = dist(residual).reshape(-1, 20)
            k = dist(residual[:, 5]-2*residual[:, 4]+residual[:, 3])
            accum[name].append(np.column_stack((e.mean(1), e[:, :5].mean(1), k)))
    return {k: episode_mean(np.concatenate(a), sizes).mean(0) for k, a in accum.items()}


def evaluate(t, d, z, s, run):
    sched = clock(z["sizes"])
    idx, local, lengths, row, units = sched
    out = dict(episodes=len(lengths), packets=len(idx), ticks=len(row),
               seven=int(sum(local % 2 == 0)), eight=int(sum(local % 2 == 1)),
               joins=int(sum(local > 0)), omitted=int(sum((z["sizes"]-1) % 5)),
               full=int(np.maximum(0, (z["sizes"]-21)//5+1).sum()),
               full_episodes=int(sum(z["sizes"] >= 21)), models={})
    for m in ("ee", "dq"):
        x = obs(z, s, t, m)[idx]
        packet, whole = defaultdict(list), defaultdict(list)
        for seed in CFG["seeds"]:
            y = predict(load(t, seed, m, run), x, s)
            for name, rec in packet_scores(z, y, sched).items():
                packet[name].append(rec)
            for name, vals in fixed(z, y, sched).items():
                whole[name].append(vals)
        out["models"][m] = dict(
            packet={k: {col: np.mean([r[col] for r in group]) for col in group[0]}
                    for k, group in packet.items()},
            seeds={k: [r["mean"] for r in group] for k, group in packet.items()},
            whole={k: np.mean(group, 0) for k, group in whole.items()})
    print(t, d, out["packets"], out["ticks"], "control references")
    return out


def main():
    setup()
    meta, run = inputs(), snapshot()
    check((CFG["source_hz"], CFG["tick_hz"], CFG["packet_frames"]) == (20, 30, 5), "clock")
    r = record(["replay07.py", "curve07.py", "evaluate07.py"])
    for t in CFG["tasks"]:
        s = scales(cache(t, "new_fit", meta))
        for d in CFG["subsets"]:
            r["sets"][t+"_"+d] = evaluate(t, d, cache(t, d, meta), s, run)
    save(DATA/"replay.json", r)


if __name__ == "__main__":
    main()
