"""MuJoCo state feedback and comparable reference-driven one-second controls."""
import hashlib
import time
import numpy as np
from base09 import CFG, DATA, inputs, snapshot, record, feature, load, cache, save, check, digest
from base05 import scaler
from train05 import setup
from coords03 import geometry, fk, SIDES
from curve07 import dist
from evaluate08 import predict
from paired08 import paired
from plant09 import Plant, xml
from feedback09 import rollout, GRID, SCHEMES, XYZ
import base07
import base08


def select(size):
    if np.min(size) < 21:
        raise ValueError("insufficient reference observations")
    # One repeatable uniformly sampled start in each trajectory.
    return size.cumsum()-size+np.random.default_rng(261279).integers(size-20)


def reference(log):
    j, r = divmod(GRID, 3)
    p = log[:, XYZ].astype(float)
    return (p[j]+(p[j+(r != 0)]-p[j])*r[:, None]/3.).reshape(-1, 2, 3)


def predictor(t, s, models):
    def infer(x, start, mode):
        z = dict(x=x[None], start=start[None])
        return predict(models[mode], feature(z, s, t, mode), s)[0]
    return infer


def measure(plant, log, start, infer, mode, bound):
    x = log[0]
    pos, cmd, ik, clipped = rollout(plant, x, start, infer, mode, CFG["velocity"], bound,
                                    log if mode == "logged" else None)
    target = reference(log)
    err = dist(pos-target)
    first = x[XYZ].reshape(1, 2, 3)
    move = 30*dist(np.diff(pos, axis=0, prepend=first))
    v = 30*dist(np.diff(cmd, axis=0, prepend=first))
    d2 = dist(np.diff(cmd, n=2, axis=0, prepend=first))
    if mode == "limit":
        check(v.max() <= bound+1e-6, "command cap")
    check(len(pos) == 30 and abs(plant.d.time-1.) < 1e-10, "duration")
    return dict(mean=err.mean(), half=err[14], end=err[-1], follow=dist(pos-cmd).mean(),
                ik=100*ik/30, capped=100*clipped/30, p95=err, d2=d2, velocity=move,
                above=100*np.mean(move > bound+1e-6), cmd_above=100*np.mean(v > bound+1e-6))


def summary(records):
    result = {}
    for k in records[0]:
        a = np.stack([v[k] for v in records])
        result[k] = np.percentile(a, 95) if a.ndim == 2 else a.mean()
    return result


def run_task(plant, chains, t, z, fit, run):
    s = scaler(fit)
    bound = np.percentile(20*dist(fit["x"][:, [26, 27, 28, 33, 34, 35]].astype(float)), 99)
    ix = select(z["sizes"])
    q = z["x"][ix, 14:26].astype(float)
    fk0 = [fk(chains[k+"_arm"], q[:, j*6:j*6+6]) for j, k in enumerate(SIDES)]
    for i, angle in enumerate(q):
        plant.reset(angle)
        _, p, r = plant.observe()
        for j, f in enumerate(fk0):
            check(np.max(np.abs(f[i, :3, 3]-p[j])) < 1e-9 and
                  np.max(np.abs(f[i, :3, :3]-r[j])) < 1e-9, "USD kinematics")
    stats, means = ({k: [] for k in SCHEMES} for _ in range(2))
    begin = time.monotonic()
    for seed in CFG["seeds"]:
        infer = predictor(t, s, {k: load(t, seed, k, run) for k in ("ee", "dq")})
        for mode in SCHEMES:
            rows = [measure(plant, z["x"][i:i+21], z["start"][i], infer, mode, bound) for i in ix]
            stats[mode].append(summary(rows))
            means[mode].append([row["mean"] for row in rows])
        print(t, seed, len(ix), "starts", round(time.monotonic()-begin, 2), flush=True)
    out = dict(n=len(ix), bound=bound, schedule=hashlib.sha256(ix.tobytes()).hexdigest(),
               methods={}, differences={})
    for mode, rows in stats.items():
        out["methods"][mode] = {k: np.mean([r[k] for r in rows]) for k in rows[0]}
    for a, b in (("dq", "logged"), ("dq", "one"), ("dq", "ee"), ("smooth", "dq"),
                 ("burst", "dq"), ("repair", "burst"), ("limit", "repair")):
        out["differences"][a+"_"+b] = paired(means[a], means[b], CFG["bootstrap_seed"], CFG["bootstrap"])
    return out


def main():
    setup()
    import mujoco
    meta, run = inputs(), snapshot()
    chains = geometry()
    plant = Plant(chains)
    result = record("feedback", "loop", "plant")
    result["mujoco"] = mujoco.__version__
    result["mjcf"] = hashlib.sha256(xml(chains).encode()).hexdigest()
    result["prior"] = {n: digest(base08.ROOT/"src"/(n+"08.py")) for n in ("evaluate", "paired", "stream")}
    result["curve"] = digest(base07.ROOT/"src/curve07.py")
    for t in CFG["tasks"]:
        result["sets"][t] = run_task(plant, chains, t, cache(t, "real_check", meta),
                                     cache(t, "new_fit", meta), run)
        save(DATA/"loop_progress.json", result)
    save(DATA/"loop.json", result)


if __name__ == "__main__":
    main()
