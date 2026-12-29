"""Offline reference errors, motion tails and lag sensitivity on common ticks."""
from collections import defaultdict
import numpy as np
from base08 import CFG, DATA, inputs, save, check, obs, scales, digest
from base05 import cache
from train05 import setup
from evaluate08 import record, snapshot, load, predict
from metrics05 import episode_mean
from curve07 import anchors, clock, slopes, dist
from stream08 import schedule, curves, follower
import base07

XYZ = [0, 1, 2, 7, 8, 9]


def evaluate(t, d, z, s, bound, run):
    grid = clock(z["sizes"])
    idx, local, lengths, row, units = grid
    x = z["x"][:, XYZ].astype(float)
    j, r = divmod(units, 3)
    i = idx[row]+j
    truth = x[i]+r[:, None]/3*(x[i+(r != 0)]-x[i])
    start = x[idx[local == 0]]
    skip = lengths.cumsum()-lengths
    one = np.ones(len(row), bool)
    one[skip] = False
    two = one.copy()
    two[skip+1] = False
    out = dict(episodes=len(lengths), packets=len(idx), ticks=len(row), limit=bound,
               omitted=int(sum((z["sizes"]-1) % 5)), profiles={})
    features = obs(z, s, t, "dq")[idx]
    plans = {}
    for profile in CFG["profiles"]:
        plan = schedule(grid, profile)
        plans[profile] = plan
        out["profiles"][profile] = dict(
            dropped=len(idx)-len(plan["take"]), joins=len(plan["valid"]),
            stale=int((plan["active"] != row).sum()), max_ms=float(50*plan["age"].max()),
            methods=defaultdict(list))
    for seed in CFG["seeds"]:
        pred = predict(load(t, seed, "dq", run), features, s)
        p = anchors(pred, z["x"][idx], CFG["velocity"])+x[idx, None]
        v = slopes(p)
        for profile, plan in plans.items():
            methods = out["profiles"][profile]["methods"]
            for method, cmd, pos, vel in curves(p, v, plan):
                if method != "0":
                    check(pos.max() < 1e-9 and vel.max() < 1e-8, "C1 handoff")
                err = dist(cmd-truth)
                lag = dist(follower(cmd, start, lengths)-truth)
                speed = 30*dist(np.diff(cmd, axis=0)[one[1:]])
                d2 = dist(np.diff(cmd, n=2, axis=0)[two[2:]])
                methods[method].append(dict(
                    mean=episode_mean(err, lengths).mean(), p95=np.percentile(err, 95),
                    pos=np.percentile(pos, 95), vel=np.percentile(vel, 95),
                    lag=episode_mean(lag, lengths).mean(), d2=np.percentile(d2, 95),
                    speed=np.percentile(speed, 95), above=100*np.mean(speed > bound)))
    for profile in out["profiles"].values():
        for name, rows in profile["methods"].items():
            profile["methods"][name] = dict(
                seeds=[r["mean"] for r in rows],
                **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]})
    print(t, d, out["ticks"], "ticks", flush=True)
    return out


def main():
    setup()
    meta, run = inputs(), snapshot()
    check([CFG[k] for k in ("source_hz", "tick_hz", "packet_frames", "simulation_hz",
                             "drop_every", "jitter_ticks", "fade_steps")] ==
          [20, 30, 5, 60, 10, [0, 1, 2], [0, 2, 5]], "clock")
    r = record(["replay08.py", "stream08.py", "evaluate08.py"])
    r["curve"] = digest(base07.ROOT/"src/curve07.py")
    for t in CFG["tasks"]:
        fit = cache(t, "new_fit", meta)
        s = scales(fit)
        bound = np.percentile(20*dist(fit["x"][:, [26, 27, 28, 33, 34, 35]].astype(float)), 99)
        del fit
        for d in CFG["subsets"]:
            r["sets"][t+"_"+d] = evaluate(t, d, cache(t, d, meta), s, bound, run)
    save(DATA/"replay.json", r)


if __name__ == "__main__":
    main()
