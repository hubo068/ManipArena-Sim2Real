"""Isolated causal policy callbacks, MuJoCo rollouts and a separate scorer."""
import sys
import json
import time
import numpy as np
from base10 import (CFG, DATA, cache, check, heads, digest, publish, save, read, prev, scaler,
                    stamp, upstream)
from head10 import XYZ, FIVE, correct
from control10 import rollout
from curve07 import dist
from loop09 import reference
from plant09 import Plant
from coords03 import geometry
from evaluate08 import predict
from train05 import setup
from freeze10 import frozen, branch_id, lines, coordinates


class Policy:
    def __init__(self, task, scales, teacher, models):
        self.task, self.scales, self.teacher, self.models = task, scales, teacher, models
        self.timer, self.caps = [], 0

    def __call__(self, x, start, phase, goal, mode):
        begin = time.perf_counter_ns()
        norm = prev.feature(dict(x=x[None], start=start[None]), self.scales, self.task, "dq")
        d = predict(self.teacher, norm, self.scales)[0]
        if phase == 0:
            self.initial = x[XYZ].astype(float).copy()
        elif mode in ("blind", "guided", "reflect", "linear_goal"):
            target = 2*self.initial-goal if mode == "reflect" else goal
            gap = target-x[XYZ]
            before = d[FIVE].copy()
            if mode == "linear_goal":
                # Aim at the endpoint over the remaining packet count, same cap.
                delta = (gap/(4-phase)-before).reshape(2, 3)
                d[FIVE] += (delta/np.maximum(1., np.linalg.norm(delta, axis=1, keepdims=True)/.05)).ravel()
            else:
                model = self.models["blind" if mode == "blind" else "guided"]
                d = correct(model, norm, d, gap, phase, mode != "blind")
            amount = np.linalg.norm((d[FIVE]-before).reshape(2, 3), axis=1).max()
            check(amount < .050001, "residual limit")
            self.caps += int(amount > .049999)
        self.timer.append((time.perf_counter_ns()-begin)*1e-6)
        return d


def measure(pos, cmd, ik, goal, truth, clean):
    err = dist(pos-truth)
    dev = dist(pos-clean)
    follow = dist(pos-cmd)
    check(np.isfinite(err).all() and len(err) == 30, "invalid episode")
    return dict(mean=err.mean(), end=err[-1], half=err[14], late=err[-10:].mean(),
                ik=int(ik), follow=follow.mean(), arrival=dev[7], residual=dev[-10:].mean(),
                goal=dist(goal-truth[-1].ravel())[0], to_goal=dist(goal-pos[-1].ravel())[0],
                d2=np.percentile(dist(np.diff(cmd, 2, axis=0)), 95))


def origin_run(plant, o, policy, z, seed):
    records, clean, traces, goals = [], {}, [], {}
    for case, modes in CFG["cases"].items():
        item = o["other" if case == "alternate" else "main"]
        first, start = (np.array(item[k], np.float32) for k in ("x", "start"))
        for mode in modes:
            key = branch_id(o["task"], seed, o["index"], case, mode)
            policy.timer, policy.caps = [], 0
            pos, cmd, ik, g = rollout(plant, first, start, policy, mode,
                                       o["sign"] if case == "pulse" else 0, case == "warm")
            check(abs(plant.d.time-1.) < 1e-10, "clock")
            if case == "clean":
                clean[mode] = pos.copy()
            if case not in goals:
                goals[case] = g.copy()
            check(np.array_equal(g, goals[case]), "inconsistent goal")
            # Only the scorer gets the future demonstration, after physics ends.
            i = item["row"]
            truth = reference(z["x"][i:i+21])
            y = measure(pos, cmd, ik, g, truth, clean[mode] if case == "pulse" else pos)
            y.update(caps=policy.caps, timer=policy.timer)
            records.append(dict(id=key, **y))
            traces.append(np.stack((pos, cmd)))
    return records, traces


def names(t, seed):
    return [DATA/f"{t}_{seed}.{ext}" for ext in ("jsonl", "npz", "done.json")]


def valid(t, seed):
    path, points, done = names(t, seed)
    a = read(done)
    check(a["src"] == stamp("control", "run", "freeze") and
          a["freeze"] == digest(DATA/"frozen.json") and
          a["training"] == digest(DATA/f"train_{t}_{seed}.json") and
          a["file"] == digest(path) and a["trace"] == digest(points), "changed shard")
    return a


def main(tasks):
    setup()
    import mujoco
    frozen()
    meta, old = upstream()
    obs = [json.loads(s) for s in (DATA/"input.jsonl").read_text().splitlines()]
    plant = Plant(geometry())
    pilot = tasks == ["pilot"]
    begin = time.monotonic()
    for t in (["blocks"] if pilot else tasks or CFG["tasks"]):
        check(t in CFG["tasks"], "task")
        records = [o for o in obs if o["task"] == t]
        z = cache(t, CFG["score"], meta)
        check(records == coordinates(t, z), "observations")
        s = scaler(cache(t, CFG["fit"], meta))
        for seed in (CFG["seeds"][:1] if pilot else CFG["seeds"]):
            path, points, done = names(t, seed)
            if not pilot and done.exists():
                valid(t, seed)
                continue
            policy = Policy(t, s, prev.load(t, seed, "dq", old), heads(t, seed))
            raw, trace = [], []
            for o in records[:1] if pilot else records:
                rows, val = origin_run(plant, o, policy, z, seed)
                raw.extend(rows)
                trace.extend(val)
            if pilot:
                check(len(raw) == 18, "pilot")
                publish(DATA/"pilot.jsonl", lines(raw))
                print("pilot", len(raw), "finite branch scores")
                return
            check(not points.exists() and not path.exists(), "inspect incomplete shard")
            with points.open("xb") as f:
                np.savez(f, traces=np.stack(trace))
            publish(path, lines(raw))
            save(done, dict(src=stamp("control", "run", "freeze"), freeze=digest(DATA/"frozen.json"),
                            training=digest(DATA/f"train_{t}_{seed}.json"), mujoco=mujoco.__version__,
                            file=digest(path), trace=digest(points), n=len(raw)))
            print(t, seed, len(raw), round(time.monotonic()-begin, 2))


if __name__ == "__main__":
    main(sys.argv[1:])
