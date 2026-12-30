"""Cross frozen V1.1 endpoint estimates with unchanged V1.0 controllers.

Axis order is episode, endpoint source, low-level method, condition, then
tick/arm/xyz for traces. Only an initial observation and causal feedback
enter the controller. Reference trajectories and scoring live elsewhere.
"""
import argparse
import json
from pathlib import Path

import numpy as np

SOURCES = ("state", "vision")
METHODS = ("linear_goal", "guided")
CASES = ("clean", "pulse")
V10_HASH = "fba3904c06afb8c3d9c7863dae5c5b69b469e96ca845622651bb24ab543280e3"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def with_goal(policy, target):
    """Pass only the frozen external endpoint at updates 1..3, in metres.

    target=None is reserved for exact replay of the old D self-endpoint.
    Never rewrite the initial prediction or its 20-step knot.
    """
    if target is not None:
        target = np.array(target, dtype=float, copy=True)
        require(target.shape == (6,) and np.isfinite(target).all(), "invalid endpoint")

    def infer(x, start, phase, original, mode):
        require(mode in METHODS and phase in range(4), "unexpected method or phase")
        require((phase == 0) == (original is None), "invalid D clock")
        supplied = original if phase == 0 or target is None else target.copy()
        return policy(x, start, phase, supplied, mode)
    return infer


def execute(rollout, plant, policy, row, goal, method, pulse):
    """One reset and a single causal rollout using the original handoff."""
    item = row["main"]
    x = np.array(item["x"], np.float32)
    start = np.array(item["start"], np.float32)
    require(x.shape == (52,) and start.shape == (2,) and row["sign"] in (-1, 1),
            "observation or disturbance")
    policy.timer, policy.caps = [], 0
    pos, cmd, ik, d_goal = rollout(plant, x, start, with_goal(policy, goal), method,
                                   row["sign"] if pulse else 0)
    require(abs(plant.d.time - 1.) < 1e-10 and len(policy.timer) == 4, "control clock")
    require(0 <= ik <= 30 and 0 <= policy.caps <= 3, "intervention count")
    return pos, cmd, d_goal, ik, policy.caps, policy.timer


def first_origin(rollout, plant, policy, row, labels, archived):
    """Four separate runs per task/seed. Only compare to archive after execution."""
    pos = np.empty((2, 2, 30, 2, 3))
    cmd = np.empty_like(pos)
    for j, method in enumerate(METHODS):
        for k, case in enumerate(CASES):
            p, c, *_ = execute(rollout, plant, policy, row, None, method, k)
            reference = archived[labels.index((case, method))]
            require(np.array_equal(p, reference[0]) and np.array_equal(c, reference[1]),
                    f"V1.0 trajectory mismatch {method} {case}")
            pos[j, k], cmd[j, k] = p, c
    return pos, cmd


def crossed(rollout, plant, policy, records, goals):
    n = len(records)
    shape = (n, 2, 2, 2)
    require(n > 0 and goals.shape == (n, 2, 6) and np.isfinite(goals).all(), "goal table")
    pos = np.empty((*shape, 30, 2, 3))
    cmd = np.empty_like(pos)
    ik = np.empty(shape, np.int16)
    caps = np.empty_like(ik)
    times = np.empty((*shape, 4))
    d_goal = np.empty((n, 6))
    for i, row in enumerate(records):
        for g, j, k in np.ndindex(2, 2, 2):
            idx = i, g, j, k
            p, c, d, count, hits, ms = execute(rollout, plant, policy, row, goals[i, g],
                                               METHODS[j], k)
            if (g, j, k) == (0, 0, 0):
                d_goal[i] = d
            require(np.array_equal(d, d_goal[i]), "changed D self-endpoint")
            pos[idx], cmd[idx], ik[idx], caps[idx], times[idx] = p, c, count, hits, ms
        # Updates arrive after tick eight. The injected offsets act on ticks 5..8.
        require(np.all(cmd[i, ..., :8, :, :] == cmd[i, 0, 0, 0, :8]), "changed first command")
        require(np.all(pos[i, ..., :8, :, :] == pos[i, 0, 0, :, :8]), "changed first motion")
        require(np.array_equal(pos[i, :, :, 0, :4], pos[i, :, :, 1, :4]), "early pulse")
    require(all(np.isfinite(v).all() for v in (pos, cmd, times, d_goal)), "nonfinite run")
    return dict(pos=pos, cmd=cmd, ik=ik, caps=caps, timer_ms=times, d_goal=d_goal,
                goals=goals, sign=np.array([row["sign"] for row in records], dtype=np.int8),
                real_rows=np.array([row["main"]["row"] for row in records], dtype=np.int64))


def main(work, task, seed, probe):
    import mujoco
    from base10 import CFG, DATA, cache, digest, heads, prev, read, scaler, upstream
    from control10 import rollout
    from coords03 import geometry
    from freeze10 import frozen
    from plant09 import Plant
    from run10 import Policy, valid
    from train05 import setup

    require(mujoco.__version__ == "3.2.7" and task in CFG["tasks"] and seed in CFG["seeds"],
            "unregistered replay")
    require(not probe or (task, seed) == ("blocks", 261270), "probe scope")
    target = work/f"loop_{task}_{seed}.npz"
    require(probe or (not target.exists() and target.resolve() == target), "existing output")
    setup()
    frozen()
    meta, old = upstream()
    require(digest(DATA/"summary.json") == V10_HASH, "archived scores")
    summary = read(DATA/"summary.json")
    stem = f"{task}_{seed}"
    done = stem+".done.json"
    require(summary["manifest"] == digest(DATA/"frozen.json") and
            summary["tasks"][task]["shards"][done] == digest(DATA/done), "untrusted V1.0 input")
    valid(task, seed)
    rows = [json.loads(s) for s in (DATA/"input.jsonl").read_bytes().splitlines()]
    records = [o for o in rows if o["task"] == task]
    n = len(records)
    require(n == CFG["tasks"][task] and all(r["index"] == i for i, r in enumerate(records)),
            "frozen origin order")
    if not probe:
        path = work/f"goals_{stem}.npz"
        require(path.resolve() == path, "linked endpoint file")
        with np.load(path, allow_pickle=False) as f:
            goals = np.stack([f["real_"+s] for s in SOURCES], axis=1)
            if "real_rows" in f:
                require(np.array_equal(f["real_rows"], [o["main"]["row"] for o in records]),
                        "endpoint origin mismatch")
        require(goals.shape == (n, 2, 6) and np.isfinite(goals).all(), "missing goals")

    plant = Plant(geometry())
    controller = Policy(task, scaler(cache(task, CFG["fit"], meta)),
                        prev.load(task, seed, "dq", old), heads(task, seed))
    labels = [(case, method) for case, ms in CFG["cases"].items() for method in ms]
    with np.load(DATA/(stem+".npz"), allow_pickle=False) as f:
        archived = f["traces"][:len(labels)]
    bp, bc = first_origin(rollout, plant, controller, records[0], labels, archived)
    if not probe:
        arrays = crossed(rollout, plant, controller, records, goals)
        require(np.array_equal(arrays["cmd"][0, 0, :, :, :8], bc[:, :, :8]) and
                np.array_equal(arrays["pos"][0, 0, :, :, :8], bp[:, :, :8]), "first packet replay")
        with target.open("xb") as f:
            np.savez(f, **arrays, baseline_pos=bp, baseline_cmd=bc)
    print(json.dumps(dict(task=task, seed=seed, probe=probe, baseline_matches=4,
                          new_branches=0 if probe else n*8)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("task")
    p.add_argument("seed", type=int)
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    main(args.work.resolve(), args.task, args.seed, args.probe)
