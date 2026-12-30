"""Train a controlled change of goal distribution and execute its paired trials.

All learned policies share the V1.0 callback and 50 mm per-arm correction cap.
Only their learned weights change. No interaction with hardware or scoring code.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from base11 import midpoint, observed, save_npz
from control11 import CASES, V10_HASH, execute, first_origin, require

SOURCES = ("single", "multi", "object")
METHODS = ("linear_goal", "unmatched", "matched")
COUNTS = dict(blocks=32, fruit=56, buttons=47)


def _updates(ix, sizes, seed):
    """Three updates per origin. All visual sources share each perturbation."""
    ix, sizes = np.asarray(ix), np.asarray(sizes)
    require(sizes.ndim == 1 and sizes.dtype.kind in "ui" and np.all(sizes > 0),
            "invalid trajectories")
    end = sizes.cumsum()
    require(ix.ndim == 1 and ix.dtype.kind in "ui" and 0 < len(ix) == len(np.unique(ix))
            and np.all(ix >= 0) and np.all(ix < end[-1]), "invalid training origins")
    ix = ix.astype(np.int64)
    require(np.all(ix+20 < end[np.searchsorted(end, ix, side="right")]), "episode boundary")
    phase = np.tile(np.arange(1, 4), len(ix))
    current = np.repeat(ix, 3) + 5*phase
    shift = np.random.default_rng([seed, 12]).normal(0., .012, (len(current), 6)).astype("f")
    return current, phase, shift


def _targets(goals, n):
    g = np.asarray(goals)
    require(g.shape == (n, 4, 6) and np.isfinite(g).all(), "missing or invalid endpoint")
    delta = (g[:, 1:]-g[:, :1]).reshape(-1, 2, 3)
    require(np.linalg.norm(delta, axis=-1).max() <= .050001, "endpoint cap")
    return g


def examples(fit, seed, task, scales, teacher, ix, goals):
    """Order is origin, phase, source. Only columns 58:64 may differ.

    ix is the simulation fit block held out from the new endpoint fits.
    goals contains the frozen D, single, multi and object estimates, in metres.
    No demonstration endpoint goes to either controller.
    """
    import head10 as h

    require(len(ix) == 2048 and task in COUNTS, "controller population")
    current, phase, shift = _updates(ix, fit["sizes"], seed)
    goals = _targets(goals, len(ix))
    now = dict(x=fit["x"][current].copy(), start=fit["start"][current])
    now["x"][:, h.XYZ] += shift
    norm = h.feature(now, scales, task, "dq")
    d5 = h.predict(teacher, norm, scales)[:, h.FIVE]

    def design(endpoint):
        return h.design(norm, d5, endpoint-now["x"][:, h.XYZ], phase, True)

    repeated = goals.repeat(3, axis=0)
    base = design(repeated[:, 0]).repeat(3, axis=0)
    matched = np.stack([design(repeated[:, j]) for j in range(1, 4)], axis=1).reshape(-1, 67)
    require(np.array_equal(base[:, :58], matched[:, :58]) and
            np.array_equal(base[:, 64:], matched[:, 64:]), "non-goal feature drift")
    y = (fit["y"][current[:, None], h.FIVE]-shift-d5)/h.SCALE
    target = y.astype("f").repeat(3, axis=0)
    require(base.shape == matched.shape == (18432, 67) and target.shape == (18432, 6)
            and all(v.dtype == np.float32 and np.isfinite(v).all()
                    for v in (base, matched, target)), "controller training matrices")
    return base, matched, target


def crossed(rollout, plant, policies, records, goals):
    """Axes are origin, goal, controller and disturbance, then tick/arm/xyz."""
    n = len(records)
    require(n and goals.shape == (n, 3, 6) and np.isfinite(goals).all(), "trial goals")
    require(set(policies) == set(METHODS), "control branches")
    shape = (n, 3, 3, 2)
    pos = np.empty((*shape, 30, 2, 3))
    cmd = np.empty_like(pos)
    ik = np.empty(shape, np.int16)
    caps = np.empty_like(ik)
    times = np.empty((*shape, 4))
    d_goal = np.empty((n, 6))
    for i, row in enumerate(records):
        for g, j, k in np.ndindex(3, 3, 2):
            method = METHODS[j]
            mode = "linear_goal" if j == 0 else "guided"
            p, c, d, count, hits, ms = execute(rollout, plant, policies[method], row,
                                               goals[i, g], mode, k)
            if (g, j, k) == (0, 0, 0):
                d_goal[i] = d
            require(np.array_equal(d, d_goal[i]), "first D prediction changed")
            idx = i, g, j, k
            pos[idx], cmd[idx], ik[idx], caps[idx], times[idx] = p, c, count, hits, ms
        require(np.all(cmd[i, ..., :8, :, :] == cmd[i, 0, 0, 0, :8]), "early command")
        require(np.all(pos[i, ..., :8, :, :] == pos[i, 0, 0, :, :8]), "early motion")
        require(np.array_equal(pos[i, :, :, 0, :4], pos[i, :, :, 1, :4]), "early disturbance")
    require(all(np.isfinite(a).all() for a in (pos, cmd, times, d_goal)), "nonfinite rollout")
    return dict(pos=pos, cmd=cmd, ik=ik, caps=caps, timer_ms=times, d_goal=d_goal,
                goals=goals, sign=np.array([r["sign"] for r in records], dtype=np.int8),
                real_rows=np.array([r["main"]["row"] for r in records], dtype=np.int64))


def _load_heads(work, stem, seed):
    import torch
    from base10 import digest, read
    from head10 import make
    from train05 import fingerprint

    models = {}
    records = read(work/f"train_{stem}.json")["models"]
    for key in METHODS[1:]:
        p = work/f"{stem}_{key}.pt"
        require(digest(p) == records[key]["file"], "changed controller file")
        m = make(seed)
        m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        require(fingerprint(m) == records[key]["terminal"], "changed controller weights")
        models[key] = m.eval()
    return models


def main(work, task, seed, probe):
    import mujoco
    from base10 import CFG, DATA, cache, digest, heads, prev, read, scaler, upstream
    from control10 import rollout
    from coords03 import geometry
    from freeze10 import frozen
    from plant09 import Plant
    from run10 import Policy, valid
    from train05 import setup

    require(mujoco.__version__ == "3.2.7" and task in COUNTS and seed in CFG["seeds"],
            "unregistered replay")
    require(not probe or (task, seed) == ("blocks", 261270), "probe scope")
    stem = f"{task}_{seed}"
    target = work/f"loop_{stem}.npz"
    require(probe or (not target.exists() and target.resolve() == target), "existing output")
    setup()
    frozen()
    meta, old = upstream()
    require(digest(DATA/"summary.json") == V10_HASH, "archived scores")
    summary = read(DATA/"summary.json")
    done = stem+".done.json"
    require(summary["manifest"] == digest(DATA/"frozen.json") and
            summary["tasks"][task]["shards"][done] == digest(DATA/done), "untrusted archive")
    valid(task, seed)
    records = observed(task)
    n = len(records)
    require(n == CFG["tasks"][task] and all(r["index"] == i for i, r in enumerate(records)),
            "frozen origin order")
    ix = midpoint(n, COUNTS[task])
    plant = Plant(geometry())
    scales = scaler(cache(task, CFG["fit"], meta))
    teacher = prev.load(task, seed, "dq", old)
    original = Policy(task, scales, teacher, heads(task, seed))
    if not probe:
        path = work/f"goals_{stem}.npz"
        require(path.resolve() == path, "linked endpoint file")
        with np.load(path, allow_pickle=False) as f:
            require(np.array_equal(f["real_rows"], [r["main"]["row"] for r in records]),
                    "endpoint origin mismatch")
            estimates = np.stack([f["real_"+s] for s in ("d", *SOURCES)], axis=1)
            selected = _targets(estimates, n)[ix]
        policies = {"linear_goal": original}
        for key, m in _load_heads(work, stem, seed).items():
            policies[key] = Policy(task, scales, teacher, {"guided": m})

    labels = [(case, method) for case, ms in CFG["cases"].items() for method in ms]
    with np.load(DATA/(stem+".npz"), allow_pickle=False) as f:
        archived = f["traces"].reshape(n, len(labels), 2, 30, 2, 3)
    # Always replay original origin zero, independently of the closed-loop subsample.
    bp, bc = first_origin(rollout, plant, original, records[0], labels, archived[0])
    if not probe:
        arrays = crossed(rollout, plant, policies, [records[i] for i in ix], selected[:, 1:])
        require(np.allclose(arrays["d_goal"], selected[:, 0], atol=1.e-5, rtol=0),
                "single vs batch D")
        refs = archived[ix][:, [labels.index((c, "linear_goal")) for c in CASES]]
        for j, field in enumerate(("pos", "cmd")):
            require(np.all(arrays[field][..., :8, :, :] == refs[:, None, None, :, j, :8]),
                    "V1.0 prefix drift")
        save_npz(target, **arrays, baseline_pos=bp, baseline_cmd=bc)
    print(json.dumps(dict(task=task, seed=seed, probe=probe, baseline_matches=4,
                          new_branches=0 if probe else len(ix)*18)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("task")
    p.add_argument("seed", type=int)
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    main(args.work.resolve(), args.task, args.seed, args.probe)
