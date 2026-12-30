"""Reconstruct scores from saved execution traces. No best-seed selection."""
import json
import sys
import numpy as np
from base10 import (CFG, DATA, CONFIG, cache, check, digest, heads, prev, publish, read,
                    save, scaler, stamp, upstream, training, array_hash)
from train05 import plan, fingerprint, setup
from head10 import make, examples
from freeze10 import branch_id, coordinates, frozen, lines, expected
from run10 import valid, names
from loop09 import reference
from paired08 import paired


def check_fit(t, seed, fit, old):
    a = training(t, seed)
    first = fingerprint(make(seed))
    teacher = prev.load(t, seed, "dq", old)
    check(fingerprint(teacher) == a["teacher"], "frozen D")
    x, y = examples(fit, seed, t, scaler(fit), teacher)
    check(a["n"] == len(x) and a["order"] == array_hash(plan(seed, len(x)))
          and a["x"] == array_hash(x) and a["y"] == array_hash(y), "examples and batches")
    for m in heads(t, seed):
        h = a["models"][m]
        check(h["parameters"] == 8902 and h["initial"] == first != h["terminal"] and
              h["steps"] == CFG["steps"] and len(h["loss"]) == 6 and
              np.isfinite(h["loss"]).all(), "training contract")
    return a["n"]


def norm(x):
    return 1000*np.sqrt(np.sum(x*x, axis=-1)).max(-1)


def reconstruct(refs, trace, rows, modes):
    clean, fresh = {}, {}
    for j, (case, mode) in enumerate(modes):
        pair = trace[:, j]
        pos, cmd = pair[:, 0], pair[:, 1]
        target = refs[int(case == "alternate")]
        e = norm(pos-target)
        if case == "clean":
            clean[mode] = pos
        if case == "pulse":
            check(np.array_equal(pos[:, :4], clean[mode][:, :4]), "pre-injection causality")
            sep = norm(pos-clean[mode])
            check(np.all(sep[:, 7] > 0.), "ineffective pulse")
        else:
            sep = np.zeros_like(e)
        values = dict(mean=e.mean(1), late=e[:, -10:].mean(1), end=e[:, -1], half=e[:, 14],
                      follow=norm(pos-cmd).mean(1), arrival=sep[:, 7], residual=sep[:, -10:].mean(1),
                      d2=np.percentile(norm(np.diff(cmd, 2, axis=1)), 95, axis=1))
        records = rows[j::len(modes)]
        for k, a in values.items():
            check(np.allclose(a, [v[k] for v in records], rtol=0., atol=1.e-9), "score "+k)
        for v in records:
            check(len(v["timer"]) == (1 if mode == "one" else 4) and
                  0 <= v["caps"] <= 3 and 0 <= v["ik"] <= 30 and
                  np.isfinite(v["timer"]).all(), "latency or actuator")
        fresh[case, mode] = records
    return fresh


def compare(a, b):
    d = paired(a, b, CFG["bootstrap_seed"], CFG["bootstrap"])
    diff = (a-b).mean(0)
    d.update(better=int((diff < 0).sum()), worse=int((diff > 0).sum()), equal=int((diff == 0).sum()))
    return d


def stats(groups):
    def array(key):
        return np.array([[r[key] for r in rows] for rows in groups])
    total = sum(map(len, groups))
    times = np.concatenate([r["timer"] for rows in groups for r in rows])
    out = {k: float(array(k).mean()) for k in
           ("mean", "end", "half", "late", "follow", "goal", "to_goal", "d2", "arrival", "residual")}
    out.update(count=total, ik=int(array("ik").sum()), caps=int(array("caps").sum()),
               calls=len(times), median_ms=np.median(times), p95_ms=np.percentile(times, 95))
    return out, {k: array(k) for k in ("mean", "residual", "end", "goal")}


def task(t, obs, meta, old, evidence):
    fit = cache(t, CFG["fit"], meta)
    z = cache(t, CFG["score"], meta)
    check(coordinates(t, z) == obs, "input replay")
    modes = [(k, m) for k, ms in CFG["cases"].items() for m in ms]
    refs = [np.stack([reference(z["x"][o[key]["row"]:o[key]["row"]+21]) for o in obs])
            for key in ("main", "other")]
    raw = {k: [] for k in modes}
    hashes, output = {}, {}
    for seed in CFG["seeds"]:
        info = valid(t, seed)
        output["fit_n"] = check_fit(t, seed, fit, old)
        path, points, done = names(t, seed)
        hashes[done.name] = digest(done)
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        check([r["id"] for r in rows] == [branch_id(t, seed, j, k, m)
              for j in range(len(obs)) for k, m in modes], "ordered identifiers")
        check(len(rows) == info["n"] and info["mujoco"] == "3.2.7", "shard")
        with np.load(points, allow_pickle=False) as f:
            tr = f["traces"].reshape(len(obs), len(modes), 2, 30, 2, 3)
        check(np.isfinite(tr).all(), "invalid trace")
        fresh = reconstruct(refs, tr, rows, modes)
        for c, ms in CFG["cases"].items():
            for m in ms:
                raw[c, m].append(fresh[c, m])
                check([r["goal"] for r in fresh[c, m]] == [r["goal"] for r in fresh[c, ms[0]]],
                      "same frozen endpoint")
        for v in rows:
            check(v["id"] not in evidence, "repeated rollout")
            evidence[v["id"]] = v["mean"]
    output.update(shards=hashes, n=len(obs), sets={}, paired={})
    values = {}
    for case, mode in modes:
        row, values[case, mode] = stats(raw[case, mode])
        output["sets"].setdefault(case, {})[mode] = row
    for c, ms in CFG["cases"].items():
        pairs = {}
        for k in ("mean", "end", "residual") if c == "pulse" else ("mean", "end"):
            a = values[c, "guided"][k]
            pairs[k] = {m: compare(a, values[c, m][k]) for m in ms if m != "guided"}
        output["paired"][c] = pairs
    prevstats = read(prev.DATA/"loop.json")["sets"][t]["methods"]
    for mode in ("one", "smooth"):
        for key in ("mean", "end", "half", "follow"):
            check(abs(prevstats[mode][key]-output["sets"]["clean"][mode][key]) < 1e-7,
                  "V0.9 replay "+t+mode+key)
    # Post hoc diagnosis, no changes to predictions or eligibility.
    gap = values["clean", "guided"]["mean"]-values["clean", "blind"]["mean"]
    quality = values["clean", "guided"]["goal"].mean(0)
    low = quality <= np.median(quality)
    output["diagnosis"] = dict(median=np.median(quality), low_n=int(low.sum()),
                               low=gap[:, low].mean(), high=gap[:, ~low].mean(),
                               best=gap.mean(0).min(), worst=gap.mean(0).max())
    output["example"] = {m: {k: raw["clean", m][0][0][k] for k in ("mean", "end", "goal", "caps")}
                         for m in CFG["modes"]}
    print(t, output["paired"]["clean"]["mean"]["blind"]["diff"], "V0.9 replay OK")
    return output


def main(tasks):
    setup()
    meta, old = upstream()
    plan_doc = frozen()
    obs = [json.loads(s) for s in (DATA/"input.jsonl").read_text().splitlines()]
    ids = read(DATA/"expected.json")
    check(ids == expected(obs) and len(set(ids)) == 38808, "freeze")
    out = dict(config=digest(CONFIG), manifest=digest(DATA/"frozen.json"),
               src=stamp("run", "control", "freeze", "verify", "train"), tasks={})
    scores = {}
    for t in tasks or CFG["tasks"]:
        out["tasks"][t] = task(t, [o for o in obs if o["task"] == t], meta, old, scores)
    if tasks:
        print("partial check", len(scores))
        return
    check(len(scores) == plan_doc["branches"] and set(scores) == set(ids), "denominators")
    check({f.name for f in DATA.glob("*.done.json")} ==
          {k for v in out["tasks"].values() for k in v["shards"]}, "extra shards")
    rows = [dict(id=i, score=scores[i], status="ok", run_id=CFG["run"],
                 input_sha256=plan_doc["hash"]["input.jsonl"]) for i in ids]
    publish(DATA/"scored.jsonl", lines(rows))
    out["scores"] = digest(DATA/"scored.jsonl")
    save(DATA/"summary.json", out)
    print("OK 42 heads, 21 shards,", len(scores), "actual rollouts verified")


if __name__ == "__main__":
    main(sys.argv[1:])
