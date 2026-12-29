"""Independently audit matched training, snapshot identity and reported contrasts."""
import json
import numpy as np
from itertools import product
from base05 import CFG, DATA, ROOT, WEIGHTS, check, read, digest, manifest, checkpoint
from train05 import plan, model, fingerprint
from evaluate05 import validate_run, contrasts
import hashlib


def audit():
    meta = manifest()
    run = validate_run(meta)
    r = read(DATA/"results.json")
    check(digest(DATA/"training.json") == r["training"], "wrong training snapshot")
    for name, value in r["source"].items():
        check(digest(ROOT/"src"/name) == value, "evaluation changed")
    check(len(run["models"]) == 54 and len(r["sets"]) == 9, "design changed")
    for task, seed in product(CFG["tasks"], CFG["seeds"]):
        order = plan(seed, meta["sets"][task+"_new_fit"]["windows"])
        stamp = hashlib.sha256(order.tobytes()).hexdigest()
        initial = fingerprint(model(seed))
        for jaw, mode in product(CFG["jaw"], CFG["modes"]):
            key = checkpoint(task, jaw, seed, mode)
            rec = run["models"][key]
            check(stamp == rec["batches"] and rec["initial"] == initial, "unpaired conditions")
            check(digest(WEIGHTS/(key+".pt")) == rec["sha256"] and rec["terminal"] != initial,
                  "changed or untrained model")
            check(rec["parameters"] == 19832 and rec["samples"] == 614400 and
                  len(rec["loss"]) == 6 and np.isfinite(rec["loss"]).all(), "budget changed")
    for task, domain in product(CFG["tasks"], CFG["evaluation"]):
        k = task+"_"+domain
        z = r["sets"][k]
        inputs = meta["sets"][k]
        check(inputs["episodes"] == z["n"] and z["windows"] == inputs["windows"], "check set")
        scores = z["scores"]
        check(len(scores) == 10 and len(z["paired"]) == 15, "comparison count")
        for name, v in scores.items():
            means = np.array(v["mean"])
            check(means.shape == (4, 3) and np.all(means >= 0) and
                  np.allclose(np.mean(v["seed_xyz"], 0), means[:, 0], atol=1e-9, rtol=0),
                  "seed average")
            check(len(v["active"]) == 4 and all((x is None) == (n == 0) for x, n in
                  zip(v["active"], z["active"])), "event count")
        for a, b in contrasts():
            p = z["paired"][a+"-"+b]
            delta = np.array(scores[a]["seed_xyz"])-np.array(scores[b]["seed_xyz"])
            check(np.allclose(delta, p["seeds"], atol=1e-9, rtol=0) and
                  np.allclose(delta.mean(0), p["mean"], atol=1e-9, rtol=0) and
                  all(l <= h for l, h in p["ci"]), "paired difference")
    json.dumps(r, allow_nan=False)
    return meta, run, r["sets"]


if __name__ == "__main__":
    meta, run, scores = audit()
    print("OK", len(run["models"]), "models,", sum(m["samples"] for m in run["models"].values()),
          "presentations, matching initialization and all minibatches")
    print("check episodes", sum(z["n"] for z in scores.values()), "check windows",
          sum(z["windows"] for z in scores.values()))
