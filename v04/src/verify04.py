"""Independently audit matched training, snapshot identity and reported contrasts."""
import json
import numpy as np
from itertools import product
from base04 import CFG, DATA, ROOT, WEIGHTS, check, read, digest, manifest, checkpoint
from train04 import plan, model, fingerprint
from evaluate04 import validate_run
import hashlib


def audit():
    meta = manifest()
    run = validate_run(meta)
    r = read(DATA/"results.json")
    check(digest(DATA/"training.json") == r["training"], "wrong training snapshot")
    for name, value in r["source"].items():
        check(digest(ROOT/"src"/name) == value, "evaluation changed")
    check(len(run["models"]) == 54 and len(r["sets"]) == 6, "design changed")
    for task, seed in product(CFG["tasks"], CFG["seeds"]):
        order = plan(seed, meta["sets"][task+"_new_fit"]["windows"])
        stamp = hashlib.sha256(order.tobytes()).hexdigest()
        initial = fingerprint(model(seed))
        for hist, mode in product(CFG["history"], CFG["modes"]):
            key = checkpoint(task, hist, seed, mode)
            rec = run["models"][key]
            check(stamp == rec["batches"] and rec["initial"] == initial, "unpaired history")
            check(digest(WEIGHTS/(key+".pt")) == rec["sha256"] and rec["terminal"] != initial,
                  "changed or untrained model")
            check(rec["parameters"] == 17116 and rec["samples"] == 614400 and
                  len(rec["loss"]) == 6 and np.isfinite(rec["loss"]).all(), "budget changed")
    for task, domain in product(CFG["tasks"], CFG["evaluation"]):
        k = task+"_"+domain
        z = r["sets"][k]
        inputs = meta["sets"][k+"_check"]
        check(inputs["episodes"] == z["n"] and z["windows"] == inputs["windows"], "check set changed")
        for h in CFG["history"]:
            scores = z[h]["scores"]
            for i, hz in enumerate(("1", "5")):
                p = z[h]["paired"][hz]
                for name, val in p["means"].items():
                    check(abs(scores[name]["mean"][i][0]-val) < 1e-9, "episode mean mismatch")
                for contrast, result in p["diffs"].items():
                    a, b = contrast.split("-")
                    check(abs(result["mean"]-(p["means"][a]-p["means"][b])) < 1e-9 and
                          abs(np.mean(result["seeds"])-result["mean"]) < 1e-9 and
                          result["ci"][0] <= result["ci"][1], "paired contrast")
                if domain == "real":
                    check(p["means"]["raw"] == p["means"]["switch"] and
                          p["means"]["aligned"] == p["means"]["inject"], "wrong real time grid")
    json.dumps(r, allow_nan=False)
    return meta, run, r["sets"]


if __name__ == "__main__":
    meta, run, scores = audit()
    print("OK", len(run["models"]), "models,", sum(m["samples"] for m in run["models"].values()),
          "presentations, matching initialization and all minibatches")
    print("check episodes", sum(z["n"] for z in scores.values()), "check windows",
          sum(z["windows"] for z in scores.values()))
