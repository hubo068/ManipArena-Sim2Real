"""Rebuild model initialization and sampling digests. Check all comparisons."""
from itertools import product
import hashlib
import numpy as np
from base06 import (CFG, DATA, WEIGHTS, check, digest, read, conditions, inputs, key, stamp)
from train05 import fingerprint, model, plan
from evaluate06 import sources


def audit_pair(p, expected):
    check(abs(p["diff"]-expected) < 1e-8 and abs(np.mean(p["seeds"])-expected) < 1e-8
          and p["ci"][0] <= p["ci"][1] and 0 <= p["win"] <= 100, "paired mean")


def audit():
    meta = inputs()
    run = read(DATA/"training.json")
    r = read(DATA/"results.json")
    check(stamp() == run["stamp"] and sources() == r["sources"] and
          r["training"] == digest(DATA/"training.json"), "inconsistent versions")
    check(len(run["models"]) == 51 and len(r["sets"]) == 9, "incomplete experiment")
    check(CFG["velocity_weight"] == {"hard": [1, 0, 0, 0], "blend": [1, .5, 0, 0]}, "knots")
    for t, seed in product(CFG["tasks"], CFG["seeds"]):
        order = plan(seed, meta["sets"][t+"_new_fit"]["windows"])
        h = hashlib.sha256(order.tobytes()).hexdigest()
        n = len(np.unique(order))
        f = fingerprint(model(seed))
        for name in conditions(t):
            tag = key(t, seed, name)
            m = run["models"][tag]
            check(m["initial"] == f and m["batches"] == h and m["distinct"] == n and
                  m["steps"] == 2400 and m["parameters"] == 19832 and m["samples"] == 614400
                  and len(m["loss"]) == 6 and np.isfinite(m["loss"]).all(), "training drift")
            check(m["file"] == digest(WEIGHTS/(tag+".pt")) and m["terminal"] != f, "checkpoint")
    for t, d in product(CFG["tasks"], CFG["subsets"]):
        tag = t+"_"+d
        z = r["sets"][tag]
        ref = meta["sets"][tag]
        check(z["n"] == ref["episodes"] and z["windows"] == ref["windows"], "scope")
        rows = z["scores"]
        chosen = CFG["tasks"][t]
        for k, v in rows.items():
            e = np.array(v["mean"])
            check(e.shape == (4, 3) and (e >= 0).all() and np.isfinite(e).all() and
                  np.allclose(np.mean(v["xyz"], 0), e[:, 0], atol=1e-9, rtol=0), "means")
        for method in ("hard", "blend"):
            now, orig = rows[method], rows[chosen]
            check(now["events"] == orig["events"] and now["active"] == orig["active"] and
                  abs(now["mean"][0][0]-rows["cv"]["mean"][0][0]) < 1e-9 and
                  now["mean"][2:] == orig["mean"][2:] and now["mean"][1][1:] == orig["mean"][1][1:],
                  "combination changed unselected outputs")
        check(rows["hard"]["mean"][1] == rows[chosen]["mean"][1], "hard fifth")
        for label, p in z["pairs"].items():
            a, b = label.removesuffix("_active").split("-")
            def value(k):
                return rows[k]["active"] if label.endswith("_active") else rows[k]["mean"][2][0]
            audit_pair(p, value(a)-value(b))
        for k, a in z["stress"].items():
            b = "aligned" if k.startswith("zero") else k.split("_")[0]
            audit_pair(a["pair"], a["mean"]-rows[b]["mean"][2][0])
        dense = z["dense"]
        q = dense["scores"]
        check(dense["skipped"] + dense["n"] == z["n"] and dense["windows"] <= z["windows"]
              and dense["windows"] >= z["windows"]-19*z["n"], "dense membership")
        check(np.allclose(q["hard"]["curve"][4:], q["model"]["curve"][4:]) and
              np.allclose(q["blend"]["curve"][9:], q["model"]["curve"][9:]), "dense horizons")
        for label, comparisons in dense["pairs"].items():
            a, b = label.split("-")
            for metric, p in comparisons.items():
                def val(k):
                    return q[k][metric] if metric in ("mean", "near") else q[k]["kink"][int(metric=="k5")]
                audit_pair(p, val(a)-val(b))
        if t == "fruit":
            s = z["shift"]
            check(sum(a["n"] for a in s["joint"].values()) == z["windows"] and
                  abs(sum(a["contribution"] for a in s["joint"].values())-s["overall"]["gap"])
                  < 1e-9, "exposure decomposition")
    return meta, run, r["sets"]


if __name__ == "__main__":
    meta, run, sets = audit()
    print("OK 51 fixed-budget fits", sum(v["samples"] for v in run["models"].values()),
          "presentations")
    print("checks", sum(z["n"] for z in sets.values()), sum(z["windows"] for z in sets.values()),
          "dense", sum(z["dense"]["windows"] for z in sets.values()))
