"""Check budget identity, prediction statistics, clock phase and scope."""
import hashlib
import numpy as np
from base08 import (CFG, DATA, ROOT, WEIGHTS, check, conditions, digest, inputs, key, read, stamp)
from train05 import model, plan, fingerprint
from coords03 import DATA as prior
import base07
from evaluate08 import earlier, load
from base05 import cache
from curve07 import clock
from stream08 import schedule
from buttons08 import SCENARIOS


def audit():
    meta = inputs()
    run = read(DATA/"training.json")
    check(run["stamp"] == stamp() and len(run["models"]) == 49, "training provenance")
    for t in CFG["tasks"]:
        for seed in CFG["seeds"]:
            order = plan(seed, meta["sets"][t+"_new_fit"]["windows"])
            h = hashlib.sha256(order.tobytes()).hexdigest()
            f, n = fingerprint(model(seed)), len(np.unique(order))
            for name in conditions(t):
                tag = key(t, seed, name)
                m = run["models"][tag]
                check(m["initial"] == f and m["batches"] == h and m["distinct"] == n and
                      m["steps"] == 2400 and m["parameters"] == 19832 and m["samples"] == 614400
                      and len(m["loss"]) == 6 and np.isfinite(m["loss"]).all(), "budget")
                check(digest(WEIGHTS/(tag+".pt")) == m["file"] and f != m["terminal"], "weights")
                load(t, seed, name, run)
    earlier()
    output = {}
    for part in ("results", "buttons", "replay"):
        r = read(DATA/(part+".json"))
        check(r["training"] == digest(DATA/"training.json"), "training snapshot")
        for name, h in r["sources"].items():
            check(digest(ROOT/"src"/name) == h, "changed "+name)
        if part == "results":
            check(r["geometry"] == digest(prior/"geometry.json") and
                  r["old"] == digest(base07.DATA/"training.json"), "V0.7 reference")
        elif part == "buttons":
            check(r["guard"] == digest(base07.ROOT/"src/button07.py"), "guard")
        else:
            check(r["curve"] == digest(base07.ROOT/"src/curve07.py"), "interpolation")
        output[part] = r["sets"]
    z, replay, buttons = (output[p] for p in ("results", "replay", "buttons"))
    keys = {t+"_"+d for t in CFG["tasks"] for d in CFG["subsets"]}
    check(keys == set(z) == set(replay) and set(buttons) == set(CFG["subsets"]), "scope")
    for k, a in z.items():
        t, subset = k.split("_", 1)
        data = meta["sets"][k]
        check(a["n"] == data["episodes"] and a["windows"] == data["windows"], "coverage")
        for family in (("slow", "mid", "fast"), ("tail", "core")):
            check(sum(a["strata"][j]["windows"] for j in family) == a["windows"], "strata")
        check(set(a["horizons"]) == set(map(str, CFG["horizons"])), "horizons")
        for v in [*a["horizons"].values(), *a["strata"].values(), a["pooled"]]:
            check(len(v["seeds"]) == (10 if v is a["pooled"] else 7)
                  and abs(v["diff"]-np.mean(v["seeds"])) < 1e-8
                  and abs(v["a"]-v["b"]-v["diff"]) < 1e-8
                  and v["ci"][0] <= v["ci"][1], "paired contrasts")
        check(a["pooled"]["seeds"][:7] == a["horizons"]["10"]["seeds"], "seed order")
        if t == "fruit":
            s = a["support"]
            check(s["pool"] == 401*32 and s["n"] == a["n"]*32, "sample grid")
            for g in ("all", "still", "moving", "fast"):
                end = s["xyz"][g]["total"]
                for rule in ("xyz", "pose", "motion"):
                    h = s[rule][g]
                    check(h["hit"]["n"] == h["n"] and h["n"]+h["miss"]["n"] == h["total"]
                          and h["distinct"] <= h["n"] <= end, "support")
                    end = h["n"]
        p = replay[k]
        grid = clock(cache(t, subset, meta)["sizes"])
        check((p["packets"], p["ticks"], p["episodes"]) == (len(grid[0]), len(grid[3]), a["n"])
              and 5*p["packets"]+p["omitted"]+a["n"] == a["windows"], "clock")
        for name in CFG["profiles"]:
            q = p["profiles"][name]
            delivery = schedule(grid, name)
            check(q["joins"] == len(delivery["valid"]) == p["packets"]-q["dropped"]-a["n"]
                  and q["stale"] == int((delivery["active"] != grid[3]).sum())
                  and q["max_ms"] <= 1000, "delivery")
            for m in CFG["fade_steps"]:
                row = q["methods"][str(m)]
                check(row["speed"] > 0 and len(row["seeds"]) == 7 and
                      abs(row["mean"]-np.mean(row["seeds"])) < 1e-9, "tracking")
                if m:
                    check(row["pos"] < 1e-9 and row["vel"] < 1e-8, "continuity")
    for d, rec in buttons.items():
        check(set(rec) == set(SCENARIOS), "fault cases")
        clean = rec["clean"]["normal"]
        for row in rec.values():
            for m in ("normal", "mask", "hard", "smooth"):
                u = row[m]
                check(u["active_n"] == clean["active_n"] and
                      (u["active"] is None) == (u["active_n"] == 0)
                      and 0 <= u["weight"] <= 1 and len(u["seeds"]) == 7
                      and abs(u["mean"]-np.mean(u["seeds"])) < 1e-9, "fault labels")
            check(row["mask"]["weight"] == 1 and row["normal"]["weight"] == 0, "modes")
    return meta, run, output


if __name__ == "__main__":
    meta, run, out = audit()
    print("OK", len(run["models"]), "models", sum(r["samples"] for r in run["models"].values()),
          "presentations")
    for k in ("episodes", "packets", "ticks", "omitted"):
        print(k, sum(a[k] for a in out["replay"].values()))
