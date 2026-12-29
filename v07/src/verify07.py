"""Check budget identity, prediction statistics, clock phase and scope."""
import hashlib
import numpy as np
from base07 import (CFG, DATA, ROOT, WEIGHTS, check, conditions, digest, inputs, key, read, stamp)
from train05 import model, plan, fingerprint
from coords03 import DATA as prior
from curve07 import METHODS


def audit():
    meta = inputs()
    run = read(DATA/"training.json")
    check(run["stamp"] == stamp() and len(run["models"]) == 33, "training provenance")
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
    output = {}
    for part in ("results", "replay", "buttons", "fallback", "kinematics"):
        r = read(DATA/(part+".json"))
        check(r["training"] == digest(DATA/"training.json"), "training snapshot")
        for name, h in r["sources"].items():
            check(digest(ROOT/"src"/name) == h, "changed "+name)
        if part == "kinematics":
            check(r["geometry"] == digest(prior/"geometry.json"), "kinematics source")
        if part == "fallback":
            check(r["reference"] == digest(DATA/"buttons.json"), "reference")
        output[part] = r["sets"]
    z, replay = output["results"], output["replay"]
    check(len(z) == len(replay) == 9, "coverage")
    for k, a in z.items():
        t, subset = k.split("_", 1)
        data = meta["sets"][k]
        check(a["episodes"] == data["episodes"] and a["windows"] == data["windows"], "scope")
        s = a["scores"]
        allrows = a["strata"]["rows"]["all"]
        check(allrows["n"] == a["episodes"] and allrows["windows"] == a["windows"], "strata")
        for name in CFG["common"]:
            check(abs(allrows[name]-s[name]["mean"][2][0]) < 1e-8, "score mean")
        check(abs(allrows["diff"]-np.mean(allrows["seeds"])) < 1e-9, "seed pairing")
        a30 = replay[k]
        check(a30["packets"] == a30["seven"]+a30["eight"] and
              a30["ticks"] == 7*a30["seven"]+8*a30["eight"] and
              5*a30["packets"]+a30["omitted"]+a["episodes"] == a["windows"] and
              a30["joins"]+a["episodes"] == a30["packets"], "clock")
        for v in a30["models"].values():
            check(set(v["packet"]) == set(METHODS), "missing curve")
            for method, row in v["packet"].items():
                check(np.isfinite(list(row.values())).all() and
                      abs(np.mean(v["seeds"][method])-row["mean"]) < 1e-8 and
                      row["jaw"] == v["packet"]["linear"]["jaw"] and
                      row["rotation"] == v["packet"]["linear"]["rotation"], "curve means")
                if method in ("short", "carry"):
                    check(row["pos_jump"] < 1e-9 and row["vel_jump"] < 1e-8, "C1")
        if t == "buttons":
            b = output["buttons"][subset]
            for name in ("ee", "dq", "mask_dq"):
                check(abs(b["clean"]["first"]["scores"][name]["mean"]-s[name]["mean"][2][0])
                      < 1e-7, "button baseline")
            for row in output["fallback"][subset].values():
                check(row["n"] <= a["windows"] and 0 <= row["pct"] <= 100, "gate")
    fk = output["kinematics"]
    for k, d in (("sim", "new_check"), ("real", "real_check")):
        check(fk[k]["n"] == z["fruit_"+d]["episodes"]*fk["samples"], "FK coverage")
    return meta, run, output


if __name__ == "__main__":
    meta, run, out = audit()
    print("OK", len(run["models"]), "models", sum(r["samples"] for r in run["models"].values()),
          "presentations")
    for k in ("packets", "ticks", "joins", "seven", "eight", "omitted", "full"):
        print(k, sum(a[k] for a in out["replay"].values()))
