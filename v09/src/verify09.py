"""Audit terminal models, sampling, held-out metrics and independent rollouts."""
import hashlib
import numpy as np
from base09 import (CFG, ROOT, DATA, inputs, snapshot, load, digest, read, check, tag,
                    batch_hash, order_for, cache)
from coords03 import geometry
from sampler09 import cells, stats
from train05 import plan, model, fingerprint
from gate09 import SCENARIOS
from feedback09 import SCHEMES
from plant09 import xml
from loop09 import select, reference, XYZ
from curve07 import dist
import base08
import base07


def pairs(a):
    if isinstance(a, dict):
        if "seeds" in a:
            check(len(a["seeds"]) == 7, "seed count")
            if "ci" in a:
                check(abs(a["a"]-a["b"]-a["diff"]) < 1e-8 and
                      abs(a["diff"]-np.mean(a["seeds"])) < 1e-8
                      and a["ci"][0] <= a["ci"][1], "contrast")
            else:
                check(abs(a["mean"]-np.mean(a["seeds"])) < 1e-8, "seed mean")
        for v in a.values():
            pairs(v)


def audit():
    meta, run = inputs(), snapshot()
    chains = geometry()
    for t, modes in CFG["tasks"].items():
        fit = cache(t, "new_fit", meta)
        desc = cells(fit, chains["right_arm"], CFG) if t == "fruit" else None
        for seed in CFG["seeds"]:
            ix = plan(seed, len(fit["x"]))
            initial = fingerprint(model(seed))
            motion = None
            for mode in modes:
                order = order_for(ix, seed, mode, desc)
                m = run["models"][tag(t, seed, mode)]
                check(m["initial"] == initial != m["terminal"] and m["batches"] == batch_hash(order)
                      and m["distinct"] == len(np.unique(order)) and m["parameters"] == 19832
                      and m["steps"] == 2400 and m["samples"] == 614400 and len(m["loss"]) == 6
                      and np.isfinite(m["loss"]).all(), "training budget")
                if desc is not None:
                    p = stats(order, desc)
                    motion = motion or p["speed"]
                    check(p == m["sampling"] and motion == p["speed"] and
                          np.array_equal(ix[:, :192], order[:, :192]), "sampling")
                load(t, seed, mode, run)
        del fit
    result = {}
    for key in ("results", "buttons", "loop"):
        r = read(DATA/(key+".json"))
        check(r["training"] == digest(DATA/"training.json"), "run")
        for files, root, suffix in ((r["files"], ROOT, "09"), (r["prior"], base08.ROOT, "08")):
            for name, sha in files.items():
                check(digest(root/"src"/(name+suffix+".py")) == sha, name)
        if key == "buttons":
            check(r["guard"] == digest(base07.ROOT/"src/button07.py"), "guard")
        if key == "loop":
            check(r["curve"] == digest(base07.ROOT/"src/curve07.py") and
                  r["mjcf"] == hashlib.sha256(xml(chains).encode()).hexdigest(), "geometry")
        pairs(r["sets"])
        result[key] = r["sets"]
    z, b, loop = (result[k] for k in ("results", "buttons", "loop"))
    check(len(z) == 9 and len(loop) == len(b) == 3, "groups")
    for t in CFG["tasks"]:
        for d in CFG["subsets"]:
            k = t+"_"+d
            a, info = z[k], meta["sets"][k]
            check(a["n"] == info["episodes"] and a["windows"] == info["windows"], "population")
            if t == "blocks":
                layers = a["layers"]
                n = layers["tail"]["windows"]
                for keys in (("first", "second"), ("onset", "sustained"),
                             ("tail_slow", "tail_mid", "tail_fast")):
                    check(sum(layers[j]["windows"] for j in keys) == n, "tail partition")
                check(n+layers["core"]["windows"] == a["windows"], "core")
            if t == "fruit":
                c = a["coverage"]
                check(c["n"] == a["n"]*32 and c["pool"] == 12832, "sampling grid")
                for name, prefix, maxuse in (("unlimited", "", c["n"]), ("cap5", "cap5_", 5),
                                             ("cap1", "unique_", 1)):
                    h = c[name]["all"]
                    check(h["n"] == a["samples"][prefix+"hit"]["windows"] and
                          h["n"]+a["samples"][prefix+"miss"]["windows"] == c["n"] and
                          h["max_reuse"] <= maxuse, "coverage")
            if t == "buttons":
                check(set(b[d]["startup"].values()) == {a["n"]}, "invalid startup")
                for s in SCENARIOS:
                    for h in b[d][s].values():
                        check(0 <= h["recovery_n"] <= h["post_n"] <= a["n"]
                              and h["active_n"] == b[d]["clean"]["normal"]["active_n"], "events")
        x = loop[t]
        current = cache(t, "real_check", meta)
        ix = select(current["sizes"])
        # Under zero gravity at zero initial speed, holding q0 gives a static site.
        hold = np.stack([dist(reference(current["x"][i:i+21])-
                              current["x"][i, XYZ].reshape(2, 3)) for i in ix])
        x["hold"] = dict(mean=hold.mean(), half=hold[:, 14].mean(),
                         end=hold[:, -1].mean(), p95=np.percentile(hold, 95))
        check(x["schedule"] == hashlib.sha256(ix.tobytes()).hexdigest() and
              x["n"] == len(ix) and set(x["methods"]) == set(SCHEMES), "loop schedule")
        check(x["methods"]["limit"]["cmd_above"] == 0, "limits")
        for name, p in x["differences"].items():
            i, j = name.split("_")
            check(abs(x["methods"][i]["mean"]-x["methods"][j]["mean"]-p["diff"]) < 1e-8,
                  "loop contrast")
    return meta, run, result


if __name__ == "__main__":
    meta, run, out = audit()
    for name, group in out["loop"].items():
        print(name, "hold", {k: round(float(v), 5) for k, v in group["hold"].items()})
    print("OK", len(run["models"]), "models", sum(m["samples"] for m in run["models"].values()),
          "presentations", sum(v["n"] for v in out["loop"].values())*7*len(SCHEMES), "rollouts")
