"""Exploratory fruit probe after inspecting aggregate joint shifts.

Use disjoint descriptive reference windows only to define the size of a
synthetic translation. Never fit a model, alter a scaler or score the same
real trajectories that supplied the translation.
"""
import numpy as np
from base06 import CFG, ROOT, DATA, check, digest, read, save, inputs, obs, scales, stamp
from base05 import cache
from train05 import setup
from evaluate06 import load, predict
from mix06 import pair, xyz10
from metrics05 import episode_mean


def move(x, gap, axes, sign):
    a = x.copy()
    a[:, 14+np.asarray(axes)] += sign*gap[axes]
    return a


def main():
    setup()
    meta = inputs()
    run, r = read(DATA/"training.json"), read(DATA/"results.json")
    check(run["stamp"] == stamp() and r["training"] == digest(DATA/"training.json"), "models")
    fit = cache("fruit", "new_fit", meta)
    s = scales(fit)
    real_x = cache("fruit", "real_fit", meta)["x"]
    # Already standardized observed joint angles. Scales stay frozen.
    gap = ((real_x[:, 14:26].mean(0, dtype=float)-s["xm"][14:26])/s["xs"][14:26]).astype("f")
    del fit, real_x
    all_q = list(range(12))
    groups = {"all": all_q, "r2": [7], "r6": [11], "both": [7, 11],
              "rest": [i for i in all_q if i not in (7, 11)]}
    out = dict(results=digest(DATA/"results.json"), source=digest(ROOT/"src/probe06.py"),
               gap=gap, domains={})
    for d, sign in (("new_check", 1), ("real_check", -1)):
        z = cache("fruit", d, meta)
        row = {}
        for cond in ("aligned", "q"):
            x = obs(z, s, "fruit", cond)
            models = [load("fruit", seed, cond, run) for seed in CFG["seeds"]]
            def score(a):
                return np.stack([episode_mean(xyz10(predict(m, a, s), z["y"]), z["sizes"])
                                 for m in models])
            orig = score(x)
            prior = r["sets"]["fruit_"+d]["scores"][cond]["mean"][2][0]
            check(abs(orig.mean()-prior) < 1e-7, "failed replay")
            row[cond] = dict(base=prior, trials={})
            for name, axes in groups.items():
                alt = score(move(x, gap, axes, sign))
                row[cond]["trials"][name] = dict(mean=alt.mean(), pair=pair(alt, orig))
            print(d, cond, "mean", orig.mean(), {k: round(v["mean"], 4) for k, v in
                  row[cond]["trials"].items()})
        out["domains"][d] = row
    save(DATA/"probe.json", out)


if __name__ == "__main__":
    main()
