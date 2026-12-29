"""Score predeclared rules at the same starts with all terminal seeds."""
from collections import defaultdict
from itertools import product
import numpy as np
import torch
from base07 import (CFG, ROOT, DATA, WEIGHTS, check, digest, save, read, conditions,
                    inputs, key, obs, scales, stamp)
from base05 import cache
from train05 import setup, model, fingerprint
from features05 import velocity
from metrics05 import episode_mean, errors
from strata07 import strata


def load(task, seed, name, run):
    tag = key(task, seed, name)
    rec = run["models"][tag]
    path = WEIGHTS/(tag+".pt")
    check(digest(path) == rec["file"], "weight changed")
    m = model(seed)
    m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    check(fingerprint(m) == rec["terminal"], "parameter mismatch")
    return m.eval()


@torch.inference_mode()
def predict(m, x, s):
    y = torch.cat([m(v) for v in torch.from_numpy(x).split(4096)]).numpy()
    return y*s["ys"]+s["ym"]


def snapshot():
    run = read(DATA/"training.json")
    check(run["stamp"] == stamp(), "training inputs")
    return run


def record(names):
    return dict(training=digest(DATA/"training.json"),
                sources={name: digest(ROOT/"src"/name) for name in names}, sets={})


def score(t, d, fit, z, run):
    s = scales(fit)
    out = dict(episodes=len(z["sizes"]), windows=len(z["y"]), scores={})
    gaps = {}
    for name in (*conditions(t), "cv"):
        runs, raw = [], []
        if name != "cv":
            x = obs(z, s, t, name)
        for seed in CFG["seeds"]:
            pred = (velocity(z["x"]) if name == "cv" else
                    predict(load(t, seed, name, run), x, s))
            e = errors(pred, z["y"])
            raw.append(e[:, 2, 0].copy())
            runs.append(episode_mean(e, z["sizes"]))
            if name == "cv":
                break
        means = np.mean(runs, axis=1)
        out["scores"][name] = dict(mean=means.mean(0), seed_xyz=means[:, :, 0])
        if name in CFG["common"]:
            gaps[name] = np.stack(raw)
    out["strata"] = strata(fit, z, gaps)
    print(t, d, len(z["y"]), "dq-ee", out["strata"]["rows"]["all"]["diff"])
    return out


def main():
    setup()
    meta, run = inputs(), snapshot()
    r = record(["evaluate07.py", "strata07.py"])
    for task in CFG["tasks"]:
        fit = cache(task, "new_fit", meta)
        for d in CFG["subsets"]:
            r["sets"][task+"_"+d] = score(task, d, fit, cache(task, d, meta), run)
        del fit
    check(not torch.cuda.is_initialized(), "unexpected GPU")
    save(DATA/"results.json", r)


if __name__ == "__main__":
    main()
