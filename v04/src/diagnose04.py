"""Post-hoc sensitivity of button transfer to the two absolute jaw readings.

No training or parameter selection. Never substitute a future observation.
"""
from itertools import product
import numpy as np
from base04 import (CFG, DATA, ROOT, check, features, scaler, cache, digest, save, manifest)
from evaluate04 import predict, frozen, validate_run, reduce_errors
from train04 import setup
from features04 import errors


def mask_levels(x):
    out = x.copy()
    out[:, [6, 13]] = 0.
    return out


def main():
    setup()
    meta = manifest()
    run = validate_run(meta)
    task = "buttons"
    tr = cache(task, "new_fit", meta)
    ss = scaler(tr)
    result = dict(parent=digest(DATA/"results.json"), code=digest(ROOT/"src/diagnose04.py"),
                  centers=ss["xm"][[6, 13]], spread=ss["xs"][[6, 13]], sets={})
    raw = tr["aligned"][:, [6, 13]]
    result["training_range"] = np.stack([raw.min(0), raw.max(0)])
    del tr
    from base04 import read
    original = read(DATA/"results.json")["sets"]
    for dom in CFG["evaluation"]:
        z = cache(task, dom+"_check", meta)
        outside = z["aligned"][:, [6, 13]] > raw.max(axis=0)
        info = dict(above_sim_max_pct=outside.mean(0)*100,
                    any_above_pct=outside.any(1).mean()*100, groups={})
        for hist, mode in product(CFG["history"], CFG["modes"]):
            x = features(z, ss, mode, hist)
            control = mask_levels(x)
            values = []
            for seed in CFG["seeds"]:
                net = frozen(task, hist, seed, mode, run)
                channel = []
                for obs in (x, control):
                    errs = errors(predict(net, obs, ss), z["y"])
                    channel.append(reduce_errors(errs, z["sizes"]).mean(0)[:, 0])
                values.append(channel)
            means = np.mean(values, axis=0)
            ref = original[task+"_"+dom][hist]["scores"][mode]["mean"]
            check(np.allclose(np.asarray(ref)[:, 0], means[0], atol=1e-9, rtol=0), "unmodified replay")
            info["groups"][hist+"_"+mode] = dict(before=means[0], masked=means[1], by_seed=values)
            print(dom, hist, mode, "t+1 before/after", means[:, 0].round(4))
        result["sets"][dom] = info
    save(DATA/"jaw_sensitivity.json", result)


if __name__ == "__main__":
    main()
