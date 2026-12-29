"""Read-only V0.5 cache contract and V0.8 training conditions."""
from pathlib import Path
import numpy as np
import base05 as old
from base05 import check, digest, read, save, publish


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/"configs/v08.json"
CFG = read(CONFIG)
DATA = ROOT/"data"
WEIGHTS = ROOT/"weights"


def inputs():
    meta = old.manifest()
    check(meta["config"] == CFG["source_config"] and meta["partition"] == CFG["partition"]
          and digest(old.DATA/"scope.json") == CFG["scope"], "V0.5 scope")
    for k in ("batch", "steps", "horizons"):
        check(old.CFG[k] == CFG[k], k)
    check(CFG["source"] == "new_fit" and old.CFG["evaluation"] == CFG["subsets"]
          and not set(CFG["seeds"]).intersection(old.CFG["seeds"]), "data contract")
    check(len(set(CFG["seeds"]+CFG["earlier"])) == 10, "seeds")
    return meta


def conditions(task):
    check(task in CFG["tasks"], "task")
    return CFG["common"] + (CFG["button_only"] if task == "buttons" else [])


def scales(fit):
    return old.scaler(fit)


def obs(z, s, task, condition):
    check(condition in conditions(task), "unregistered condition")
    mode = condition.removeprefix("mask_")
    jaw = "mask" if condition.startswith("mask_") else CFG["tasks"][task]
    x = old.features(z, s, "ee" if mode == "ee" else "aligned", jaw)
    if mode == "dq":
        x[:, 14:26] = 0.
    return x


def stamp():
    return dict(config=digest(CONFIG), inputs=digest(old.DATA/"inputs.json"),
                source={k: digest(ROOT/"src"/k) for k in ("base08.py", "train08.py")},
                prior={k: digest(old.ROOT/"src"/k) for k in
                       ("train05.py", "features05.py", "metrics05.py", "base05.py")})


def key(t, seed, name):
    return f"{t}_{seed}_{name}"
