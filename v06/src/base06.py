"""Read-only V0.5 cache contract and V0.6 training conditions."""
from pathlib import Path
import numpy as np
import base05 as old
from base05 import check, digest, read, save, publish


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/"configs/v06.json"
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
    return meta


def conditions(task):
    check(task in CFG["tasks"], "task")
    return CFG["common"] + (CFG["fruit_only"] if task == "fruit" else [])


def centered(z):
    # First available aligned posture at t=2. Never use later trajectory means.
    sizes = z["sizes"]
    q = z["x"][:, 14:26].astype(float)
    initial = np.repeat(q[np.cumsum(sizes)-sizes], sizes, axis=0)
    return ((q-initial+np.pi) % (2*np.pi)-np.pi).astype(np.float32)


def scales(fit):
    s = old.scaler(fit)
    c = centered(fit)
    s["cm"] = c.mean(0, dtype=float).astype("f")
    s["cs"] = np.maximum(.01, c.std(0, dtype=float)).astype("f")
    return s


def obs(z, s, task, condition):
    check(condition in conditions(task), "unregistered condition")
    if condition in old.CFG["jaw"]:
        return old.features(z, s, "ee", condition)
    a = old.features(z, s, "aligned", CFG["tasks"][task])
    if condition == "q":
        a[:, 40:] = 0
    elif condition == "dq":
        a[:, 14:26] = 0
    elif condition == "center":
        a[:, 14:26] = (centered(z)-s["cm"])/s["cs"]
    elif condition == "left":
        a[:, 20:26] = a[:, 46:52] = 0
    elif condition == "right":
        a[:, 14:20] = a[:, 40:46] = 0
    else:
        check(condition == "aligned", "unknown joints")
    check(np.isfinite(a).all(), "invalid part of input")
    return a


def stamp():
    return dict(config=digest(CONFIG), inputs=digest(old.DATA/"inputs.json"),
                source={k: digest(ROOT/"src"/k) for k in ("base06.py", "train06.py")},
                prior={k: digest(old.ROOT/"src"/k) for k in
                       ("train05.py", "features05.py", "metrics05.py", "base05.py")})


def key(t, seed, name):
    return f"{t}_{seed}_{name}"
