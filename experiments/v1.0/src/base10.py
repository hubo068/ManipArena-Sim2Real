"""Independent V1.0; private outputs stay inside the version directory."""
from pathlib import Path
import hashlib
import numpy as np
import torch
import base09 as prev
from base05 import cache, check, digest, publish, read, save, scaler
from head10 import make
from train05 import fingerprint

ROOT = Path(__file__).resolve().parents[1]
TOP = ROOT.parents[1]
DATA, WEIGHTS = ROOT/"data", ROOT/"weights"
CONFIG = ROOT/"configs/v10.json"
CFG = read(CONFIG)


def upstream():
    for name, sha in CFG["frozen"].items():
        check(digest(TOP/name) == sha, name)
    check(CFG["seeds"] == prev.CFG["seeds"] and CFG["fit"] == "new_fit"
          and CFG["score"] == "real_check", "conditions")
    return prev.inputs(), prev.snapshot()


def stamp(*parts):
    return {name: digest(ROOT/"src"/(name+"10.py")) for name in ("base", "head", *parts)}


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def training(t, seed):
    run = read(DATA/f"train_{t}_{seed}.json")
    check(run["config"] == digest(CONFIG) and run["src"] == stamp("train")
          and run["task"] == t and run["seed"] == seed, "version")
    return run


def heads(t, seed):
    a = training(t, seed)
    result = {}
    for mode in CFG["heads"]:
        info = a["models"][mode]
        p = WEIGHTS/f"{t}_{seed}_{mode}.pt"
        check(digest(p) == info["file"], "checkpoint")
        m = make(seed)
        m.load_state_dict(torch.load(p, weights_only=True, map_location="cpu"))
        check(fingerprint(m) == info["terminal"], "weights")
        result[mode] = m.eval()
    return result
