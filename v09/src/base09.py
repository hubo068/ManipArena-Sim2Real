"""Version and immutable input checks for V0.9."""
from pathlib import Path
import hashlib
import numpy as np
import torch
import base08 as prev
from base05 import cache, check, digest, publish, read, save
from train05 import model, fingerprint
from coords03 import DATA as GEOM
from sampler09 import weighted

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/"configs/v09.json"
CFG = read(CONFIG)
DATA = ROOT/"data"
WEIGHTS = ROOT/"weights"


def inputs():
    m = prev.inputs()
    check(digest(prev.CONFIG) == CFG["prior"], "V0.8 config")
    for name in ("steps", "batch", "scope", "partition", "source", "subsets", "horizons", "velocity"):
        check(CFG[name] == prev.CFG[name], name)
    check(len(set(CFG["seeds"])) == 7 and not set(CFG["seeds"]) & set(prev.CFG["seeds"]), "seed plan")
    return m


def stamp():
    return dict(config=digest(CONFIG), upstream=prev.stamp(), geometry=digest(GEOM/"geometry.json"),
                src={n: digest(ROOT/"src"/(n+"09.py")) for n in ("base", "sampler", "train")})


def order_for(uniform, seed, mode, desc):
    if mode in ("rare", "placebo"):
        return weighted(uniform, seed, mode, desc, CFG["replace"])
    return uniform


def feature(z, s, t, mode):
    return prev.obs(z, s, t, "dq" if mode in ("rare", "placebo") else mode)


def tag(t, seed, mode):
    return f"{t}_{seed}_{mode}"


def load(t, seed, mode, run):
    name = tag(t, seed, mode)
    path = WEIGHTS/(name+".pt")
    rec = run["models"][name]
    check(digest(path) == rec["file"], "file")
    m = model(seed)
    m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    check(fingerprint(m) == rec["terminal"], "parameters")
    return m.eval()


def snapshot():
    run = read(DATA/"training.json")
    check(run["stamp"] == stamp() and len(run["models"]) == 63, "training snapshot")
    return run


def record(*modules):
    return dict(training=digest(DATA/"training.json"),
                files={m: digest(ROOT/"src"/(m+"09.py")) for m in modules}, sets={})


def batch_hash(order):
    return hashlib.sha256(order.tobytes()).hexdigest()
