"""File and budget checks shared by the isolated CPU experiment."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = ROOT / "cache"
WEIGHTS = ROOT / "weights"
CONFIG = ROOT / "configs/v04.json"
CFG = json.loads(CONFIG.read_text(encoding="utf8"))


def check(value, note):
    if not value:
        raise ValueError(note)


def digest(path):
    check(path.resolve() == path, "unexpected symlink")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    check(p.resolve() == p, "linked file")
    return json.loads(p.read_text(encoding="utf8"))


def publish(path, content):
    tmp = path.with_suffix(".part")
    check(path.resolve() == path and tmp.resolve() == tmp, "linked output")
    tmp.write_text(content, encoding="utf8")
    tmp.replace(path)


def save(path, result):
    publish(path, json.dumps(result, indent=2, allow_nan=False, default=lambda v: v.tolist())+"\n")


def manifest():
    obj = read(DATA/"inputs.json")
    check(obj["partition"] == CFG["partition_sha256"] and obj["config"] == digest(CONFIG),
          "wrong partition or config")
    for name, value in obj["source"].items():
        check(digest(ROOT/"src"/name) == value, "repeat preparation if features change")
    return obj


def cache(task, subset, meta):
    name = f"{task}_{subset}"
    info = meta["sets"][name]
    p = CACHE/(name+".npz")
    check(digest(p) == info["sha256"], "cached matrix changed")
    with np.load(p, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    n = int(z["sizes"].sum())
    check(n == info["windows"] and len(z["sizes"]) == info["episodes"], "episode lengths")
    check(z["y"].shape == (n, 28) and z["aligned"].shape == z["raw"].shape == (n, 52),
          "feature shape")
    return z


def features(z, scales, mode, history):
    check(mode in CFG["modes"] and history in CFG["history"], "unknown representation")
    a = z["raw" if mode == "raw" else "aligned"]
    x = (a - scales["xm"])/scales["xs"]
    if history == "single":
        x[:, 26:] = 0.
    if mode == "ee":
        x[:, 14:26] = 0.
        x[:, 40:] = 0.
    check(x.dtype == np.float32 and np.isfinite(x).all(), "non-finite input")
    return x


def scaler(z):
    return {k: z[k] for k in ("xm", "xs", "ym", "ys")}


def checkpoint(task, hist, seed, mode):
    return f"{task}_{hist}_{seed}_{mode}"
