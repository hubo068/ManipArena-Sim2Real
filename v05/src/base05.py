"""File and budget checks shared by the isolated CPU experiment."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = ROOT / "cache"
WEIGHTS = ROOT / "weights"
CONFIG = ROOT / "configs/v05.json"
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
    check(CFG["horizons"] == [1, 5, 10, 20] and CFG["record_hz"] == 20, "clock")
    check(read(DATA/"scope.json") == read(ROOT.parent/"v03/data/scope.json")
          and obj["references"] == read(DATA/"scope.json")["references"], "scope")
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
    check(z["y"].shape == (n, 56) and z["x"].shape == (n, 52) and z["start"].shape == (n, 2),
          "feature shape")
    return z


JAWS = [6, 13]


def features(z, scales, mode, jaw):
    """Absolute, initial-referenced or withheld current jaw. Keep past changes."""
    check(mode in CFG["modes"] and jaw in CFG["jaw"], "unknown feature set")
    x = (z["x"] - scales["xm"]) / scales["xs"]
    if jaw == "relative":
        offset = z["x"][:, JAWS] - z["start"]
        x[:, JAWS] = (offset - scales["rm"]) / scales["rs"]
    elif jaw == "mask":
        x[:, JAWS] = 0.
    if mode == "ee":
        x[:, 14:26] = 0.
        x[:, 40:] = 0.
    check(x.dtype == np.float32 and np.isfinite(x).all(), "non-finite input")
    return x


def scaler(z):
    return {k: z[k] for k in ("xm", "xs", "ym", "ys", "rm", "rs")}


def checkpoint(task, jaw, seed, mode):
    return f"{task}_{jaw}_{seed}_{mode}"
