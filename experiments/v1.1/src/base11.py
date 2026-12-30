"""Fixed V1.1 samples. A cache row t corresponds to source image t+2 in its episode."""
from pathlib import Path
import hashlib
import json
import os
import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
V10 = ROOT/"experiments/v1.0"
CFG = json.loads((HERE/"configs/v11.json").read_bytes())
TASKS = tuple(CFG["tasks"])
SEEDS = CFG["seeds"]
SUBSETS = ("new_fit", "new_check", "real_check")


def check(ok, note):
    if not ok:
        raise ValueError(note)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_npz(path, **values):
    tmp = path.with_suffix(".partial")
    check(not path.exists() and path.resolve() == path, "new outputs only")
    with tmp.open("xb") as f:
        np.savez(f, **values)
    os.replace(tmp, path)


def midpoint(n, k):
    check(n >= k, "undersized fold")
    return (2*np.arange(k, dtype=np.int64)+1)*n//(2*k)


def rows(sizes, subset):
    sizes = np.asarray(sizes)
    check(sizes.ndim == 1 and sizes.dtype.kind in "iu" and min(sizes) > 20, "episode sizes")
    start = sizes.cumsum()-sizes
    if subset == "new_fit":
        ids = midpoint(len(sizes), CFG["train_episodes"])
        return np.concatenate([start[i]+midpoint(int(sizes[i])-20, CFG["frames_per_episode"])
                               for i in ids])
    check(subset in SUBSETS[1:], "unsupported population")
    return start+np.random.default_rng(261279).integers(sizes-20)


def cache_path(task, subset):
    check(task in TASKS and subset in SUBSETS, "unexpected input set")
    return ROOT/"v05/cache"/f"{task}_{subset}.npz"


def observed(task):
    path = V10/"data/input.jsonl"
    check(digest(path) == CFG["input10"], "baseline input drift")
    return [r for r in map(json.loads, path.read_bytes().splitlines()) if r["task"] == task]
