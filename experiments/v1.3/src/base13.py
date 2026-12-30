"""Identify the frozen image heads and three disjoint whole-episode roles."""
from pathlib import Path
import json
import numpy as np
from base12 import (SEEDS, TASKS, SUBSETS, V10, V11, ROOT, masks, check, cache_path,
                    rows, observed, digest, save_npz)

HERE = Path(__file__).resolve().parents[1]
V12 = ROOT/"experiments/v1.2"
PREV = ROOT/".sim-work/runs/sim12_goals_01"
CFG = json.loads((HERE/"configs/v13.json").read_bytes())
MODELS = ("confidence", "blind", "adaptive")
SOURCES = ("d","visual","fused")
VISIONS = ("single","multi","object")
check(CFG["seeds"] == SEEDS and tuple(CFG["tasks"]) == TASKS and
      tuple(CFG["sources"]) == SOURCES, "changed study")


def roles(episodes):
    frozen, rest = masks(episodes)
    first = rest & ((np.arange(len(rest))//64) % 6 == 2)
    second = rest & ~first
    parts = (frozen,first,second)
    check([int(x.sum()) for x in parts] == [4096,1024,1024]
          and (sum(parts) == 1).all(), "role coverage")
    groups = [set(episodes[mask]) for mask in parts]
    check([len(x) for x in groups] == [64,16,16] and len(set.union(*groups)) == 96,
          "training episode overlap")
    return parts


def partition(work, task):
    with np.load(work/f"frames_{task}_new_fit.npz",allow_pickle=False) as f:
        return roles(f["episode"])


def images():
    return [PREV/f"frames_{t}_{tag}.npz" for t in TASKS for tag in SUBSETS]


def archived(stem):
    return [PREV/f"train_{stem}.json",PREV/f"goals_{stem}.npz",
            *[PREV/f"{stem}_{src}.pt" for src in VISIONS]]
