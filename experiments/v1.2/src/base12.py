"""Shared identifiers, original row schedule and nested simulation training split."""
import json
from pathlib import Path
import numpy as np
from base11 import ROOT, TASKS, SEEDS, SUBSETS, V10, digest, check, cache_path, rows, observed, save_npz

HERE = Path(__file__).resolve().parents[1]
V11 = ROOT/"experiments/v1.1"
PREV = ROOT/".sim-work/runs/sim11_front_01"
CFG = json.loads((HERE/"configs/v12.json").read_bytes())
SOURCES = tuple(CFG["sources"])
CONTROLLERS = tuple(CFG["controllers"])
check(tuple(CFG["tasks"]) == TASKS and CFG["seeds"] == SEEDS, "historical folds or seeds")


def masks(episodes):
    ids = np.asarray(episodes).reshape(96, 64)
    check(len(np.unique(ids)) == 96 and (ids == ids[:, :1]).all(), "nested whole episodes")
    low = np.repeat(np.arange(96) % 3 == 2, 64)
    return ~low, low
