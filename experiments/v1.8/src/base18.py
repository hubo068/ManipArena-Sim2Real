"""Read-only V1.7 targets, V1.2 heads and a fixed intervention contract."""
import json
from pathlib import Path
import numpy as np
from base13 import (ROOT, V10, SEEDS, TASKS, SUBSETS, cache_path, check, digest, save_npz,
                    rows, observed, partition, archived as vision_files, PREV as VISION)

from base15 import bounds

HERE = Path(__file__).resolve().parents[1]
PREV = ROOT/".sim-work/runs/sim17_matched_01"
KINE = ROOT/".sim-work/runs/sim16_stable_01"
MODELS = ("rank","platt","adaptive","no_pose","no_joint","no_history")
CFG = json.loads((HERE/"configs/v18.json").read_bytes())
check(CFG["seeds"] == SEEDS and tuple(CFG["tasks"]) == TASKS
      and CFG["sources"] == ["d","visual","blank","quarter","reject","rank","calibrated"]
      and CFG["controllers"] == ["linear_goal","kine","adaptive","no_pose","no_joint","no_history"]
      and CFG["cases"] == ["slew","slew_wave","p120","p120_wave","p240","p240_wave"]
      and [CFG[k] for k in ("accept","fill","rank_steps","platt_steps","penalty","hidden")] == [.6,127,700,100,.25,32]
      and CFG["drive"] == [.65,.30,15] and CFG["joint_sd_rad"] == .028
      and CFG["control_steps"] == 1000 and CFG["direction_steps"] == 800
      and CFG["lr"] == .001 and CFG["wd"] == .0001
      and CFG["pair_loss"] == 1 and CFG["period_s"] == .8
      and CFG["strength"] == .25
      and CFG["bootstrap_seed"] == 261285 and CFG["batch"] == 256
      and CFG["bootstrap"] == 4000 and CFG["cap_m"] == .05, "V1.8 contract")


SOURCES, CONTROLS, CASES = (tuple(CFG[k]) for k in ("sources","controllers","cases"))
PIXELS = ROOT/".sim-work/cache/sim18_semantic_01"


def images():
    return [PREV/f"frames_{t}_{tag}.npz" for t in TASKS for tag in SUBSETS]


def archived(stem):
    return [PREV/f"train_{stem}.json",PREV/f"goals_{stem}.npz",PREV/f"{stem}_accept.pt"]
