"""Bindings to immutable V1.8 replay and fit-only observations."""
import json
from pathlib import Path
from base18 import (ROOT, KINE, VISION, SEEDS, SUBSETS, TASKS, V10, check, digest, rows,
                    observed, partition, cache_path, bounds, vision_files, save_npz)

HERE = Path(__file__).resolve().parents[1]
PREV = ROOT/".sim-work/runs/sim18_semantic_01_verify"
CACHE = ROOT/".sim-work/cache/sim19_value_01"
CFG = json.loads((HERE/"configs/v19.json").read_bytes())
MODELS = ("state","signal","static","motion","full","sign")
SOURCES = ("d","visual","quarter","calibrated",*MODELS)
CASES = tuple(f"p{n}_{a}{s}" for n in (15,10,30) for a in (0,120,240) for s in ("","_wave"))
check(CFG["seeds"] == SEEDS and tuple(CFG["tasks"]) == TASKS and
      CFG["cases"] == list(CASES) and CFG["sources"] == list(SOURCES) and
      CFG["controllers"] == ["linear_goal","kine","adaptive","fixed"] and
      CFG["closed"] == dict(blocks=11,fruit=18,buttons=15) and
      [CFG[k] for k in ("batch","hidden","lr","wd","mm_scale","steps","features","cap_m")] ==
      [256,32,.001,.0001,5,800,36,.05] and CFG["periods"] == [15,10,30] and
      CFG["bootstrap_seed"]==261285 and CFG["bootstrap"]==4000 and
      CFG["history"]==[-2,-1,0] and CFG["clock_hz"]==[20,30,300], "V1.9 contract")


def images():
    return [PREV/f"frames_{t}_{tag}.npz" for t in TASKS for tag in SUBSETS]


def archived(stem):
    return [PREV/f"train_{stem}.json",PREV/f"goals_{stem}.npz",PREV/f"{stem}_adaptive.pt"]
