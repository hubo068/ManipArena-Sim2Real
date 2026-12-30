"""Bindings to immutable V1.9 replay and fit-only observations."""
import json
from pathlib import Path
from base18 import (ROOT, KINE, VISION, SEEDS, SUBSETS, TASKS, V10, check, digest, rows,
                    observed, partition, cache_path, bounds, vision_files, save_npz)

HERE = Path(__file__).resolve().parents[1]
PREV = ROOT/".sim-work/runs/sim19_value_01_verify"
CACHE = ROOT/".sim-work/cache/sim19_value_01"
CFG = json.loads((HERE/"configs/v20.json").read_bytes())
SOURCES = ("d","visual","A","B","C","D","E","F","A_state","A_grid","E_state")
MODELS = tuple("ABCDEF")
CASES = ("p15_0","p15_0_wave","p15_120","p15_120_wave","p15_240","p15_240_wave")
check(CFG["seeds"] == SEEDS and tuple(CFG["tasks"]) == TASKS and
      CFG["cases"] == list(CASES) and CFG["sources"] == list(SOURCES) and
      CFG["controllers"] == ["d_linear","d_kine","d_adaptive","d_fixed","A_linear","B_linear","C_linear","D_linear","E_linear","F_linear","A_state_linear","A_grid_linear","E_state_linear"] and
      CFG["sim_steps"]=={"A":0,"B":800,"C":400,"D":160,"E":400,"F":160} and CFG["target_limit_m"]==.4 and
      CFG["closed"] == dict(blocks=11,fruit=18,buttons=15) and
      [CFG[k] for k in ("batch","hidden","lr","wd","shots","steps","features","cap_m")] ==
      [256,32,.001,.0001,12,800,247,.05] and CFG["periods"] == [15] and
      CFG["bootstrap_seed"]==261285 and CFG["bootstrap"]==4000 and
      CFG["history"]==[-2,-1,0] and CFG["clock_hz"]==[20,30,300], "V2.0 contract")


def images():
    return [PREV/f"frames_{t}_{tag}.npz" for t in TASKS for tag in SUBSETS]


def archived(stem):
    return [PREV/f"train_{stem}.json",PREV/f"goals_{stem}.npz"]
