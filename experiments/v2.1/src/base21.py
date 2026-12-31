"""Bindings to immutable V2.0 replay and fit-only observations."""
import json
from pathlib import Path
from base18 import (ROOT, KINE, VISION, SEEDS, SUBSETS, TASKS, V10, check, digest, rows,
                    observed, partition, cache_path, bounds, vision_files, save_npz)

HERE = Path(__file__).resolve().parents[1]
PREV = ROOT/".sim-work/runs/sim20_interface_01_verify"
CACHE = ROOT/".sim-work/cache/sim19_value_01"
CFG = json.loads((HERE/"configs/v21.json").read_bytes())
SCALES = (6,12,24,48)
MODELS = tuple(f"{g}{n}" for n in SCALES for g in "RACE")
REFERENCES = tuple("old"+g for g in "ABCE")
SOURCES = MODELS+REFERENCES
CASES = ("p15_0","p15_0_wave")
check(CFG["seeds"]==SEEDS and tuple(CFG["tasks"])==TASKS and CFG["scales"]==list(SCALES)
      and CFG["sources"]==CFG["controllers"]==list(SOURCES) and CFG["cases"]==list(CASES)
      and CFG["closed"]==dict(blocks=11,fruit=18,buttons=15) and
      [CFG[k] for k in ("batch","hidden","lr","wd","steps","checkpoint","features","shots",
                        "sim_shots","target_limit_m","cap_m","bootstrap","bootstrap_seed")]==
      [256,32,.001,.0001,400,200,247,48,12,.4,.05,4000,261285] and
      CFG["clock_hz"]==[20,30,300] and CFG["history"]==[-2,-1,0], "V2.1 contract")


def images():
    return [PREV/f"frames_{t}_{tag}.npz" for t in TASKS for tag in SUBSETS]


def archived(stem):
    return [PREV/f"train_{stem}.json",PREV/f"goals_{stem}.npz",
            *[PREV/f"{stem}_{k}.pt" for k in "ABCE"]]
