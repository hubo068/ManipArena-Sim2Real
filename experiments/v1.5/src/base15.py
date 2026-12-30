"""Read-only V1.4 targets, V1.2 heads and a fixed intervention contract."""
import json
from pathlib import Path
import numpy as np
from base13 import (ROOT, V10, SEEDS, TASKS, SUBSETS, cache_path, check, digest, save_npz,
                    rows, observed, partition, archived as vision_files, PREV as VISION)

HERE = Path(__file__).resolve().parents[1]
PREV = ROOT/".sim-work/runs/sim14_gain_01"
MODELS = ("direction","pair","project")
CFG = json.loads((HERE/"configs/v15.json").read_bytes())
check(CFG["seeds"] == SEEDS and tuple(CFG["tasks"]) == TASKS
      and CFG["sources"] == ["d","visual","fixed","fused","gain","hold","velocity",
                             "blank","shuffle","quarter","direction"]
      and CFG["controllers"] == ["linear_goal","pair","project"]
      and CFG["cases"] == ["clean","y20","wave","warm","warm_y20","warm_wave"]
      and CFG["pair_loss"] == 1 and CFG["period_s"] == .8
      and CFG["strength"] == .25 and CFG["thresholds"] == [.4,.6]
      and CFG["bootstrap_seed"] == 261285 and CFG["batch"] == 256
      and CFG["bootstrap"] == 4000 and CFG["cap_m"] == .05, "V1.5 contract")


def images():
    return [PREV/f"frames_{t}_{tag}.npz" for t in TASKS for tag in SUBSETS]


def archived(stem):
    return [PREV/f"train_{stem}.json",PREV/f"goals_{stem}.npz",PREV/f"{stem}_gain.pt"]


def bounds(ix, sizes):
    """Only labels can see +20. Both endpoints must belong to the same episode."""
    end = np.cumsum(sizes)
    check(ix.ndim == 1 and ix.dtype.kind in "iu" and len(ix) > 0
          and (ix >= 0).all() and (ix < end[-1]).all(), "invalid start")
    check((ix + 20 < end[np.searchsorted(end, ix, side="right")]).all(), "future crosses episode")
