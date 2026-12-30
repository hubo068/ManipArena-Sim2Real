"""Lock both the V1.2 visual heads and V1.3 confidence estimates."""
import json
from pathlib import Path
import numpy as np
from base13 import (ROOT, V10, SEEDS, TASKS, SUBSETS, cache_path, check, digest, save_npz,
                    rows, observed, partition, archived as vision_files, PREV as VISION)

HERE = Path(__file__).resolve().parents[1]
PREV = ROOT/".sim-work/runs/sim13_trust_01"
MODELS = ("gain","track","recover")
CFG = json.loads((HERE/"configs/v14.json").read_bytes())
check(CFG["seeds"] == SEEDS and tuple(CFG["tasks"]) == TASKS
      and CFG["sources"] == ["d","visual","fixed","fused","gain"]
      and CFG["controllers"] == ["linear_goal","track","recover"]
      and CFG["cases"] == ["clean","y20","yn20","y10","x20","xn20"]
      and CFG["grid"] == [0,.25,.5,.75,1] and CFG["pair_loss"] == 1
      and CFG["gain_scale_mm"] == 50 and CFG["bootstrap_seed"] == 261284
      and CFG["batch"] == 256 and CFG["bootstrap"] == 4000, "V1.4 contract")


def images():
    return [PREV/f"frames_{t}_{tag}.npz" for t in TASKS for tag in SUBSETS]


def archived(stem):
    return [PREV/f"train_{stem}.json",PREV/f"goals_{stem}.npz",PREV/f"{stem}_confidence.pt"]


def bounds(ix, sizes):
    """Only labels can see +20. Both endpoints must belong to the same episode."""
    end = np.cumsum(sizes)
    check(ix.ndim == 1 and ix.dtype.kind in "iu" and len(ix) > 0
          and (ix >= 0).all() and (ix < end[-1]).all(), "invalid start")
    check((ix + 20 < end[np.searchsorted(end, ix, side="right")]).all(), "future crosses episode")
