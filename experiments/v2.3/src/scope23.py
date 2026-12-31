"""Frozen data lineage and factor ordering."""
from pathlib import Path
from data22 import ROOT, read, require, SEEDS, CFG
from pairs23 import VARIANTS

HERE = Path(__file__).resolve().parents[1]
OLD22 = ROOT/".sim-work/runs/sim22_supervision_01"
MARKS = ROOT/".sim-work/cache/anchors23.json"
RECEIPT = ROOT/".sim-work/receipts/v2.2.json"
CONFIG = read(HERE/"configs/v23.json")
PLAN = read(HERE/"workflow.json")
VERSIONS = CONFIG["seeds"]
require(VERSIONS==dict(fruit=SEEDS[:3],blocks=SEEDS[:2],buttons=SEEDS[:2])
        and tuple(CONFIG["variants"])==VARIANTS
        and [CONFIG[k] for k in ("bootstrap","bootstrap_seed")]==[4000,261385]
        and all(CONFIG[k]==CFG[k] for k in ("batch","steps","pretrain")), "design drift")
UNITS = [(t,s,v) for t in VERSIONS for s in VERSIONS[t] for v in VARIANTS[1:]]
TAGS = [f"{t}_{s}_{v}" for t in VERSIONS for s in VERSIONS[t] for v in VARIANTS]
require(PLAN["budget"]==CONFIG["budget"]==800*len(UNITS)==16800, "budget")


def ids(tag):
    return [f"{tag}_{arm}_{j:02d}_{i:02d}" for arm in "RAE" for j in range(24) for i in range(16)]
