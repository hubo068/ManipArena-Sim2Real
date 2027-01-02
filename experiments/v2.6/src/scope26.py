"""Pinned predecessors and disjoint calibration/test indices inside the training split."""
from pathlib import Path
from data22 import ROOT, read, require
from scope25 import OLD22, OLD23, PREVIOUS as OLD24, VERSIONS
from stats26 import VIEWS

HERE = Path(__file__).resolve().parents[1]
OLD25 = ROOT/".sim-work/runs/sim25_motion_01"
RECEIPT25 = ROOT/".sim-work/receipts/v2.5.json"
CONFIG = read(HERE/"configs/v26.json")
PLAN = read(HERE/"workflow.json")
UNITS = [(t,s,v) for t in VERSIONS for s in VERSIONS[t] for v in VIEWS[4:]]
TAGS = [f"{t}_{s}_{v}" for t in VERSIONS for s in VERSIONS[t] for v in VIEWS]
require(CONFIG["seeds"]==VERSIONS and PLAN["budget"]==800*len(UNITS)==16800 and
        tuple(CONFIG["views"])==VIEWS and len(TAGS)==49 and CONFIG["bootstrap_seed"]==261685
        and CONFIG["draws"]==4000 and CONFIG["horizons"]==[1,5,10] and
        (CONFIG["calibration"],CONFIG["evaluation"])==(8,16) and
        CONFIG["cutoff"]==.75 and CONFIG["temperatures"]==[1,2,4,8],"study design")


def ids(tag):
    return [f"{tag}_{a}_{j:02d}_{i:02d}" for a in "RAE" for j in range(8,24) for i in range(16)]
