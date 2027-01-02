"""Frozen V2.5 cohort, view order and verified prior."""
from pathlib import Path
from data22 import ROOT, read, require
from scope24 import OLD22, OLD23, LABELS, VERSIONS, ids
from stats25 import VIEWS

HERE = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT/".sim-work/runs/sim24_views_01_verify"
RECEIPT24 = ROOT/".sim-work/receipts/v2.4.json"
DENSE = [ROOT/".sim-work/cache"/name for name in ("a25.json","b25.json")]
PANELS = ROOT/".sim-work/staging/frames25.tar.gz"
CONFIG = read(HERE/"configs/v25.json")
PLAN = read(HERE/"workflow.json")
UNITS = [(t,s,v) for t in VERSIONS for s in VERSIONS[t] for v in VIEWS[3:]]
TAGS = [f"{t}_{s}_{v}" for t in VERSIONS for s in VERSIONS[t] for v in VIEWS]
require(CONFIG["seeds"]==VERSIONS and PLAN["budget"]==800*len(UNITS)==16800 and
        tuple(CONFIG["views"])==VIEWS and len(TAGS)==42 and CONFIG["bootstrap_seed"]==261585
        and CONFIG["draws"]==4000 and CONFIG["horizons"]==[1,5,10],"study design")
