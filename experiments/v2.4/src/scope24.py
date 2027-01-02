"""V2.4 population and authenticated archives."""
from pathlib import Path
from data22 import ROOT, read, require
from scope23 import OLD22, VERSIONS, ids

HERE = Path(__file__).resolve().parents[1]
OLD23 = ROOT/".sim-work/runs/sim23_ablate_01"
RECEIPT23 = ROOT/".sim-work/receipts/v2.3.json"
LABELS = [ROOT/".sim-work/cache"/name for name in ("a24.json","b24.json")]
CONFIG = read(HERE/"configs/v24.json")
PLAN = read(HERE/"workflow.json")
VIEWS = ("full","face","dual","gate","semantic")
UNITS = [(t,s,v) for t in VERSIONS for s in VERSIONS[t] for v in VIEWS[2:]]
TAGS = [f"{t}_{s}_{v}" for t in VERSIONS for s in VERSIONS[t] for v in VIEWS]
require(CONFIG["seeds"]==VERSIONS and PLAN.get("origin_budget",PLAN["budget"])==800*len(UNITS)==16800 and
        tuple(CONFIG["views"])==VIEWS and len(TAGS)==35, "study design")

OLD24 = ROOT/".sim-work/runs/sim24_views_01"
BUNDLE = ROOT/".sim-work/staging/freeze24.tar.gz"
PANELS = ROOT/".sim-work/staging/panels24.tar.gz"
