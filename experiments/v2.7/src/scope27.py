"""Training roster, archived controls, primary paired seeds and one sensitivity run."""
from pathlib import Path
from data22 import ROOT, read, require
from scope26 import OLD22, OLD23, OLD24, OLD25, VERSIONS, ids

HERE = Path(__file__).resolve().parents[1]
OLD26 = ROOT/".sim-work/runs/sim26_transfer_01"
RECEIPT26 = ROOT/".sim-work/receipts/v2.6.json"
CONFIG = read(HERE/"configs/v27.json")
PLAN = read(HERE/"workflow.json")
NEW = ("aligned","matched","nohist","nogoal","nostate")
PRIOR = ("full","face","dual","motion","actor")
VIEWS = PRIOR+NEW
ARMS = ("R","A","E")
CORE = {t:seeds[:2 if t=="fruit" else 1] for t,seeds in VERSIONS.items()}
EXTRA = ("fruit",261272,"aligned")
UNITS = [(t,s,v) for t in CORE for s in CORE[t] for v in NEW]+[EXTRA]
BASE = [(t,s,v) for t in VERSIONS for s in VERSIONS[t] for v in PRIOR]
TAGS = [f"{t}_{s}_{v}" for t,s,v in BASE+UNITS]
NAMES = ("actor","aligned")
require(CONFIG["paired"]==CORE and tuple(CONFIG["additional"])==EXTRA and tuple(CONFIG["variants"])==NEW
        and CONFIG["training"]==800*len(UNITS)==16800 and CONFIG["rollouts"]==64 and PLAN["budget"]==16864
        and CONFIG["goal_steps"]==[2,5,20] and CONFIG["aux_steps"]==[2,10,20]
        and CONFIG["packets"]==4 and CONFIG["bootstrap_seed"]==261685 and CONFIG["draws"]==4000
        and (CONFIG["calibration"],CONFIG["evaluation"])==(8,16) and len(set(TAGS))==56
        and CONFIG["plant"]==dict(task="fruit",seed=261270,arm="A",window=7,models=list(NAMES),Hz=30,ticks=30),
        "registered design")
