"""Adapter for the shared supervisor. Zero-update offline replay."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE/"src"
SHARED = ROOT/"experiments/shared"
V20 = ROOT/"experiments/v2.0"
V19 = ROOT/"experiments/v1.9"
V18 = ROOT/"experiments/v1.8"
V17 = ROOT/"experiments/v1.7"
V16 = ROOT/"experiments/v1.6"
V15 = ROOT/"experiments/v1.5"
V14 = ROOT/"experiments/v1.4"
V13 = ROOT/"experiments/v1.3"
V12 = ROOT/"experiments/v1.2"
V11 = ROOT/"experiments/v1.1"
V10 = ROOT/"experiments/v1.0"
LIBS = [SRC, SHARED, ROOT/"experiments/v2.1/src", V20/"src", V19/"src", V18/"src", V17/"src", V16/"src", V15/"src", V14/"src", V13/"src", V12/"src", V11/"src", V10/"src", *(ROOT/d/"src" for d in
        ("v09","v08","v07","v05","v04","v03","v02","."))]
sys.path[:0] = list(map(str, LIBS))
from base21 import (CFG, TASKS, SUBSETS, SEEDS, cache_path, MODELS, images as previous_images,
                    archived, PREV, KINE, CACHE, VISION, vision_files)


def stages(work):
    env = dict(PYTHONPATH=os.pathsep.join([*map(str, LIBS), os.getenv("MUJOCO_LIB_DIR", "")]))
    pipeline = []
    version = [HERE/f for f in ("flow.py","workflow.json","PROTOCOL.md","configs/v211.json","README.md")]
    common = [*version, *sorted(SRC.glob("*.py")), *sorted((HERE/"tests").glob("test_*.py"))]
    baseline = [p for d in LIBS[2:] for p in sorted(d.glob("*.py"))]
    baseline += [V20/"tests/test_control20.py", V16/"tests/test_control16.py", SHARED/"science10.py", V10/"PROTOCOL.md", V10/"configs/v10.json",
                 *[V10/"data"/f for f in ("expected.json","input.jsonl","frozen.json","summary.json")],
                 ROOT/"v03/data/geometry.json", ROOT/"v03/data/scope.json", ROOT/"v05/data/scope.json",
                 ROOT/"v05/data/inputs.json", ROOT/"v09/data/training.json", ROOT/"v09/data/loop.json"]
    baseline += [ROOT/d/"configs"/(d+".json") for d in ("v03","v05","v07","v08","v09")]
    baseline += [ROOT/"configs/v01.json", ROOT/"v02/data/official_index.json", V11/"configs/v11.json",
                 V12/"configs/v12.json", V13/"configs/v13.json", V14/"configs/v14.json", V15/"configs/v15.json", V16/"configs/v16.json", V17/"configs/v17.json", V18/"configs/v18.json", V19/"configs/v19.json", V20/"configs/v20.json", ROOT/".sim-work/receipts/v2.0.json", PREV/"shots.json",
                 ROOT/".sim-work/receipts/v1.2.json", ROOT/".sim-work/receipts/v1.7.json",
                 PREV/"state.json", PREV/"input.jsonl", PREV/"science.json"]
    import shots20
    paired = [cache_path(t,"new_fit") for t in TASKS]
    paired += [ROOT/"v05/cache"/f"{t}_real_fit.npz" for t in TASKS]
    for t in TASKS:
        paired.extend([shots20.CACHE/f"{t}_real_fit.npz",CACHE/f"{t}_new_fit.npz",
                       PREV/f"frames_{t}_new_fit.npz"])
    common = list(dict.fromkeys([*common,*baseline,*paired,ROOT/"experiments/v2.1/configs/v21.json",
        ROOT/".sim-work/receipts/v2.1.json",ROOT/".sim-work/runs/sim21_scale_01/bridge.json"]))
    def add(name,inputs,outputs):
        pipeline.append(dict(name=name,cmd=[sys.executable,"-B",str(SRC/"study211.py"),name,str(work)],
                             inputs=common+[work/i for i in inputs], outputs=[work/i for i in outputs],
                             env=env,cost=0,kind="derived",always=name=="preflight",timeout=300))
    pilot = ["input.jsonl","cohort.json"]
    raw = ["main.jsonl","paired.jsonl","scored.jsonl","shards.json","raw.json"]
    add("preflight",[],["source.json"])
    add("pilot",["source.json"],pilot)
    add("verify",pilot,raw)
    add("science",pilot+raw,["science.json"])
    add("report",pilot+raw+["science.json"],["publish/reports/v2.1.1/V211.md","checks.json"])
    return pipeline
