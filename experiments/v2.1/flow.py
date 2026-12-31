"""Adapter for the shared supervisor. Every charge is task/seed specific."""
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
LIBS = [SRC, SHARED, V20/"src", V19/"src", V18/"src", V17/"src", V16/"src", V15/"src", V14/"src", V13/"src", V12/"src", V11/"src", V10/"src", *(ROOT/d/"src" for d in
        ("v09","v08","v07","v05","v04","v03","v02","."))]
sys.path[:0] = list(map(str, LIBS))
from base21 import (CFG, TASKS, SUBSETS, SEEDS, cache_path, MODELS, images as previous_images,
                    archived, PREV, KINE, CACHE, VISION, vision_files)


def stages(work):
    env = dict(PYTHONPATH=os.pathsep.join([*map(str, LIBS), os.getenv("MUJOCO_LIB_DIR", "")]))
    pipeline = []
    version = [HERE/f for f in ("flow.py","workflow.json","PROTOCOL.md","configs/v21.json")]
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
    all_data = [cache_path(t, s) for t in TASKS for s in SUBSETS]
    cache = previous_images()
    tracks = [CACHE/f"{t}_{s}.npz" for t in TASKS for s in SUBSETS]
    import shots20,shots21
    shots = [m.CACHE/f"{t}_real_fit.npz" for m in (shots20,shots21) for t in TASKS]
    real = [ROOT/f"v05/cache/{t}_real_fit.npz" for t in TASKS]
    baseline += [shots20.PREV/"state.json",ROOT/".sim-work/runs/sim18_semantic_01_verify/state.json"]
    baseline += [shots20.PREV/f"frames_{t}_{s}.npz" for t in TASKS for s in SUBSETS]
    baseline += [ROOT/".sim-work/runs/sim18_semantic_01_verify"/f"frames_{t}_{s}.npz"
                 for t in TASKS for s in SUBSETS]
    images = [work/f.name for f in cache]
    prior = [p for t in TASKS for s in SEEDS for p in archived(f"{t}_{s}")]
    past_loops = [PREV/f"loop_{t}_{s}.npz" for t in TASKS for s in SEEDS]
    inputs = cache+baseline+all_data+prior+past_loops+shots+real+tracks

    def add(name, cmd, inputs, outputs, cost=0, kind="derived", always=False):
        pipeline.append(dict(name=name, cmd=[sys.executable,"-B", *map(str, cmd)],
                             inputs=list(dict.fromkeys(common+inputs)), outputs=outputs,
                             env=env, cost=cost, kind=kind, always=always, timeout=300))

    source = work/"source.json"
    freeze = [work/f for f in ("input.jsonl","cohort.json","shots.json","bridge.json")]
    probe = work/"probe.json"
    add("preflight",[SRC/"study21.py","preflight",work],inputs,[source],always=True)
    add("pilot",[SRC/"study21.py","pilot",work],[source,*inputs],[*images,*freeze])
    def previous(key):
        return [PREV/f"loop_{key}.npz",PREV/f"goals_{key}.npz"]
    add("initial_replay",[SRC/"study21.py","probe",work],
        [*baseline,*freeze,*previous(f"blocks_{SEEDS[0]}")],[probe],2,"rollout")
    trained,loops = [],[]
    for t in TASKS:
        z = [cache_path(t,s) for s in SUBSETS]+[ROOT/f"v05/cache/{t}_real_fit.npz"]
        xi = [work/f"frames_{t}_{s}.npz" for s in SUBSETS]
        xi += [p for p in shots+tracks if p.name.startswith(t+"_")]
        for seed in SEEDS:
            key = f"{t}_{seed}"
            pred = work/f"goals_{key}.npz"
            results = [pred,work/f"train_{key}.json",*[work/f"{key}_{k}.pt" for k in MODELS]]
            add("train_"+key,[SRC/"train21.py",work,t,seed],
                [probe,*freeze,*xi,*z,*baseline,*archived(key)],results,4800,"train")
            trained.extend(results)
            loop = work/f"loop_{key}.npz"
            add("loop_"+key,[SRC/"control21.py",work,t,seed],
                [*freeze,*results,*baseline,*previous(key)],[loop],32*CFG["closed"][t]+2,"rollout")
            loops.append(loop)
    raw = [source,*inputs,*images,*freeze,*trained,*loops]
    scored = [work/f for f in ("scored.jsonl","shards.json","training.json")]
    scored += [work/f"rows_{t}_{s}.jsonl" for t in TASKS for s in SEEDS]
    add("verify",[SRC/"study21.py","verify",work],raw,scored)
    add("science",[SRC/"study21.py","science",work],[*raw,*scored],[work/"science.json"])
    pub = work/"publish/reports/v2.1"
    add("report",[SRC/"study21.py","report",work],[work/"science.json",*raw,*scored],
        [work/"checks.json",pub/"V21.md",pub/"V21_tables.md",work/"V21.html"])
    return pipeline
