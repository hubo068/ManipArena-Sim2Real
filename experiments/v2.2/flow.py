"""Adapter for the shared supervisor. Separate three-camera data preparation and replayable fixed-budget fits."""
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
LIBS = [SRC, SHARED, ROOT/"experiments/v2.1.1/src", ROOT/"experiments/v2.1/src", V20/"src", V19/"src", V18/"src", V17/"src", V16/"src", V15/"src", V14/"src", V13/"src", V12/"src", V11/"src", V10/"src", *(ROOT/d/"src" for d in
        ("v09","v08","v07","v05","v04","v03","v02","."))]
sys.path[:0] = list(map(str, LIBS))
from base21 import (CFG, TASKS, SUBSETS, SEEDS, cache_path, MODELS, images as previous_images,
                    archived, PREV, KINE, CACHE, VISION, vision_files)


def stages(work):
    env = dict(PYTHONPATH=os.pathsep.join([*map(str, LIBS), os.getenv("MUJOCO_LIB_DIR", "")]))
    pipeline = []
    version = [HERE/f for f in ("flow.py","workflow.json","PROTOCOL.md","configs/v22.json")]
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
    from images22 import CACHE as rgb, FOLDS, LENGTH, OLD
    import shots20
    baseline.extend([ROOT/"experiments/v2.1/configs/v21.json",ROOT/"experiments/v2.1.1/configs/v211.json",
                     ROOT/"data/v01/episodes.csv",OLD/"state.json",OLD/"bridge.json",
                     ROOT/".sim-work/receipts/v2.1.1.json",ROOT/".sim-work/receipts/v2.1.json"])
    history = []
    tiles = {}
    for t in TASKS:
        baseline.extend([CACHE/f"{t}_new_fit.npz",cache_path(t,"new_fit"),
                         cache_path(t,"real_check"),ROOT/f"v05/cache/{t}_real_fit.npz"])
        history.extend([CACHE/f"{t}_real_check.npz",OLD/f"frames_{t}_real_check.npz"])
        for seed in SEEDS:
            key = f"{t}_{seed}"
            history += [OLD/f"train_{key}.json",OLD/f"goals_{key}.npz",
                        *[OLD/f"{key}_{k}12.pt" for k in "RAE"]]
        tiles[t] = [rgb/f"{t}_{tag}_{j:02d}.{ext}" for tag,n in zip(FOLDS,LENGTH)
                    for j in range(n) for ext in ("npz","json")]
    common = list(dict.fromkeys(common+baseline))
    def add(name,cmd,inputs,outputs,cost=0):
        pipeline.append(dict(name=name,cmd=[sys.executable,"-B",*map(str,cmd)],
                            inputs=list(dict.fromkeys(common+inputs)),outputs=outputs,
                            env=env,cost=cost,kind="train" if cost else "derived",
                            always=name=="preflight",timeout=360))
    src = SRC/"study22.py"
    raw = [p for t in TASKS for p in tiles[t]]
    sources = [work/"source.json"]
    pilot = [work/k for k in ("cohort.json","input.jsonl","probe.json")]
    add("preflight",[src,"preflight",work],raw,sources)
    add("pilot",[src,"pilot",work],sources+raw+history,pilot)
    datasets = []
    for t in TASKS:
        out = [work/f"{t}.npz",work/f"audit_{t}.json"]
        add("labels_"+t,[src,"labels",work,t],sources+pilot+tiles[t],out)
        datasets.extend(out)
    trained = []
    for t in TASKS:
        for seed in SEEDS:
            k = f"{t}_{seed}"
            out = [work/f"{k}.npz",work/f"{k}.json",*[work/f"{k}_{v}.pt" for v in "RAE"]]
            add("train_"+k,[SRC/"fit22.py",work,t,seed],pilot+datasets,out,800)
            trained.extend(out)
    score = [work/f"rows_{t}_{s}.jsonl" for t in TASKS for s in SEEDS]
    score.extend([work/x for x in ("training.json","scored.jsonl","shards.json")])
    basis = sources+pilot+datasets+trained
    add("verify",[src,"verify",work],basis+raw+history,score)
    add("science",[src,"science",work],basis+score,[work/"science.json"])
    reports = [work/"publish/reports/v2.2"/name for name in ("V22.md","V22_tables.md")]
    add("report",[src,"report",work],basis+score+[work/"science.json"],reports+[work/"checks.json",work/"V22.html"])
    return pipeline
