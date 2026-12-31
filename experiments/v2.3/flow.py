"""V2.3 uses authenticated V2.2 data and matched full checkpoints without training them again."""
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
LIBS = [SRC, SHARED, ROOT/"experiments/v2.2/src", ROOT/"experiments/v2.1.1/src", ROOT/"experiments/v2.1/src", V20/"src", V19/"src", V18/"src", V17/"src", V16/"src", V15/"src", V14/"src", V13/"src", V12/"src", V11/"src", V10/"src", *(ROOT/d/"src" for d in
        ("v09","v08","v07","v05","v04","v03","v02","."))]
sys.path[:0] = list(map(str, LIBS))
from base21 import (CFG, TASKS, SUBSETS, SEEDS, cache_path, MODELS, images as previous_images,
                    archived, PREV, KINE, CACHE, VISION, vision_files)


def stages(work):
    env = dict(PYTHONPATH=os.pathsep.join([*map(str, LIBS), os.getenv("MUJOCO_LIB_DIR", "")]))
    pipeline = []
    version = [HERE/f for f in ("flow.py","workflow.json","PROTOCOL.md","configs/v23.json")]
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
    from scope23 import OLD22, MARKS, CONFIG, UNITS, TAGS, VERSIONS, RECEIPT
    baseline.extend([ROOT/"experiments/v2.2/configs/v22.json", RECEIPT, OLD22/"state.json", MARKS])
    raw = []
    for t in TASKS:
        baseline.extend([CACHE/f"{t}_new_fit.npz",cache_path(t,"new_fit"),
                         cache_path(t,"real_check"),ROOT/f"v05/cache/{t}_real_fit.npz"])
        raw.extend(rgb/f"{t}_{tag}_{j:02d}.{ext}" for tag,n in zip(FOLDS,LENGTH)
                   for j in range(n) for ext in ("npz","json"))
    common = list(dict.fromkeys(common+baseline))
    archive = [OLD22/name for name in ("input.jsonl","science.json","source.json","probe.json")]
    for t in TASKS:
        archive += [OLD22/f"{t}.npz",OLD22/f"audit_{t}.json"]
        for seed in SEEDS:
            k = f"{t}_{seed}"
            archive += [OLD22/f"{k}.json",OLD22/f"{k}.npz",*[OLD22/f"{k}_{v}.pt" for v in "RAE"]]
    src = SRC/"study23.py"
    def add(name,inputs,outputs,cost=0,args=()):
        cmd = [sys.executable,"-B",str(src),"train" if cost else name,str(work),*map(str,args)]
        pipeline.append(dict(name=name,cmd=cmd,inputs=list(dict.fromkeys(common+inputs)),
                             outputs=outputs,env=env,cost=cost,kind="train" if cost else "derived",
                             always=name=="preflight",timeout=600))
    sources = [work/"source.json"]
    pilot = [work/k for k in ("cohort.json","input.jsonl","probe.json")]
    add("preflight",raw+archive,sources)
    add("pilot",sources+raw+archive,pilot)
    audit = [work/"diagnostics.json"]
    add("diagnostics",sources+raw+archive+pilot,audit)
    trained = []
    for t,s,v in UNITS:
        k = f"{t}_{s}_{v}"
        out = [work/f"{k}.npz",work/f"{k}.json",*[work/f"{k}_{arm}.pt" for arm in "RAE"]]
        add("train_"+k,pilot+audit+[OLD22/f"{t}.npz",OLD22/f"{t}_{s}.json"],out,800,(t,s,v))
        trained.extend(out)
    score = [work/f"rows_{tag}.jsonl" for tag in TAGS]
    score.extend(work/x for x in ("training.json","scored.jsonl","shards.json"))
    basis = sources+pilot+audit+trained+archive
    add("verify",basis+raw,score)
    add("science",basis+score,[work/"science.json"])
    reports = [work/"publish/reports/v2.3"/name for name in ("V23.md","V23_tables.md")]
    add("report",basis+score+[work/"science.json"],reports+[work/"checks.json",work/"V23.html"])
    return pipeline
