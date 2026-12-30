"""Adapter for the shared supervisor. Every charge is task/seed specific."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE/"src"
SHARED = ROOT/"experiments/shared"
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
LIBS = [SRC, SHARED, V19/"src", V18/"src", V17/"src", V16/"src", V15/"src", V14/"src", V13/"src", V12/"src", V11/"src", V10/"src", *(ROOT/d/"src" for d in
        ("v09","v08","v07","v05","v04","v03","v02","."))]
sys.path[:0] = list(map(str, LIBS))
from base20 import (CFG, TASKS, SUBSETS, SEEDS, cache_path, MODELS, images as previous_images,
                    archived, PREV, KINE, CACHE, VISION, vision_files)


def prospective(work):
    env = dict(PYTHONPATH=os.pathsep.join([*map(str, LIBS), os.getenv("MUJOCO_LIB_DIR", "")]))
    pipeline = []
    version = [HERE/f for f in ("flow.py","workflow.json","PROTOCOL.md","configs/v20.json")]
    common = [*version, *sorted(SRC.glob("*.py")), *sorted((HERE/"tests").glob("test_*.py"))]
    baseline = [p for d in LIBS[2:] for p in sorted(d.glob("*.py"))]
    baseline += [V16/"tests/test_control16.py", SHARED/"science10.py", V10/"PROTOCOL.md", V10/"configs/v10.json",
                 *[V10/"data"/f for f in ("expected.json","input.jsonl","frozen.json","summary.json")],
                 ROOT/"v03/data/geometry.json", ROOT/"v03/data/scope.json", ROOT/"v05/data/scope.json",
                 ROOT/"v05/data/inputs.json", ROOT/"v09/data/training.json", ROOT/"v09/data/loop.json"]
    baseline += [ROOT/d/"configs"/(d+".json") for d in ("v03","v05","v07","v08","v09")]
    baseline += [ROOT/"configs/v01.json", ROOT/"v02/data/official_index.json", V11/"configs/v11.json",
                 V12/"configs/v12.json", V13/"configs/v13.json", V14/"configs/v14.json", V15/"configs/v15.json", V16/"configs/v16.json", V17/"configs/v17.json", V18/"configs/v18.json", V19/"configs/v19.json", ROOT/".sim-work/receipts/v1.9.json", KINE/"state.json", VISION/"state.json",
                 ROOT/".sim-work/receipts/v1.2.json", ROOT/".sim-work/receipts/v1.7.json",
                 PREV/"state.json", PREV/"input.jsonl", PREV/"science.json"]
    all_data = [cache_path(t, s) for t in TASKS for s in SUBSETS]
    cache = previous_images()
    tracks = [CACHE/f"{t}_{s}.npz" for t in TASKS for s in SUBSETS]
    import shots20, appearance20
    common += tracks + [shots20.CACHE/f"{t}_real_fit.npz" for t in TASKS]
    common += [ROOT/f"v05/cache/{t}_real_fit.npz" for t in TASKS]
    baseline += appearance20.files()
    def frozen_k(key):
        return [KINE/f"train_{key}.json",KINE/f"{key}_kine.pt"]
    images = [work/f.name for f in cache]
    prior = [p for t in TASKS for s in SEEDS for p in archived(f"{t}_{s}")+vision_files(f"{t}_{s}")]
    prior += [p for t in TASKS for s in SEEDS for p in frozen_k(f"{t}_{s}")]
    def old(t, s):
        k = f"{t}_{s}"
        return [V10/"data"/(k+ext) for ext in (".npz",".jsonl",".done.json")]+[
            V10/"data"/("train_"+k+".json"), ROOT/"v09/weights"/(k+"_dq.pt"),
            *[V10/"weights"/(k+"_"+key+".pt") for key in ["guided","blind"]]]
    historic = [p for t in TASKS for s in SEEDS for p in old(t,s)]

    past_loops = [PREV/f"loop_{t}_{s}.npz" for t in TASKS for s in SEEDS]

    def add(name, cmd, inputs, outputs, cost=0, kind="derived", always=False):
        pipeline.append(dict(name=name, cmd=[sys.executable,"-B", *map(str, cmd)],
                             inputs=list(dict.fromkeys(common+inputs)), outputs=outputs,
                             env=env, cost=cost, kind=kind, always=always, timeout=300))

    manifest = work/"source.json"
    freeze = [work/"input.jsonl", work/"cohort.json",work/"shots.json"]
    probe = work/"probe.json"
    add("preflight", [SRC/"study20.py", "preflight", work],
        cache+baseline+all_data+historic+prior+past_loops, [manifest], always=True)
    add("pilot", [SRC/"study20.py", "pilot", work],
        [manifest, *cache, *all_data, *baseline, *prior, *historic], [*images, *freeze])
    add("initial_replay", [SRC/"study20.py", "probe", work], [*freeze,*old("blocks",SEEDS[0]),
        *baseline,cache_path("blocks","new_fit")], [probe], 4, "rollout")
    trained, loops, goals = [], [], []
    for t in TASKS:
        z = [cache_path(t,s) for s in SUBSETS]
        xi = [work/f"frames_{t}_{s}.npz" for s in SUBSETS]
        for s in SEEDS:
            key = f"{t}_{s}"
            pred = work/f"goals_{key}.npz"
            results = [pred, work/f"train_{key}.json", *[work/f"{key}_{mode}.pt" for mode in MODELS]]
            add("train_"+key, [SRC/"train20.py", work, t, s],
                [probe, *freeze, *xi, *z, *baseline, *archived(key), *frozen_k(key), *vision_files(key), ROOT/f"v09/weights/{key}_dq.pt"],
                results, 6*CFG["steps"], "train")
            trained.extend(results)
            goals.append(pred)
            loop = work/f"loop_{key}.npz"
            add("loop_"+key, [SRC/"control20.py", work, t, s],
                [*freeze, *results, *baseline, *old(t,s), PREV/loop.name, *archived(key), *frozen_k(key), z[0]], [loop],
                54*CFG["closed"][t]+4, "rollout")
            loops.append(loop)
    raw = [*past_loops, *baseline, *prior, *all_data, *historic, *freeze, *goals, *loops]
    scored = [work/f for f in ("scored.jsonl","shards.json","training.json")]
    scored += [work/f"rows_{t}_{s}.jsonl" for t in TASKS for s in SEEDS]
    add("verify", [SRC/"study20.py","verify",work], [manifest,*raw,*trained,*images], scored)
    add("science", [SRC/"study20.py","science",work], [*raw, *trained,*scored], [work/"science.json"])
    pub = work/"publish/reports/v2.0"
    add("report", [SRC/"study20.py","report",work], [work/"science.json", *raw, *scored,
        *[f for f in trained if f.suffix == ".json"]], [work/"checks.json",
        pub/"V20.md",pub/"V20_tables.md",work/"V20.html"])
    return pipeline

def stages(work):
    """Separate, zero-budget replay. Never expose the charged commands to the runner."""
    source = ROOT/".sim-work/runs/sim20_interface_01"
    pipeline = prospective(work)
    pre, pilot = pipeline[:2]
    outputs = [p for step in pipeline[:-3] for p in step["outputs"]]
    originals = [source/p.name for p in outputs]
    evidence = [source/x for x in ("state.json", "plan.json", "events.jsonl","science.json","scored.jsonl")]
    evidence += [ROOT/".sim-work/staging/frozen20.tar.gz", *originals]
    for item in (pre, pilot):
        item["cmd"][2] = str(SRC/"repair20.py")
        item["inputs"] = list(dict.fromkeys(item["inputs"] + evidence))
    pre["outputs"].append(work/"provenance.json")
    pilot["inputs"].append(work/"provenance.json")
    pilot["outputs"].extend(p for stage in pipeline[2:-3] for p in stage["outputs"])
    scoring = pipeline[-2]
    scoring["cmd"][2] = str(SRC/"repair20.py")
    scoring["inputs"] += [source/"science.json", source/"scored.jsonl"]
    return [pre, pilot, *pipeline[-3:]]
