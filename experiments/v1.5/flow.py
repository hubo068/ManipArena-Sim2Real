"""Adapter for the shared supervisor. Every charge is task/seed specific."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE/"src"
SHARED = ROOT/"experiments/shared"
V14 = ROOT/"experiments/v1.4"
V13 = ROOT/"experiments/v1.3"
V12 = ROOT/"experiments/v1.2"
V11 = ROOT/"experiments/v1.1"
V10 = ROOT/"experiments/v1.0"
LIBS = [SRC, SHARED, V14/"src", V13/"src", V12/"src", V11/"src", V10/"src", *(ROOT/d/"src" for d in
        ("v09","v08","v07","v05","v04","v03","v02","."))]
sys.path[:0] = list(map(str, LIBS))
from base15 import (CFG, TASKS, SUBSETS, SEEDS, cache_path, MODELS, images as previous_images,
                    archived, PREV, VISION, vision_files)


def stages(work):
    env = dict(PYTHONPATH=os.pathsep.join([*map(str, LIBS), os.getenv("MUJOCO_LIB_DIR", "")]))
    pipeline = []
    version = [HERE/f for f in ("flow.py","workflow.json","PROTOCOL.md","configs/v15.json")]
    common = [*version, *sorted(SRC.glob("*.py")), *sorted((HERE/"tests").glob("test_*.py"))]
    baseline = [p for d in LIBS[2:] for p in sorted(d.glob("*.py"))]
    baseline += [SHARED/"science10.py", V10/"PROTOCOL.md", V10/"configs/v10.json",
                 *[V10/"data"/f for f in ("expected.json","input.jsonl","frozen.json","summary.json")],
                 ROOT/"v03/data/geometry.json", ROOT/"v03/data/scope.json", ROOT/"v05/data/scope.json",
                 ROOT/"v05/data/inputs.json", ROOT/"v09/data/training.json", ROOT/"v09/data/loop.json"]
    baseline += [ROOT/d/"configs"/(d+".json") for d in ("v03","v05","v07","v08","v09")]
    baseline += [ROOT/"configs/v01.json", ROOT/"v02/data/official_index.json", V11/"configs/v11.json",
                 V12/"configs/v12.json", V13/"configs/v13.json", V14/"configs/v14.json", VISION/"state.json",
                 ROOT/".sim-work/receipts/v1.2.json", ROOT/".sim-work/receipts/v1.4.json",
                 PREV/"state.json", PREV/"input.jsonl", PREV/"science.json"]
    all_data = [cache_path(t, s) for t in TASKS for s in SUBSETS]
    cache = previous_images()
    images = [work/f.name for f in cache]
    prior = [p for t in TASKS for s in SEEDS for p in archived(f"{t}_{s}")+vision_files(f"{t}_{s}")]
    def old(t, s):
        k = f"{t}_{s}"
        return [V10/"data"/(k+ext) for ext in (".npz",".jsonl",".done.json")]+[
            V10/"data"/("train_"+k+".json"), ROOT/"v09/weights"/(k+"_dq.pt"),
            *[V10/"weights"/(k+"_"+key+".pt") for key in ["guided","blind"]]]
    historic = [p for t in TASKS for s in SEEDS for p in old(t,s)]

    # A completed run may retain its original, byte-identical input files
    # under a read-only archive. Only the scoring tail uses revised sources.
    from repair15 import historical_inputs
    original = historical_inputs(work, common)

    def add(name, cmd, inputs, outputs, cost=0, kind="derived", always=False):
        past = cost or name in ("pilot", "attribution", "preflight")
        bound = original if past else common
        pipeline.append(dict(name=name, cmd=[sys.executable,"-B", *map(str, cmd)],
                             inputs=list(dict.fromkeys(bound+inputs)), outputs=outputs,
                             env=env, cost=cost, kind=kind, always=always, timeout=300))

    manifest = work/"source.json"
    freeze = [work/"input.jsonl", work/"cohort.json"]
    probe = work/"probe.json"
    add("preflight", [SRC/"study15.py", "preflight", work],
        cache+baseline+all_data+historic+prior, [manifest], always=True)
    add("pilot", [SRC/"study15.py", "pilot", work],
        [manifest, *cache, *all_data, *baseline, *prior, *historic], [*images, *freeze])
    priority = work/"priority.json"
    add("attribution", [SRC/"attribution15.py",work],
        [*freeze,*baseline,*images,*prior,*all_data,*historic], [priority])
    add("initial_replay", [SRC/"study15.py", "probe", work], [priority,*freeze,*old("blocks",SEEDS[0]),
        *baseline,cache_path("blocks","new_fit")], [probe], 4, "rollout")
    trained, loops, goals = [], [], []
    for t in TASKS:
        z = [cache_path(t,s) for s in SUBSETS]
        xi = [work/f"frames_{t}_{s}.npz" for s in SUBSETS]
        for s in SEEDS:
            key = f"{t}_{s}"
            pred = work/f"goals_{key}.npz"
            results = [pred, work/f"train_{key}.json", *[work/f"{key}_{mode}.pt" for mode in MODELS]]
            add("train_"+key, [SRC/"train15.py", work, t, s],
                [probe, *freeze, *xi, *z, *baseline, *archived(key), *vision_files(key), ROOT/f"v09/weights/{key}_dq.pt"],
                results, CFG["direction_steps"]+2*CFG["control_steps"], "train")
            trained.extend(results)
            goals.append(pred)
            loop = work/f"loop_{key}.npz"
            add("loop_"+key, [SRC/"control15.py", work, t, s],
                [*freeze, *results, *baseline, *old(t,s), z[0]], [loop],
                18*CFG["closed"][t]+4, "rollout")
            loops.append(loop)
    raw = [*baseline, *prior, *all_data, *historic, *freeze, *goals, *loops]
    scored = [work/f for f in ("scored.jsonl","shards.json","training.json")]
    scored += [work/f"rows_{t}_{s}.jsonl" for t in TASKS for s in SEEDS]
    add("verify", [SRC/"study15.py","verify",work], [*raw,*trained,*images], scored)
    add("science", [SRC/"study15.py","science",work], [priority,*raw,*scored], [work/"science.json"])
    pub = work/"publish/reports/v1.5"
    add("report", [SRC/"report15.py",work], [work/"science.json", *freeze, *scored,
        *[f for f in trained if f.suffix == ".json"]], [work/"checks.json",
        pub/"V15.md",pub/"V15_tables.md",work/"V15.html"])
    return pipeline
