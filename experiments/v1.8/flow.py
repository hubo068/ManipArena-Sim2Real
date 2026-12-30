"""Adapter for the shared supervisor. Every charge is task/seed specific."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE/"src"
SHARED = ROOT/"experiments/shared"
V17 = ROOT/"experiments/v1.7"
V16 = ROOT/"experiments/v1.6"
V15 = ROOT/"experiments/v1.5"
V14 = ROOT/"experiments/v1.4"
V13 = ROOT/"experiments/v1.3"
V12 = ROOT/"experiments/v1.2"
V11 = ROOT/"experiments/v1.1"
V10 = ROOT/"experiments/v1.0"
LIBS = [SRC, SHARED, V17/"src", V16/"src", V15/"src", V14/"src", V13/"src", V12/"src", V11/"src", V10/"src", *(ROOT/d/"src" for d in
        ("v09","v08","v07","v05","v04","v03","v02","."))]
sys.path[:0] = list(map(str, LIBS))
from base18 import (CFG, TASKS, SUBSETS, SEEDS, cache_path, MODELS, images as previous_images,
                    archived, PREV, KINE, PIXELS, VISION, vision_files)


def prospective(work):
    env = dict(PYTHONPATH=os.pathsep.join([*map(str, LIBS), os.getenv("MUJOCO_LIB_DIR", "")]))
    pipeline = []
    version = [HERE/f for f in ("flow.py","workflow.json","PROTOCOL.md","configs/v18.json")]
    common = [*version, *sorted(SRC.glob("*.py")), *sorted((HERE/"tests").glob("test_*.py"))]
    baseline = [p for d in LIBS[2:] for p in sorted(d.glob("*.py"))]
    baseline += [V16/"tests/test_control16.py", SHARED/"science10.py", V10/"PROTOCOL.md", V10/"configs/v10.json",
                 *[V10/"data"/f for f in ("expected.json","input.jsonl","frozen.json","summary.json")],
                 ROOT/"v03/data/geometry.json", ROOT/"v03/data/scope.json", ROOT/"v05/data/scope.json",
                 ROOT/"v05/data/inputs.json", ROOT/"v09/data/training.json", ROOT/"v09/data/loop.json"]
    baseline += [ROOT/d/"configs"/(d+".json") for d in ("v03","v05","v07","v08","v09")]
    baseline += [ROOT/"configs/v01.json", ROOT/"v02/data/official_index.json", V11/"configs/v11.json",
                 V12/"configs/v12.json", V13/"configs/v13.json", V14/"configs/v14.json", V15/"configs/v15.json", V16/"configs/v16.json", V17/"configs/v17.json", KINE/"state.json", VISION/"state.json",
                 ROOT/".sim-work/receipts/v1.2.json", ROOT/".sim-work/receipts/v1.7.json",
                 PREV/"state.json", PREV/"input.jsonl", PREV/"science.json"]
    all_data = [cache_path(t, s) for t in TASKS for s in SUBSETS]
    cache = previous_images()
    panels = [PIXELS/f"{dom}_{i}.npz" for dom in ("sim","real") for i in range(32)]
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
    freeze = [work/"input.jsonl", work/"cohort.json"]
    probe = work/"probe.json"
    add("preflight", [SRC/"study18.py", "preflight", work],
        panels+cache+baseline+all_data+historic+prior+past_loops, [manifest], always=True)
    add("pilot", [SRC/"study18.py", "pilot", work],
        [manifest, *cache, *all_data, *baseline, *prior, *historic], [*images, *freeze])
    priority = work/"priority.json"
    add("attribution", [SRC/"attribution18.py",work],
        [*panels,*freeze,*baseline,*images,*prior,*all_data,*historic], [priority,work/"fruit.npz"])
    add("initial_replay", [SRC/"study18.py", "probe", work], [priority,*freeze,*old("blocks",SEEDS[0]),
        *baseline,cache_path("blocks","new_fit")], [probe], 4, "rollout")
    trained, loops, goals = [], [], []
    for t in TASKS:
        z = [cache_path(t,s) for s in SUBSETS]
        xi = [work/f"frames_{t}_{s}.npz" for s in SUBSETS]
        for s in SEEDS:
            key = f"{t}_{s}"
            pred = work/f"goals_{key}.npz"
            results = [pred, work/f"train_{key}.json", *[work/f"{key}_{mode}.pt" for mode in MODELS]]
            add("train_"+key, [SRC/"train18.py", work, t, s],
                [probe, *freeze, *xi, *z, *baseline, *archived(key), *frozen_k(key), *vision_files(key), ROOT/f"v09/weights/{key}_dq.pt"],
                results, CFG["direction_steps"]+4*CFG["control_steps"], "train")
            trained.extend(results)
            goals.append(pred)
            loop = work/f"loop_{key}.npz"
            add("loop_"+key, [SRC/"control18.py", work, t, s],
                [*freeze, *results, *baseline, *old(t,s), PREV/loop.name, *archived(key), *frozen_k(key), z[0]], [loop],
                32*CFG["closed"][t]+4, "rollout")
            loops.append(loop)
    raw = [*past_loops, *baseline, *prior, *all_data, *historic, *freeze, *goals, *loops]
    scored = [work/f for f in ("scored.jsonl","shards.json","training.json")]
    scored += [work/f"rows_{t}_{s}.jsonl" for t in TASKS for s in SEEDS]
    add("verify", [SRC/"study18.py","verify",work], [priority,work/"fruit.npz",*panels,*raw,*trained,*images], scored)
    add("science", [SRC/"study18.py","science",work], [priority,*raw,*scored], [work/"science.json"])
    pub = work/"publish/reports/v1.8"
    add("report", [SRC/"report18.py",work], [work/"science.json", *freeze, *scored,
        *[f for f in trained if f.suffix == ".json"]], [work/"checks.json",
        pub/"V18.md",pub/"V18_tables.md",work/"V18.html"])
    return pipeline


def stages(work):
    """Separate, zero-budget replay. Never expose the charged commands to the runner."""
    source = ROOT/".sim-work/runs/sim18_semantic_01"
    pipeline = prospective(work)
    pre, pilot = pipeline[:2]
    outputs = [p for step in pipeline[:-3] for p in step["outputs"]]
    originals = [source/p.name for p in outputs]
    evidence = [source/x for x in ("state.json", "plan.json", "events.jsonl")]
    evidence += [ROOT/".sim-work/staging/frozen18.tar.gz", *originals]
    for item in (pre, pilot):
        item["cmd"][2] = str(SRC/"repair18.py")
        item["inputs"] = list(dict.fromkeys(item["inputs"] + evidence))
    pre["outputs"].append(work/"provenance.json")
    pilot["inputs"].append(work/"provenance.json")
    pilot["outputs"].extend(p for stage in pipeline[2:-3] for p in stage["outputs"])
    report = pipeline[-1]
    report["cmd"][2:] = [str(SRC/"repair18.py"), "report", str(work)]
    report["inputs"] = list(dict.fromkeys(report["inputs"] + pipeline[-3]["inputs"]))
    return [pre, pilot, *pipeline[-3:]]
