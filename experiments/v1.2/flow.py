"""Adapter for the shared supervisor. Every charge is task/seed specific."""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE/"src"
SHARED = ROOT/"experiments/shared"
V11 = ROOT/"experiments/v1.1"
V10 = ROOT/"experiments/v1.0"
LIBS = [SRC, SHARED, V11/"src", V10/"src", *(ROOT/d/"src" for d in
        ("v09","v08","v07","v05","v04","v03","v02","."))]
sys.path[:0] = list(map(str, LIBS))
from base12 import CFG, TASKS, SUBSETS, SEEDS, check, cache_path, SOURCES, CONTROLLERS, PREV
from cache12 import CACHE, targets, prepare
from runner import write


def stages(work):
    env = dict(PYTHONPATH=os.pathsep.join([*map(str, LIBS), os.getenv("MUJOCO_LIB_DIR", "")]))
    if not (CACHE/"state.json").is_file() or json.loads((CACHE/"state.json").read_bytes()).get(
            "status") != "PASS":
        # Cold installs enter through the same recoverable camera preparation.
        original = os.environ.get("PYTHONPATH")
        try:
            os.environ.update(env)
            prepare()
        finally:
            if original is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = original
    pipeline = []
    version = [HERE/f for f in ("flow.py","workflow.json","PROTOCOL.md","configs/v12.json")]
    common = [*version, *sorted(SRC.glob("*.py")), *sorted((HERE/"tests").glob("test_*.py"))]
    baseline = [p for d in LIBS[2:] for p in sorted(d.glob("*.py"))]
    baseline += [SHARED/"science10.py", V10/"PROTOCOL.md", V10/"configs/v10.json",
                 *[V10/"data"/f for f in ("expected.json","input.jsonl","frozen.json","summary.json")],
                 ROOT/"v03/data/geometry.json", ROOT/"v03/data/scope.json", ROOT/"v05/data/scope.json",
                 ROOT/"v05/data/inputs.json", ROOT/"v09/data/training.json", ROOT/"v09/data/loop.json"]
    baseline += [ROOT/d/"configs"/(d+".json") for d in ("v03","v05","v07","v08","v09")]
    baseline += [ROOT/"configs/v01.json", ROOT/"v02/data/official_index.json", V11/"configs/v11.json",
                 ROOT/".sim-work/receipts/v1.1.json", PREV/"input.jsonl", PREV/"science.json"]
    all_data = [cache_path(t, s) for t in TASKS for s in SUBSETS]
    cache = [*targets(), *[PREV/f.name for f in targets()], CACHE/"plan.json", CACHE/"state.json", CACHE/"ops.json"]
    images = [work/f.name for f in targets()]
    def old(t, s):
        k = f"{t}_{s}"
        return [V10/"data"/(k+ext) for ext in (".npz",".jsonl",".done.json")]+[
            V10/"data"/("train_"+k+".json"), ROOT/"v09/weights"/(k+"_dq.pt"),
            *[V10/"weights"/(k+"_"+key+".pt") for key in ["guided","blind"]]]
    historic = [p for t in TASKS for s in SEEDS for p in old(t,s)]

    def add(name, cmd, inputs, outputs, cost=0, kind="derived", always=False):
        pipeline.append(dict(name=name, cmd=[sys.executable,"-B", *map(str, cmd)],
                             inputs=list(dict.fromkeys(common+inputs)), outputs=outputs,
                             env=env, cost=cost, kind=kind, always=always, timeout=300))

    manifest = work/"source.json"
    freeze = [work/"input.jsonl", work/"cohort.json"]
    probe = work/"probe.json"
    add("preflight", [SRC/"study12.py", "preflight", work],
        cache+baseline+all_data+historic, [manifest], always=True)
    add("pilot", [SRC/"study12.py", "pilot", work],
        [manifest, *cache, *all_data, *baseline], [*images, *freeze])
    add("initial_replay", [SRC/"study12.py", "probe", work], [*freeze,*old("blocks",SEEDS[0]),
        *baseline,cache_path("blocks","new_fit")], [probe], 4, "rollout")
    trained, loops, goals = [], [], []
    for t in TASKS:
        z = [cache_path(t,s) for s in SUBSETS]
        xi = [work/f"frames_{t}_{s}.npz" for s in SUBSETS]
        for s in SEEDS:
            key = f"{t}_{s}"
            pred = work/f"goals_{key}.npz"
            results = [pred, work/f"train_{key}.json", *[work/f"{key}_{mode}.pt" for mode in SOURCES+CONTROLLERS[1:]]]
            add("train_"+key, [SRC/"train12.py", work, t, s],
                [probe, *freeze, *xi, *z, *baseline, ROOT/f"v09/weights/{key}_dq.pt"],
                results, 3*CFG["goal_steps"]+2*CFG["control_steps"], "train")
            trained.extend(results)
            goals.append(pred)
            loop = work/f"loop_{key}.npz"
            add("loop_"+key, [SRC/"control12.py", work, t, s],
                [*freeze, *results, *baseline, *old(t,s), z[0]], [loop],
                18*CFG["closed"][t]+4, "rollout")
            loops.append(loop)
    raw = [*baseline, *all_data, *historic, *freeze, *goals, *loops]
    scored = [work/f for f in ("scored.jsonl","shards.json","training.json")]
    scored += [work/f"rows_{t}_{s}.jsonl" for t in TASKS for s in SEEDS]
    add("verify", [SRC/"study12.py","verify",work], [*raw,*trained,*images], scored)
    add("science", [SRC/"study12.py","science",work], [*raw,*scored], [work/"science.json"])
    pub = work/"publish/reports/v1.2"
    add("report", [SRC/"report12.py",work], [work/"science.json", *freeze, *scored,
        *[f for f in trained if f.suffix == ".json"]], [work/"checks.json",
        pub/"V12.md",pub/"V12_tables.md",work/"V12.html"])
    return pipeline
