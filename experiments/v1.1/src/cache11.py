"""Recoverable video preprocessing only. The prospective study checks these receipts."""
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
import subprocess
from base11 import CFG, HERE, ROOT, SUBSETS, TASKS, check, digest
from runner import run, write, load

CACHE = HERE/"cache"/"front"
PREFIX = [sys.executable, "-B", str(HERE/"src/frames11.py"), str(CACHE)]


def parts(names):
    def one(tag):
        task, subset = tag.split("-", 1)
        check(task in TASKS and subset in SUBSETS, "unknown set")
        subprocess.run([*PREFIX, task, subset], check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(one, names))


def batches():
    # Interleave long fit videos and shorter held-out recordings across two workers.
    return [f"{t}-{s}" for s in SUBSETS for t in TASKS]


def targets():
    return [CACHE/("frames_"+name.replace("-", "_")+".npz") for name in batches()]


def prepare():
    script = ROOT/".sim-work/skills/workflow-recheck/scripts/ops_check.py"
    inputs = [HERE/s for s in ("src/cache11.py", "src/frames11.py", "src/base11.py",
                                "configs/v11.json", "PROTOCOL.md", "workflow.json")]
    inputs.extend([ROOT/"experiments/shared/science10.py", ROOT/"v05/data/inputs.json"])
    plan = dict(run_id="sim11_front_cache", budget=0, ops=dict(script=str(script), sha256=digest(script)))
    steps = [dict(name="single_frame", inputs=inputs, outputs=[CACHE/"probe.json"],
                  cmd=[sys.executable, "-B", str(Path(__file__).resolve()), "probe"]),
             dict(name="feature_cache", inputs=inputs+[CACHE/"probe.json"], outputs=targets(),
                  cmd=[sys.executable, "-B", str(Path(__file__).resolve()), "decode"], timeout=1200)]
    return run(ROOT, CACHE, plan, steps)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv)>1 else "start"
    if mode == "probe":
        subprocess.run([*PREFIX, "blocks", "new_fit", "--probe"], check=True)
        write(CACHE/"probe.json", {"frames":1})
    elif mode == "decode":
        parts(batches())
    else:
        check(mode == "start", "unknown cache stage")
        print(prepare()["status"])
