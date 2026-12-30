"""Frozen Sim V1.0 replay adapter. No training or controller rollouts."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import unittest

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SHARED = PROJECT/"experiments/shared"
sys.path.insert(0, str(SHARED))
from acceptance import read, require, sha
from runner import write

EX, RP = Path("experiments/v1.0"), Path("reports/v1.0")
DATA = EX/"data"
UP = ("v09", "v08", "v07", "v05", "v04", "v03", "v02", ".")
PLAN = read(HERE/"workflow.json")


def inventory(root):
    # No globbing the dataset. Only the closed experiment and the preceding report.
    files = [EX/"configs/v10.json", EX/"PROTOCOL.md", EX/"README.md", RP/"V10.md",
             Path("v09/reports/Sim_V0.9.md")]
    for folder, pattern in (("src", "*.py"), ("tests", "*.py"), ("data", "*.json*"),
                            ("weights", "*.pt"), ("data", "*.npz")):
        files.extend(p.relative_to(root) for p in (root/EX/folder).glob(pattern)
                     if p.relative_to(root).as_posix() not in PLAN["expected"])
    require(len(files) == len(set(files)) == 145, "unexpected V1.0 source inventory")
    result = {}
    for name in files:
        p = root/name
        require(p.resolve() == p and p.is_file(), "linked or absent source")
        result[name.as_posix()] = sha(p)
    h = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    require(h == PLAN["snapshot"], "V1.0 snapshot differs from sealed inputs")
    return result


def reason(p):
    if not p.exists():
        return "missing"
    if p.suffix == ".jsonl":
        try:
            ids = [json.loads(row)["id"] for row in p.read_bytes().splitlines()]
            return "duplicate" if len(ids) != len(set(ids)) else "digest"
        except (KeyError, ValueError, TypeError):
            return "malformed"
    if p.name == "V10.md":
        return "report_drift"
    return "digest"


def restore(root, name, target, expected):
    # Always a separate file. No in-place writes, hard links or mutation of source.
    require(target.resolve() == target and root in target.parents, "unsafe copy")
    target.parent.mkdir(exist_ok=True, parents=True)
    temp = target.with_name(f".copy-{time.time_ns()}")
    shutil.copyfile(PROJECT/name, temp)
    require(sha(temp) == expected, "changed during copy")
    temp.chmod(0o400)
    os.replace(temp, target)


def stage_inputs(work):
    source = inventory(PROJECT)
    h = hashlib.sha256()
    paths = sorted(p.relative_to(PROJECT).as_posix() for d in UP
                   for p in (PROJECT/d/"src").rglob("*.py"))
    for name in paths:
        require((PROJECT/name).resolve() == PROJECT/name, "linked upstream code")
        h.update(f"{sha(PROJECT/name)}  {name}\n".encode())
    require(h.hexdigest() == PLAN["upstream_python"], "upstream code drift")
    for f, expected in read(HERE/"configs/v10.json")["frozen"].items():
        require(sha(PROJECT/f) == expected, "upstream dependency "+f)
    # Verify actual upstream feature caches and all D files before cache reuse.
    info = read(PROJECT/"v05/data/inputs.json")
    from science10 import population
    population(PROJECT, info)
    old = read(PROJECT/"v09/data/training.json")
    for t in ("blocks", "fruit", "buttons"):
        for tag in (t+"_real_check", t+"_new_fit"):
            require(sha(PROJECT/"v05/cache"/(tag+".npz")) == info["sets"][tag]["sha256"], tag)
        for seed in range(261270, 261277):
            key = f"{t}_{seed}_dq"
            require(sha(PROJECT/"v09/weights"/(key+".pt")) == old["models"][key]["file"], key)
    root = work/"replay"
    prior = (work/"initialized.json").exists()
    incidents = work/"incidents"
    incidents.mkdir(exist_ok=True)
    for name, expected in source.items():
        target = root/name
        require(target.resolve() == target, "linked candidate")
        if target.is_file() and sha(target) == expected:
            continue
        if prior or target.exists():
            folder = incidents/str(time.time_ns())
            folder.mkdir()
            issue = dict(path=name, action="restore_authenticated_copy", code=reason(target),
                         expected=expected, actual=sha(target) if target.is_file() else None)
            write(folder/"blocked.json", issue)
            if target.exists():
                target.rename(folder/target.name)
            restore(root, name, target, expected)
            write(folder/"replayed.json", dict(sha256=sha(target)))
        else:
            restore(root, name, target, expected)
    require(inventory(root) == source, "copied snapshot")
    if not prior:
        write(work/"initialized.json", {"manifest": PLAN["snapshot"]})
    # Derived files are rebuilt by the original verifier/renderer, never copied.
    for name, expected in PLAN["expected"].items():
        path = root/name
        require(path.resolve() == path, "linked derivative")
        phase = "verify" if name.startswith("experiments/") else "report"
        committed = (work/"state.json").is_file() and phase in read(work/"state.json")["completed"]
        if committed and (not path.is_file() or sha(path) != expected):
            fault = dict(path=name, code=reason(path), action="rebuild_from_traces"
                         if name.startswith("experiments/") else "render_again",
                         actual=sha(path) if path.is_file() else None, expected=expected)
            folder = incidents/str(time.time_ns())
            folder.mkdir()
            write(folder/"blocked.json", fault)
    write(work/"snapshot.json", source)
    write(work/"repairs.json", [read(f) for f in sorted(incidents.glob("*/blocked.json"))])


def stages(work):
    root = work/"replay"
    data = root/DATA
    scored, summary = data/"scored.jsonl", data/"summary.json"
    appendix, html = root/RP/"V10_tables.md", root/RP/"V10.html"
    snapshot, repairs = work/"snapshot.json", work/"repairs.json"
    pilot, stats = work/"pilot.json", work/"science.json"

    def step(name, inputs, outputs, always=False):
        expected = {str(root/k): v for k, v in PLAN["expected"].items() if root/k in outputs}
        return dict(name=name, inputs=[HERE/"flow.py", *inputs], outputs=outputs, always=always,
                    cmd=[sys.executable, "-B", str(HERE/"flow.py"), name, str(work)],
                    expected=expected, timeout=240)
    return [
        step("preflight", [HERE/"workflow.json", HERE/"run10.sh", SHARED/"science10.py"], [snapshot, repairs], True),
        step("pilot", [snapshot], [pilot]),
        step("verify", [snapshot, pilot], [scored, summary]),
        step("science", [SHARED/"science10.py", snapshot, repairs, summary, scored], [stats]),
        step("report", [summary, scored, stats, root/RP/"V10.md"], [appendix, html]),
    ]


def setup(root):
    # Keep the V1.0 modules and data in the isolated working tree. Only upstream
    # reads resolve to the original project. No links and no changed V1.0 code.
    sys.path[:0] = [str(root/EX/"src")] + [str(PROJECT/d/"src") for d in UP]
    import base10
    require(base10.DATA == root/DATA and base10.WEIGHTS == root/EX/"weights", "output isolation")
    base10.TOP = PROJECT


def execute(name, work):
    root = work/"replay"
    if name == "preflight":
        stage_inputs(work)
        return
    require(inventory(root) == read(work/"snapshot.json"), "recheck input")
    if name == "science":
        import science10
        result = science10.audit(root, PROJECT)
        result["decisions"] = {k: result[k+"_supported"] for k in PLAN["hypotheses"]}
        result["metrics"] = PLAN["metrics"]
        result["level"] = result["domain"]
        write(work/"science.json", result)
        return
    setup(root)
    if name == "pilot":
        import freeze10
        freeze10.main()
        suite = unittest.defaultTestLoader.discover(str(root/EX/"tests"), pattern="test_*.py")
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        require(res.wasSuccessful() and res.testsRun == 8, "clock and isolation probes")
        def rows(file):
            with (root/DATA/file).open("rb") as f:
                return [json.loads(line) for line in f]
        trial = rows("pilot.jsonl")
        require(len(trial) == 18, "pilot length")
        for a, b in zip(trial, rows("blocks_261270.jsonl")[:18], strict=True):
            for v in (a, b):
                del v["timer"]
            require(a == b, "pilot and production disagreement")
        write(work/"pilot.json", dict(tests=res.testsRun, pilot=len(trial), added_to_score=0))
    elif name == "verify":
        import verify10
        verify10.main([])
    elif name == "report":
        import report10
        report10.DIR = root/RP
        z = report10.inspect()
        detail = report10.tables(z)
        page = report10.render(z, detail)
        for filename, body in (("V10_tables.md", detail), ("V10.html", page)):
            report10.publish(root/RP/filename, body)
            require((root/RP/filename).read_text(encoding="utf8") == body, filename)
    else:
        raise ValueError(name)


if __name__ == "__main__":
    execute(sys.argv[1], Path(sys.argv[2]).resolve())
