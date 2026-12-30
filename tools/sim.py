"""Project entry. Load only a reviewed version adapter; the goal is never a command."""
import argparse
import math
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT/"experiments/shared"
sys.path.insert(0, str(SHARED))
from acceptance import SCRIPTS, accept, read, require, run_gate, sha
from runner import BusyError, RunError, digests, run, write

BASE = ROOT/".sim-work"
LEVELS = {"offline", "independent_mujoco", "official_sim"}
SKILLS = Path(os.environ.get("SIM_SKILLS", BASE/"skills")).expanduser().resolve()
METRICS = {"command_mm", "demonstration_mm", "recovery_mm"}


def safe_folder(folder):
    require(folder.resolve() == folder and BASE in folder.parents, "private path")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return folder


def contract(plan, stages):
    for k in ("goal", "criteria", "hypotheses", "history", "baseline", "population",
              "protocol", "version", "next", "metrics"):
        require(plan.get(k), "incomplete research plan: "+k)
    require(plan["level"] in LEVELS and plan["mode"] in {"replay", "prospective"},
            "no hardware or unregistered execution levels")
    require(plan["level"] != "independent_mujoco" or METRICS <= set(plan["metrics"]),
            "separate error definitions required")
    require(isinstance(plan["hypotheses"], list) and isinstance(plan["history"], list),
            "declare named hypotheses and prior reports")
    require(plan["mode"] != "replay" or plan["budget"] == 0, "no replay training")
    names = [s["name"] for s in stages]
    required = ["preflight", "pilot", "verify", "science", "report"]
    require([n for n in names if n in required] == required and names[0] == "preflight"
            and names[-1] == "report" and stages[0].get("always"), "stage order")
    for i, s in enumerate(stages):
        require("gate" != s["name"] and "close" != s["name"], "automatic stages")
        if s.get("kind") in ("train", "rollout"):
            require(names.index("pilot") < i < names.index("verify") and s.get("cost", 0) > 0,
                    "test before any charged unit")
    if plan["version"] != "v1.0":
        require(set(plan.get("rules", {})) == set(plan["hypotheses"]), "freeze decision rules")
        for rule in plan["rules"].values():
            require(rule["groups"] and rule["direction"] in {"lt", "gt"}
                    and math.isfinite(rule["threshold"]), "decision rule")
        outputs = lambda n: {Path(x).name for x in stages[names.index(n)]["outputs"]}
        require("cohort.json" in outputs("pilot") and "science.json" in outputs("science")
                and "checks.json" in outputs("report"), "missing frozen cohort or checks")
    if plan["mode"] == "prospective":
        require(any(s.get("kind") in ("train", "rollout") for s in stages), "missing production")
        require(sum(s.get("cost", 0) for s in stages) == plan["budget"], "declare full budget")


def recap(names):
    result = []
    for name in names:
        path = ROOT/name
        require(path.resolve() == path and ROOT in path.parents and path.suffix == ".md",
                "unrecognized history")
        lines = [v.strip() for v in path.read_text(encoding="utf8").splitlines()]
        excerpts = [v for v in lines if v.startswith(("**达成", "**关键证据", "**限制", "**下一步",
                                                      "**实测", "**把下一轮"))][:4]
        result.append(dict(report=name, sha256=sha(path), excerpts=excerpts or lines[:3]))
    return result


def draft(version, goal):
    require(re.fullmatch(r"v[1-9]\d*\.\d+(?:\.\d+)?", version) and goal.strip(), "version and goal")
    files = sorted((ROOT/"reports").glob("v*/V[0-9]*.md"))
    recent = [f.relative_to(ROOT).as_posix() for f in files if re.fullmatch(r"V\d+\.md", f.name)]
    recent.sort(key=lambda s: tuple(map(int, Path(s).parent.name[1:].split("."))))
    records = []
    for path in (BASE/"runs").glob("*/decision.json"):
        if path.parent.name.startswith("qa_"):
            continue
        state = read(path.parent/"state.json")
        if state.get("status") == "PASS" and state.get("ops") and sha(path) == (
                state["completed"]["close"]["outputs"].get(str(path))):
            records.append(dict(time=state["updated"], result=read(path)))
    intake = dict(version=version, goal=goal, status="DRAFT", history=recap(recent[-3:]),
                  previous=sorted(records, key=lambda x:x["time"])[-3:],
                  questions=["可证伪的主假设及负结果处理", "配对对照、覆盖群体和数据权限",
                             "实验层级、时钟与因果约束", "固定预算和验收区间"])
    path = safe_folder(BASE/"proposals"/version)/(str(time.time_ns())+".json")
    write(path, intake)
    print(path)


def description(version):
    require(re.fullmatch(r"v[1-9]\d*\.\d+(?:\.\d+)?", version), "unknown version")
    d = ROOT/"experiments"/version
    require(d.resolve() == d and (d/"workflow.json").is_file(), "no approved version plan")
    p = read(d/"workflow.json")
    require(p["version"] == version and p["protocol"] == f"experiments/{version}/PROTOCOL.md",
            "version/protocol mismatch")
    require(re.fullmatch("[a-zA-Z0-9_-]{1,70}", p["run_id"]), "run ID")
    return d, p


def locate(version, lab):
    d, p = description(version)
    if lab:
        require(version == "v1.0" and p["mode"] == "replay" and p["budget"] == 0
                and re.fullmatch(r"qa_[a-z0-9_-]{1,36}", lab), "QA only on zero-cost V1.0")
        p["run_id"] = lab
    return d, p, BASE/"runs"/p["run_id"]


def versions():
    from importlib.metadata import version
    return {n: version(n) for n in ("torch", "numpy", "scipy", "markdown-it-py")}


def build(version, lab):
    d, p, work = locate(version, lab)
    safe_folder(work)
    require(not sys.flags.optimize and sys.version_info >= (3, 11), "unoptimized Python 3.11+")
    require(shutil.disk_usage(work).free > (1 << 30), "insufficient staging disk")
    files = [d/"workflow.json", d/"flow.py", ROOT/p["protocol"], ROOT/"tools/sim.py",
             SHARED/"runner.py", SHARED/"acceptance.py", ROOT/"tools/sim.sh"]
    for name in p["history"]:
        path = ROOT/name
        require(path.resolve() == path and ROOT in path.parents and path.suffix == ".md",
                "unrecognized history")
        files.append(path)
    p["review"] = recap(p["history"])
    files.extend(SKILLS/v for v in SCRIPTS.values())
    p.update(software=versions(), implementation=digests(files),
             ops=dict(script=str(SKILLS/SCRIPTS["ops"]), sha256=sha(SKILLS/SCRIPTS["ops"])))
    spec = importlib.util.spec_from_file_location("sim_adapter", d/"flow.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    stages = module.stages(work)
    contract(p, stages)
    # Close the chain even when a new version supplies only its own scientific kernels.
    proof = work/"acceptance.json"
    stats = work/"science.json"
    gate_inputs = [stats, *stages[-1]["outputs"], SHARED/"acceptance.py", *files]
    if version == "v1.0":
        gate_inputs.extend([work/"repairs.json", work/"snapshot.json",
                            work/"replay/reports/v1.0/V10.md"])
    else:
        gate_inputs.extend([work/"cohort.json", *next(s for s in stages
                                                    if s["name"] == "verify")["outputs"]])
    for name, inputs, outputs in [
        ("gate", gate_inputs, [proof]),
        ("close", [proof, stats, *files], [work/"decision.json", work/"handoff.md"]),
    ]:
        stages.append(dict(name=name, cmd=[sys.executable, "-B", str(ROOT/"tools/sim.py"),
                                          version, "--worker", name, *(["--lab", lab] if lab else [])],
                           inputs=inputs, outputs=outputs, always=True))
    return work, p, stages


def gate(work, p):
    # The supervisor archives changed inputs/outputs before launch. Check all
    # indirect evidence files too; a missing receipt invalidates this stage only.
    existing = work/"acceptance.json"
    if existing.is_file():
        old = read(existing)
        try:
            if old["evidence_files"] == digests(old["evidence_files"]):
                return
        except (RunError, OSError):
            pass
        existing.rename(work/("invalidated-gate-"+str(time.time_ns())+".json"))
    out = safe_folder(work/"evidence"/str(time.time_ns()))
    if p["version"] == "v1.0":
        proof = accept(work/"replay", out, SKILLS)
        require((proof["training_heads"], proof["shards"], proof["branches"]) == (42, 21, 38808),
                "incomplete replay gate")
    else:
        # Only data and validation rules, never commands. Expected IDs must come
        # from the frozen pilot contract, before the first charged unit.
        spec = read(work/"checks.json")
        frozen = read(work/"cohort.json")
        exp = spec["experiment"]
        require(exp["run_id"] == p["run_id"] and spec == frozen, "changed assessment")
        stages = read(work/"state.json")["completed"]
        checked = stages["verify"]["outputs"]
        science = read(work/"science.json")
        require(exp["results"] in checked and exp["shards"] in checked and
                science["score_sha256"] == checked[exp["results"]] and
                exp["input"] in stages["pilot"]["outputs"] and
                exp["input_sha256"] == stages["pilot"]["outputs"][exp["input"]], "unverified inputs")
        for rule in spec["documents"].values():
            f = Path(rule["file"])
            require(f.resolve() == f and f.is_relative_to(work/"publish"/"reports"/p["version"])
                    and str(f) in stages["report"]["outputs"], "untracked report")
        evidence = run_gate(SKILLS, out, exp, spec["documents"])
        proof = dict(status=evidence["status"], gate_sha256=sha(out/"gate-evidence.json"),
                     reports={k: sha(Path(v["file"])) for k, v in spec["documents"].items()})
    require(proof["status"] == "PASS", "failed skills")
    proof["directory"] = out.name
    proof["evidence_files"] = digests(sorted(out.iterdir()))
    write(work/"acceptance.json", proof)


def close(work, p):
    proof = read(work/"acceptance.json")
    doc = read(work/"science.json")
    require(proof["status"] == "PASS" and
            digests(proof["evidence_files"]) == proof["evidence_files"], "missing evidence")
    require(doc["level"] == p["level"] and set(doc["metrics"]) == set(p["metrics"]),
            "assessment level or metric mismatch")
    decisions = doc["decisions"]
    require(set(decisions) == set(p["hypotheses"]) and all(type(x) is bool for x in decisions.values()),
            "explicit hypothesis results required")
    issues = []
    if p["version"] == "v1.0":
        from importlib import import_module
        sys.path.insert(0, str(ROOT/"experiments/v1.0"))
        target = work/"replay"
        require(import_module("flow").inventory(target) == read(work/"snapshot.json"), "raw change")
        for f, h in p["expected"].items():
            require(sha(target/f) == h, "derived change")
        for name in decisions:
            require(decisions[name] == all(v[name]["ci_mm"][1] < 0 for v in doc["tasks"].values()),
                    "wrong decision")
        for v in read(work/"repairs.json"):
            require(sha(target/v["path"]) == v["expected"], "failed repair")
            issues.append(v["code"]+" / "+v["action"])
    else:
        for name, rule in p["rules"].items():
            values = doc["statistics"][name]
            require(set(values) == set(rule["groups"]) and
                    all(math.isfinite(v) for v in values.values()), "statistical evidence")
            limit = rule["threshold"]
            supported = all((v < limit if rule["direction"] == "lt" else v > limit)
                            for v in values.values())
            require(decisions[name] == supported, "decision differs from frozen criterion")
    result = dict(run_id=p["run_id"], level=p["level"], metrics=p["metrics"], decisions=decisions,
                  evidence=proof["gate_sha256"], next_step=p["next"], resolved=issues,
                  plan_sha256=sha(work/"plan.json"), science_sha256=sha(work/"science.json"))
    prior = [f"  * {name} · {sha(ROOT/name)}" for name in p["history"]]
    notes = ["# "+p["run_id"], "", p["goal"], p["criteria"], "前序证据", *prior,
             "", "## 验收与假设", p["level"]+" / "+", ".join(p["metrics"])]
    notes += ["- "+k+(" 获得支持" if v else " 未获支持，保留结果并结束该假设的执行") for k,v in decisions.items()]
    notes += ["", "## 故障及修复", *issues, "", "## 下一步", p["next"],
              "", "预算与中断见 state.json 和 events.jsonl。以最终进度回执为准，禁止由误差推算真机成功率。"]
    write(work/"decision.json", result)
    tmp = work/("note-"+str(time.time_ns()))
    tmp.write_text("\n".join(notes)+"\n", encoding="utf8")
    tmp.replace(work/"handoff.md")



def status(work):
    if not (work/"state.json").is_file():
        return dict(status="NOT_STARTED")
    s = read(work/"state.json")
    result = {k: s.get(k) for k in ("run_id", "status", "stage", "reason", "spent",
                                     "remaining", "total", "updated", "version")}
    result["accepted"] = len(s["completed"])
    if s.get("status") == "RUNNING" and (work/"heartbeat.json").exists():
        result["heartbeat"] = read(work/"heartbeat.json")
        from runner import alive
        result["live_supervisor"] = alive(s["supervisor"])
    if s.get("status") == "PASS":
        require(s.get("ops") and read(work/"ops.json")["status"] == "PASS", "final evidence")
        def intact(items):
            require(digests(items) == items, "changed evidence: resume required")
        intact(read(work/"ops.json")["sha256"])
        intact(s["external"])
        intact(read(work/"acceptance.json")["evidence_files"])
        if read(work/"plan.json")["plan"]["version"] == "v1.0":
            intact({str(work/"replay"/path): h for path, h in read(work/"snapshot.json").items()})
        for item in s["completed"].values():
            require(digests(item["outputs"]) == item["outputs"], "changed outputs: resume required")
        result.update(read(work/"decision.json"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--lab", help="V1.0 replay only, isolated qa_ prefix")
    parser.add_argument("--goal", help="prepare a research brief only")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--worker", choices=["gate", "close"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.goal:
        require(not (args.status or args.lab or args.worker), "goal intake is separate")
        return draft(args.version, args.goal)
    _, plan, work = locate(args.version, args.lab)
    if args.worker:
        require(work.resolve() == work and read(work/"state.json")["pending"]["name"] == args.worker,
                "not a scheduled worker")
        return (gate if args.worker == "gate" else close)(work, plan)
    if not args.status:
        work, plan, stages = build(args.version, args.lab)
        print("Sim", plan["run_id"], str(work), flush=True)
        run(ROOT, work, plan, stages)
        if not args.lab:
            from evidence import export
            export(args.version)
    print(json.dumps(status(work), ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except BusyError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(75)
    except (RunError, ValueError, OSError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
