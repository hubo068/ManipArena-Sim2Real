"""Destructive cases are confined to a brand-new, zero-budget replay copy."""
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from acceptance import read, require, sha
from runner import exclusive, write

PROJECT = Path(__file__).resolve().parents[2]
BASE = PROJECT/".sim-work"
NORMAL = ["bash", "run.sh", "sim", "v1.0"]
AUTO = ["bash", "experiments/v1.0/run10.sh", "auto"]


def wait_for(f, duration=300):
    end = time.monotonic()+duration
    while time.monotonic() < end:
        if f():
            return
        time.sleep(.1)
    raise TimeoutError("expected state transition")


def evidence(work):
    proof = read(work/"acceptance.json")
    gate = read(work/"evidence"/proof["directory"]/"gate-evidence.json")
    require(proof["branches"] == 38808 and proof["training_heads"] == 42 and
            gate["status"] == read(work/"ops.json")["status"] == "PASS", "chain")
    return {"checkers": proof["checkers_sha256"], "plan": gate["plan_sha256"],
            "charts": proof["figures"], "reports": proof["reports"],
            "criteria": {k: v["config_sha256"] for k, v in gate["results"].items()},
            "tracking": read(work/"decision.json")["decisions"]["tracking"],
            "science": sha(work/"science.json"), "policy": sha(work/"plan.json")}


def regression(tag):
    require(re.fullmatch("qa_[a-z0-9_-]{1,36}", tag), "invalid test ID")
    work = BASE/"runs"/tag
    archive = BASE/"faults"/tag
    require(archive.resolve() == archive and work.resolve() == work
            and not work.exists() and not archive.exists(), "fresh authorized QA paths only")
    archive.mkdir(parents=True)
    out = {"tests": [], "run_id": tag}
    def record(label, **results):
        out["tests"].append(dict(case=label, **results))
        write(archive/"regression.json", out)
        print(label, results, flush=True)

    def invoke(label, cmd=AUTO, expected=0, flags=()):
        with (archive/(label+".log")).open("xb") as log:
            rc = subprocess.call([*cmd, "--lab", tag, *flags], cwd=PROJECT,
                                 stdout=log, stderr=subprocess.STDOUT)
        require(rc == expected, f"{label} returned {rc}, expected {expected}")
        return rc

    state = work/"state.json"
    def phase():
        if not state.exists():
            return None
        item = read(state)
        require(item.get("status") != "BLOCKED", str(item.get("reason")))
        return item

    # Only disconnect the disposable CLI started here. The worker has its own session.
    with (archive/"frontend.log").open("xb") as log:
        front = subprocess.Popen([*NORMAL, "--lab", tag], cwd=PROJECT, stdout=log, stderr=log)
        wait_for(lambda: state.exists() and phase().get("stage") == "verify"
                 and (phase().get("pending") or {}).get("pid"))
        attempt = phase()["pending"]["attempt"]
        require(front.poll() is None and front.pid != phase()["supervisor"], "own frontend")
        front.terminate()
        rc = front.wait(timeout=15)
        require(rc != 0, "frontend was not disconnected")
    invoke("reopened", flags=["--status"])
    invoke("concurrent", expected=75)
    wait_for(lambda: phase()["status"] == "PASS")
    original = evidence(work)
    require(not original["tracking"] and read(work/"decision.json")["decisions"]["recovery"],
            "negative result lost")
    invoke("again")
    require(phase()["completed"]["verify"]["attempt"] == attempt and evidence(work) == original,
            "unexpected repeated verification")
    record("disconnect_and_duplicate", client_exit=rc, concurrent_exit=75, adopted_attempt=attempt)
    record("negative_hypothesis", retained=True, budget_spent=phase()["spent"])
    src = work/"replay"
    d = src/"experiments/v1.0/data"
    cases = [
        ("missing_shard", d/"blocks_261270.jsonl", "missing"),
        ("duplicate_row", d/"fruit_261271.jsonl", "duplicate"),
        ("changed_bytes", d/"buttons_261272.jsonl", "digest"),
        ("broken_summary", d/"summary.json", "digest"),
        ("wrong_report", src/"reports/v1.0/V10.md", "report_drift"),
    ]
    for label, path, code in cases:
        require(path.resolve() == path and src in path.parents and path.stat().st_nlink == 1,
                "unsafe test target")
        old = path.read_bytes()
        before = sha(path)
        prior = phase()["completed"]["verify"]["attempt"]
        with exclusive(work/".runner/owner.lock"):
            if label == "missing_shard":
                path.rename(archive/"withheld.jsonl")
            else:
                altered = {"duplicate_row": lambda: old+old.splitlines(True)[0],
                           "changed_bytes": lambda: old.replace(b'"mean":', b'"mean":1', 1),
                           "broken_summary": lambda: old[:67],
                           "wrong_report": lambda: old.replace(b"37.639", b"31.639", 1)}[label]()
                require(altered != old, label)
                temp = archive/(label+".injection")
                temp.write_bytes(altered)
                temp.replace(path)
        bad = sha(path) if path.exists() else None
        invoke(label+"-block", expected=1, flags=["--status"])
        invoke(label+"-repair")
        issues = read(work/"repairs.json")
        fault = issues[-1]
        require(fault["code"] == code and fault["actual"] == bad and fault["expected"] == before,
                "wrong cause")
        require(sha(path) == before and evidence(work) == original and phase()["spent"] == 0,
                "changed acceptance, result or budget")
        rebuilt = phase()["completed"]["verify"]["attempt"] != prior
        require(rebuilt == (label == "broken_summary"), "wrong invalidation")
        record(label, detected=code, action=fault["action"], injected_sha256=bad, original=before,
               rechecked=sha(path), same_criteria=True, rebuilt_summary=rebuilt, status="PASS")
    invoke("final", NORMAL, flags=["--status"])
    out.update(status="PASS", frozen=original, final=read(work/"decision.json"),
               charged=phase()["charged"], version=phase()["version"])
    write(archive/"regression.json", out)


if __name__ == "__main__":
    regression(sys.argv[1])
