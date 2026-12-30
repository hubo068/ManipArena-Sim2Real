"""Export a small private receipt from a completed run. Never export raw rows."""
from pathlib import Path
import sys

from sim import ROOT, SKILLS, build, read, require, sha, status, write
from runner import digests, normalize, exclusive


def export(version):
    work, plan, stages = build(version, None)
    with exclusive(work/".runner/owner.lock"):
        state = read(work/"state.json")
        result = status(work)
        require(result["status"] == "PASS" and result["accepted"] == len(stages), "unfinished")
        require(read(work/"plan.json") == normalize(ROOT, work, plan, stages), "deployment drift")
        require(digests(state["external"]) == state["external"], "external change")
        proof = read(work/"acceptance.json")
        evidence = work/"evidence"/proof["directory"]/"gate-evidence.json"
        require(sha(evidence) == proof["gate_sha256"], "wrong gate receipt")
        gate = read(evidence)
        experiment = gate["results"]["branches"]["evidence"]["experiment"]
        require(gate["status"] == "PASS" and experiment["shard_comparison"]
                and experiment["planned"] == experiment["valid"] > 0 and
                not (experiment["invalid"] or experiment["missing"] or experiment["unresolved_ids"]),
                "incomplete branch comparison")
        inputs = {Path(k): h for k, h in state["external"].items()}
        files = {}
        if version == "v1.0":
            files.update({k: v for k, v in read(work/"snapshot.json").items()
                          if k.endswith((".py", ".md", "/v10.json"))})
            files["reports/v1.0/V10_tables.md"] = proof["reports"]["V10_tables.md"]
        else:
            for title, d in read(work/"checks.json")["documents"].items():
                f = Path(d["file"]).resolve()
                require(f.is_relative_to(work/"publish"/"reports"/version), "report location")
                require(sha(f) == proof["reports"][title], "report changed after gate")
                files[f.relative_to(work/"publish").as_posix()] = proof["reports"][title]
        for path, value in inputs.items():
            if path.is_relative_to(ROOT) and not path.is_relative_to(ROOT/".sim-work"):
                files[path.relative_to(ROOT).as_posix()] = value
        for key, value in plan["implementation"].items():
            path = Path(key)
            if path.is_relative_to(ROOT) and not path.is_relative_to(SKILLS):
                files[path.relative_to(ROOT).as_posix()] = value
        for key, value in files.items():
            if not key.startswith("reports/") or (ROOT/key).exists():
                require(sha(ROOT/key) == value, "publish mismatch "+key)
        info = dict(status="PASS", version=version, run_id=plan["run_id"],
                    protocol=files[plan["protocol"]], files=files, decisions=result["decisions"],
                    gate=proof["gate_sha256"], ops=sha(work/"ops.json"),
                    study=sha(work/"science.json"), valid=experiment["valid"],
                    input=experiment["input_sha256"], scores=experiment["results_sha256"])
        target = ROOT/".sim-work/receipts"
        target.mkdir(exist_ok=True)
        write(target/(version+".json"), info)
        print(version, info["status"], info["valid"], len(files), info["gate"])


if __name__ == "__main__":
    export(sys.argv[1])
