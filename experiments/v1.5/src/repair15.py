"""One-time provenance-preserving relocation for the original V1.5 verify failure.

No training, scoring, acceptance or issuing receipts here. The normal supervisor
must still do all of those checks. A fresh installation needs no intervention.
"""
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import sys

ORIGINAL = {
    "flow.py": "0159bb2c113fd88ea828ec68901fdcc3acbf0ab5c2e1f1d5ee74ce1c2f29a814",
    "src/stats15.py": "4b55f2e745aa7dc822b478c13fb308656b3f832d1922ade04050b7a8af0de34b",
    "tests/test_stats15.py": "9042d6c0f2b151fa6c398d58766a3794754bcb6098d1223f97c8b65b5ec1651f",
}
ADDED = ("src/repair15.py", "src/speed15.py")
RID = "sim15_direction_01"


def historical_inputs(work, common):
    folder = work.parents[1]/"repairs"/RID/"original"
    if not folder.exists():
        return common
    from runner import require
    base = Path(__file__).resolve().parents[1]
    require(work.name == RID and (work/"state.json").is_file(), "not original run")
    for f, digest in ORIGINAL.items():
        require(sha256((folder/f).read_bytes()).hexdigest() == digest, "bad historical input")
    return [folder/k if k in ORIGINAL else p for p in common
            if (k := p.relative_to(base).as_posix()) not in ADDED]


def relocate():
    """Only on the blocked original run, under its own supervisor lock."""
    root = Path.cwd().resolve()
    sys.path.insert(0, str(root/"tools"))
    from sim import build, locate, ROOT
    from runner import exclusive, require, digests, load, write, normalize, encoded, now
    base, plan, work = locate("v1.5", None)
    patch = Path(__file__).resolve().parents[1]
    require(root == ROOT and patch.is_relative_to(root/".sim-work/staging")
            and work.name == RID and plan["budget"] == 117898, "incorrect target")
    archive = root/".sim-work/repairs"/RID
    before = archive/"original"
    with exclusive(work/".runner/owner.lock"):
        state, doc = (load(work/f) for f in ("state.json", "plan.json"))
        failed = state["failures"]["verify"]
        log = work/".runner"/failed["attempt"]/"command.log"
        require(state["status"] == "BLOCKED" and not state["pending"]
                and state["stage"] == "verify" and failed["count"] == 2
                and "cannot reshape array" in log.read_text() and len(state["charged"]) == 43
                and state["remaining"] == 0 and state["spent"] == 117898, "wrong failure")
        require(state["version"] == sha256(encoded(doc)).hexdigest()
                and digests(state["external"]) == doc["sources"] == state["external"]
                and set(state["completed"]) == {s["name"] for s in doc["stages"][:46]}
                and len(state["completed"]) == 46 and not archive.exists(), "untrusted checkpoint")
        old_work, old_plan, old_steps = build("v1.5", None)
        require(doc == normalize(root, old_work, old_plan, old_steps), "environment or source drift")
        for name, attempt in state["charged"].items():
            require(state["completed"][name]["attempt"] == attempt, "changed charge")
        for name, item in state["completed"].items():
            receipt = load(work/".runner"/item["attempt"]/"receipt.json")
            require(receipt["outputs"] == item["outputs"] == digests(item["outputs"])
                    and receipt["attempt"] == item["attempt"], "unverified receipt "+name)
        for f, h in ORIGINAL.items():
            require(doc["sources"][str(base/f)] == h, "unexpected old revision")
        require((base/"src/stats15.py").read_bytes().replace(
            b"x.reshape(-1, 5, 2, 3)", b"x.reshape(len(t), len(SOURCES), 2, 3)") ==
            (patch/"src/stats15.py").read_bytes(), "not the isolated shape fix")
        require(all(not (base/f).exists() for f in ADDED), "source collision")
        before.mkdir(parents=True)
        def snapshot(f, dst):
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("xb") as out:
                out.write(f.read_bytes())
                out.flush()
                os.fsync(out.fileno())
            dst.chmod(0o400)
        for f in ("state.json", "plan.json", "events.jsonl", "progress.json"):
            snapshot(work/f, archive/f)
        rename = {str(base/f): str(before/f) for f in ORIGINAL}
        for f in ORIGINAL:
            snapshot(base/f, before/f)
        try:
            for f in (*ORIGINAL, *ADDED):
                tmp = archive/(Path(f).name+".new")
                snapshot(patch/f, tmp)
                tmp.replace(base/f)
            target, p, steps = build("v1.5", None)
            revised = normalize(root, target, p, steps)
            expected = deepcopy(doc)
            # Map only the paths. Every previous input hash, command and attempt
            # is retained, including the initial pilot, the attribution and probe.
            def paths(items):
                return {rename.get(k,k): v for k,v in items.items()}
            revised_state = deepcopy(state)
            for s, t in zip(expected["stages"], revised["stages"], strict=True):
                if s["name"] in state["completed"]:
                    s["inputs"] = [rename.get(k,k) for k in s["inputs"]]
                    row = revised_state["completed"][s["name"]]
                    row["inputs"] = paths(row["inputs"])
                    require(row["inputs"] == digests(t["inputs"]), "changed original inputs")
                elif s["name"] in ("verify", "science", "report"):
                    s["inputs"] = sorted(s["inputs"] + [str(base/f) for f in ADDED])
                    t = dict(t, inputs=sorted(t["inputs"]))
                require(s == t, "stage drift "+s["name"])
            expected["stages"] = revised["stages"]
            expected["sources"] = paths(expected["sources"])
            expected["sources"].update(digests([base/f for f in (*ORIGINAL, *ADDED)]))
            expected["plan"]["implementation"][str(base/"flow.py")] = expected["sources"][str(base/"flow.py")]
            require(expected == revised, "protocol or unrelated dependency changed")
            revised_state.update(version=sha256(encoded(revised)).hexdigest(), external=revised["sources"])
            change = dict(at=now(), event="score_input_relocation", run_id=RID, spent=state["spent"],
                          remaining=0, previous=state["version"], current=revised_state["version"],
                          original=digests(archive/f for f in ("plan.json","state.json","events.jsonl")),
                          failed_log=digests([log]), paths=rename, completed=46, charged=43)
            write(archive/"relocation.json", change)
            write(work/"plan.json", revised)
            write(work/"state.json", revised_state)
        except BaseException:
            # Restore only files touched by this relocation. No training output,
            # evidence or failed attempt is ever removed.
            for f in ADDED:
                if (base/f).exists():
                    (base/f).rename(archive/(Path(f).name+".rejected"))
            for f in ORIGINAL:
                tmp = archive/(Path(f).name+".rollback")
                snapshot(before/f, tmp)
                tmp.replace(base/f)
            write(work/"plan.json", doc)
            write(work/"state.json", state)
            archive.rename(archive.with_name(RID+"-rejected-"+str(os.getpid())))
            raise
        with (work/"events.jsonl").open("ab") as out:
            out.write(encoded(change)+b"\n")
            out.flush()
            os.fsync(out.fileno())
        print("Archived 46 stages and preserved 43 charges. Resume using bash run.sh sim v1.5")


if __name__ == "__main__":
    relocate()
