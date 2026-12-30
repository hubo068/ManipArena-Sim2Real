"""Resume verification only. Bind both identities and the original receipt graph."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import subprocess
import tarfile

from base18 import HERE, ROOT, check, digest
from runner import digests, load, write
import study18

ORIGIN = ROOT/".sim-work/runs/sim18_semantic_01"
BUNDLE = ROOT/".sim-work/staging/frozen18.tar.gz"
PINS = {
    ORIGIN/"plan.json": "4126ed7142b130457557ee5b9b91b77511803a7e7a01a18f707d2aeb643185d2",
    ORIGIN/"state.json": "645cff6b00383610b95ccf232a1b0b8437a81afd921a8666234a82dc54230483",
    ORIGIN/"events.jsonl": "8f38dfa58156a80ea2b0fdd0866d91b11a4f64c6889b622d94fe841d9a5f39ee",
    BUNDLE: "8b72819c4b830764b8392471f1d16ca549d542678cc34d49d81c3ba14f800d86",
}


def provenance():
    pins = {str(k):v for k,v in PINS.items()}
    check(digests(PINS) == pins, "source ledger or bundle changed")
    old = load(ORIGIN/"state.json")
    plan = load(ORIGIN/"plan.json")
    check(old["external"] == plan["sources"] and old["status"] == "BLOCKED" and
          old["stage"] == "verify" and old["pending"] is None and
          set(old["failures"]) == {"verify"} and old["failures"]["verify"]["count"] == 2
          and "interop threads" in old["reason"], "wrong failure or source")
    with tarfile.open(BUNDLE) as f:
        archive = {str(ROOT/m.name): f.extractfile(m).read() for m in f if m.isfile()}
    check(len(archive) == 16, "original code paths")
    original = json.loads(archive[str(HERE/"workflow.json")])
    new = load(HERE/"workflow.json")
    check(original["run_id"] == ORIGIN.name == old["run_id"] and
          original["mode"] == "prospective" and original["budget"] == old["spent"] == 117688
          and old["remaining"] == 0 and all(plan["plan"][k]==v for k,v in original.items())
          and new == dict(original, mode="replay", budget=0, run_id=ORIGIN.name+"_verify",
                          origin_run_id=ORIGIN.name, origin_budget=117688), "experiment drift")
    source = {p:hashlib.sha256(b).hexdigest() for p,b in archive.items()}
    source.update(digests(set(old["external"])-set(archive)))
    check(source == old["external"], "original external inputs")
    # The only changes in the scientific files are the launcher setup and ledger ID.
    for name, b in archive.items():
        path = Path(name)
        if path.name in ("workflow.json", "flow.py"):
            continue
        if path.name == "attribution18.py":
            setup = b"    from train05 import setup\n    setup()\n"
            pos = b"    root = Path(sys.argv[1]).resolve()"
            b = b.replace(setup,b"",1).replace(pos,setup+pos,1)
        if path.name == "stats18.py":
            b = b.replace(b'RUN = "sim18_semantic_01"', b'RUN = "sim18_semantic_01_verify"',1)
        check(path.read_bytes()==b, "unauthorized kernel change: "+path.name)
    done = old["completed"]
    paid = {s["name"]:s["cost"] for s in plan["stages"] if s["cost"]}
    events = list(map(json.loads,(ORIGIN/"events.jsonl").read_bytes().splitlines()))
    launches = [e for e in events if e["event"]=="launch" and e["name"] in paid]
    check(len(launches)==len(paid)==43 and sum(paid.values())==117688 and
          old["charged"]=={k:done[k]["attempt"] for k in paid} and
          len(done)==46 and set(done)==set(paid)|{"preflight","pilot","attribution"}, "billing")
    outputs = {}
    for stage in plan["stages"][:46]:
        row = done[stage["name"]]
        check(set(stage["outputs"]) == set(row["outputs"]) and
              row["inputs"] == {p:source[p] for p in stage["inputs"]}, "broken provenance")
        outputs.update(row["outputs"])
        source.update(row["outputs"])
    check(len(outputs)==204 and digests(outputs)==outputs, "damaged original shard")
    return dict(pins=pins, outputs=outputs, charged=old["charged"], steps=100800,
                rollouts=16888, replay_budget=0, source_files=len(old["external"]))


def preflight(work):
    proof = provenance()
    study18.preflight(work)
    check(digest(work/"source.json")==digest(ORIGIN/"source.json"), "source change")
    write(work/"provenance.json",proof)


def pilot(work):
    proof = load(work/"provenance.json")
    check(proof == provenance(), "origin drift")
    study18.pilot(work)
    for old, expected in proof["outputs"].items():
        path = Path(old)
        check(path.parent==ORIGIN, "unexpected output")
        new = work/path.name
        if path.name == "cohort.json":
            # IDs, limits, document criteria and all hashes stay exactly the same.
            bound = path.read_text().replace(str(ORIGIN),str(work))
            obj = json.loads(bound)
            obj["experiment"]["run_id"] = ORIGIN.name+"_verify"
            check(load(new)==obj, "cohort changed")
            continue
        if not new.exists():
            with path.open("rb") as inp, new.open("xb") as out:
                shutil.copyfileobj(inp,out)
        check(digest(new)==expected, "replayed dependency")
    print("origin verified",len(proof["outputs"]),"outputs,",len(proof["charged"]),"charges")


def report(work):
    for name in ("report18", "independent18"):
        subprocess.run([sys.executable, "-B", str(HERE/"src"/(name+".py")), str(work)], check=True)


if __name__=="__main__":
    {"preflight":preflight, "pilot":pilot, "report":report}[sys.argv[1]](Path(sys.argv[2]).resolve())
