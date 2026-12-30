"""Resume verification only. Bind both identities and the original receipt graph."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile

from base19 import HERE, ROOT, check, digest
from runner import digests, load, write
import study19

ORIGIN = ROOT/".sim-work/runs/sim19_value_01"
BUNDLE = ROOT/".sim-work/staging/frozen_value19.tar.gz"
PINS = {
    ORIGIN/"plan.json": "252f3080f71504f41a0963dccac22a15339405bfb2fc86ad193ecc6378ae1a9a",
    ORIGIN/"state.json": "f444a35870f17a94dcaf4697cf43402aad8455f5e6990a683f4c0a3871774ba5",
    ORIGIN/"events.jsonl": "3527444721519cf567f1cc612adfea4af270bed6664c68059362abe73ed4a74b",
    BUNDLE: "c6f5787a8f655ca4ceebed93a2eac687b9f1c99f67415b5070488173dbdcdbfc",
}


def provenance():
    pins = {str(k):v for k,v in PINS.items()}
    check(digests(PINS) == pins, "source ledger or bundle changed")
    old = load(ORIGIN/"state.json")
    plan = load(ORIGIN/"plan.json")
    check(old["external"] == plan["sources"] and old["status"] == "BLOCKED" and
          old["stage"] == "verify" and old["pending"] is None and
          set(old["failures"]) == {"verify"} and old["failures"]["verify"]["count"] == 2
          and "name 'ROOT' is not defined" in old["reason"], "wrong failure or source")
    with tarfile.open(BUNDLE) as f:
        archive = {str(ROOT/m.name): f.extractfile(m).read() for m in f if m.isfile()}
    check(len(archive) == 16, "original code paths")
    original = json.loads(archive[str(HERE/"workflow.json")])
    new = load(HERE/"workflow.json")
    check(original["run_id"] == ORIGIN.name == old["run_id"] and
          original["mode"] == "prospective" and original["budget"] == old["spent"] == 117520
          and old["remaining"] == 0 and all(plan["plan"][k]==v for k,v in original.items())
          and new == dict(original, mode="replay", budget=0, run_id=ORIGIN.name+"_verify",
                          origin_run_id=ORIGIN.name, origin_budget=117520), "experiment drift")
    source = {p:hashlib.sha256(b).hexdigest() for p,b in archive.items()}
    source.update(digests(set(old["external"])-set(archive)))
    check(source == old["external"], "original external inputs")
    # The only changes in the scientific files are the missing audit import and ledger ID.
    for name, b in archive.items():
        path = Path(name)
        if path.name in ("workflow.json", "flow.py"):
            continue
        if path.name == "train19.py":
            b = b.replace(b"KINE, CACHE, bounds",b"KINE, ROOT, CACHE, bounds",1)
        if path.name in ("stats19.py", "independent19.py"):
            b = b.replace(b'RUN = "sim19_value_01"', b'RUN = "sim19_value_01_verify"',1)
        check(path.read_bytes()==b, "unauthorized kernel change: "+path.name)
    done = old["completed"]
    paid = {s["name"]:s["cost"] for s in plan["stages"] if s["cost"]}
    events = list(map(json.loads,(ORIGIN/"events.jsonl").read_bytes().splitlines()))
    launches = [e for e in events if e["event"]=="launch" and e["name"] in paid]
    check(len(launches)==len(paid)==43 and sum(paid.values())==117520 and
          old["charged"]=={k:done[k]["attempt"] for k in paid} and
          len(done)==45 and set(done)==set(paid)|{"preflight","pilot"}, "billing")
    outputs = {}
    for stage in plan["stages"][:45]:
        row = done[stage["name"]]
        check(set(stage["outputs"]) == set(row["outputs"]) and
              row["inputs"] == {p:source[p] for p in stage["inputs"]}, "broken provenance")
        outputs.update(row["outputs"])
        source.update(row["outputs"])
    check(len(outputs)==202 and digests(outputs)==outputs, "damaged original shard")
    return dict(pins=pins, outputs=outputs, charged=old["charged"], steps=100800,
                rollouts=16720, replay_budget=0, source_files=len(old["external"]))


def preflight(work):
    proof = provenance()
    study19.preflight(work)
    check(digest(work/"source.json")==digest(ORIGIN/"source.json"), "source change")
    write(work/"provenance.json",proof)


def pilot(work):
    proof = load(work/"provenance.json")
    check(proof == provenance(), "origin drift")
    study19.pilot(work)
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


if __name__=="__main__":
    {"preflight":preflight, "pilot":pilot}[sys.argv[1]](Path(sys.argv[2]).resolve())
