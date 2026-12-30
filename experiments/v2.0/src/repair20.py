"""Resume verification only. Bind both identities and the original receipt graph."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile

from base20 import HERE, ROOT, check, digest
from runner import digests, load, write
import study20

ORIGIN = ROOT/".sim-work/runs/sim20_interface_01"
BUNDLE = ROOT/".sim-work/staging/frozen20.tar.gz"
PINS = {
    ORIGIN/"plan.json": "c5973aeaba15c6fb13b4574b967a3c330f06a8b2b727cd00e2b6e0890cbd1f45",
    ORIGIN/"state.json": "0e1fc9eb617163c75615a2f7e5edef395fac17b84301a247cd67cd5094f123e0",
    ORIGIN/"events.jsonl": "d8943fa41d9a35f616f50b82bf9b885521ca44ed102958fae8339eeb20be3367",
    BUNDLE: "337929aced63733f1e30d78d6ec3a5d4a905293e54794c945469d1d4552a1a1b",
    ORIGIN/"science.json": "cc6c13cebede0113c1971574ad141e484c4cb6db29d2b760830d7f0f454b4e40",
    ORIGIN/"scored.jsonl": "4271870b91ba7f2e16a440d13903f33a6f0c4bfff9d4467f4033108e44dfa30a",
}


def provenance():
    pins = {str(k):v for k,v in PINS.items()}
    check(digests(PINS) == pins, "source ledger or bundle changed")
    old = load(ORIGIN/"state.json")
    plan = load(ORIGIN/"plan.json")
    check(old["external"] == plan["sources"] and old["status"]=="PASS" and
          old["pending"] is None and not old["failures"], "incomplete origin")
    with tarfile.open(BUNDLE) as f:
        archive = {str(ROOT/m.name): f.extractfile(m).read() for m in f if m.isfile()}
    check(len(archive) == 19, "original code paths")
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
    # Enforce an exact formatting-only patch plus the separate replay identity.
    for name, b in archive.items():
        path = Path(name)
        if path.name in ("workflow.json", "flow.py"):
            continue
        if path.name == "stats20.py":
            check(b.count(b"\n    \n") == 1, "unexpected whitespace patch")
            b = b.replace(b"\n    \n", b"\n\n")
        if path.name in ("stats20.py", "independent20.py"):
            b = b.replace(b'RUN = "sim20_interface_01"', b'RUN = "sim20_interface_01_verify"',1)
        check(path.read_bytes()==b, "unauthorized kernel change: "+path.name)
    done = old["completed"]
    paid = {s["name"]:s["cost"] for s in plan["stages"] if s["cost"]}
    events = list(map(json.loads,(ORIGIN/"events.jsonl").read_bytes().splitlines()))
    launches = [e for e in events if e["event"]=="launch" and e["name"] in paid]
    check(len(launches)==len(paid)==43 and sum(paid.values())==117520 and
          old["charged"]=={k:done[k]["attempt"] for k in paid} and
          len(done)==50 and set(done)==set(paid)|{"preflight","pilot","verify","science","report","gate","close"}, "billing")
    outputs = {}
    for stage in plan["stages"][:45]:
        row = done[stage["name"]]
        check(set(stage["outputs"]) == set(row["outputs"]) and
              row["inputs"] == {p:source[p] for p in stage["inputs"]}, "broken provenance")
        outputs.update(row["outputs"])
        source.update(row["outputs"])
    check(len(outputs)==203 and digests(outputs)==outputs, "damaged original shard")
    return dict(pins=pins, outputs=outputs, charged=old["charged"], steps=100800,
                rollouts=16720, replay_budget=0, source_files=len(old["external"]))


def preflight(work):
    proof = provenance()
    study20.preflight(work)
    check(digest(work/"source.json")==digest(ORIGIN/"source.json"), "source change")
    write(work/"provenance.json",proof)


def pilot(work):
    proof = load(work/"provenance.json")
    check(proof == provenance(), "origin drift")
    study20.pilot(work)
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


def equivalence(work):
    """Refuse any change in scores, row order, scientific decisions or statistics."""
    before, after = (load(p/"science.json") for p in (ORIGIN,work))
    check(before.pop("score_sha256")==digest(ORIGIN/"scored.jsonl") and
          after.pop("score_sha256")==digest(work/"scored.jsonl") and before==after,
          "scientific change")
    count = 0
    with (ORIGIN/"scored.jsonl").open("rb") as src, (work/"scored.jsonl").open("rb") as dst:
        for a,b in zip(src,dst,strict=True):
            x,y = json.loads(a),json.loads(b)
            check(x["run_id"]==ORIGIN.name and y==dict(x,run_id=work.name),"score drift")
            count += 1
    check(count==73227, "coverage")
    print("Verified identical scientific results and",count,"rows across both receipts")


def science(work):
    study20.science(work)
    equivalence(work)


if __name__=="__main__":
    {"preflight":preflight, "pilot":pilot, "science":science}[sys.argv[1]](Path(sys.argv[2]).resolve())
