"""Read-only origin validation and zero-update replay after an output-name mismatch."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile

import cv2
import numpy as np
from runner import digests
from data22 import ROOT, read, sha, write, require, record
from scope24 import HERE, OLD24, BUNDLE, PANELS, PLAN
import study24

PINS = {
    BUNDLE: "62c997a8978c6b9dfce21e5306584f46850218027387f31419d05d7c4cb04f32",
    PANELS: "555f3637eb8281007f6f535e4110644f2514b0484eaac0425910f0f4aea643ce",
    OLD24/"plan.json": "c8faa6e84a2c217e2782c1c605a2546bbdf4cb6d094fa3b52cf8a4fbdba85a54",
    OLD24/"state.json": "ad4a31fe3005630253eac34911937678ae0684780216851092c2a9e4a9c03aa2",
    OLD24/"events.jsonl": "811bdf20c0bc3fdfddc509cd4d7bad59d4d198383e725b78b63bb9e06af680b3",
    OLD24/"science.json": "89dde725be6c7b83cfd20c7699afd618edff7de8b25eda8f9b87385fa2694589",
    OLD24/"scored.jsonl": "c20eeda31a7aa03e1e335f386ba355b86ebb14070f50ba1c23ab5acb4b7fc2c7",
}


def visual_order(rows):
    """Bind each private annotation sheet to 24 precise RGB endpoints."""
    with tarfile.open(PANELS) as f:
        sheets = {Path(m.name).stem:f.extractfile(m).read() for m in f if m.isfile()}
    used = set()
    for i,row in enumerate(rows):
        tag = row["task"]+"_"+row["tag"]
        j = int(row["key"].split("_")[-1])
        require(row["key"]==f"{tag}_{j:02d}","origin order")
        name = f"{tag}_{j//12*12}"
        if j%12==0:
            require(name not in used,"repeat sheet")
            used.add(name)
            grid = cv2.imdecode(np.frombuffer(sheets[name],np.uint8),cv2.IMREAD_COLOR)
            require(grid.shape==(1080,1280,3),"sheet size")
        x,y = j%12//6*640,j%6*180
        c = record(row)
        index = c["t"][7]//2
        expected = np.concatenate(c["faceImg"][[index,index+10]],axis=1)
        tile = grid[y:y+180,x:x+640,::-1]
        require(np.array_equal(tile,expected.repeat(2,0).repeat(2,1)),"mislabeled frame")
    require(len(rows)==144 and used==set(sheets) and len(used)==12,"missing image")
    return 2*len(rows)


def lineage():
    pins = {str(p):v for p,v in PINS.items()}
    require(digests(PINS)==pins,"prior run changed")
    state = read(OLD24/"state.json")
    doc = read(OLD24/"plan.json")
    require(state["status"]=="BLOCKED" and not state["pending"] and
            set(state["failures"])=={"report"} and state["external"]==doc["sources"],"origin status")
    with tarfile.open(BUNDLE) as f:
        archive = {str(ROOT/m.name):f.extractfile(m).read() for m in f if m.isfile()}
    require(len(archive)==15,"frozen code")
    old = json.loads(archive[str(HERE/"workflow.json")])
    require(old["mode"]=="prospective" and old["budget"]==state["spent"]==16800
            and state["remaining"]==0 and old["run_id"]==OLD24.name==state["run_id"]
            and all(doc["plan"][k]==v for k,v in old.items())
            and PLAN==dict(old,budget=0,mode="replay",origin_budget=16800,
                           origin_run_id=OLD24.name,run_id=OLD24.name+"_verify"),"changed criteria")
    for name,blob in archive.items():
        p = Path(name)
        if p.name=="workflow.json":
            continue
        if p.name=="flow.py":
            base = p.read_bytes().split(b"\ndef stages(work):")[0].rstrip()
            require(base==blob.replace(b"def stages(work):",b"def prospective(work):")
                    .replace(b"V23_tables.md",b"V24_tables.md").rstrip(),"unexpected change to stages")
        else:
            if p.name in ("scope24.py","study24.py"):
                blob = blob.replace(b'PLAN["budget"]',b'PLAN.get("origin_budget",PLAN["budget"])',1)
            if p.name=="scope24.py":
                require(p.read_bytes().split(b"\nOLD24 =")[0].rstrip()==blob.rstrip(),"scope")
            else:
                require(p.read_bytes()==blob,"changed scientific code "+p.name)
    basis = {k:hashlib.sha256(v).hexdigest() for k,v in archive.items()}
    basis.update(digests(set(state["external"])-set(archive)))
    require(basis==state["external"],"external inputs")
    events = list(map(json.loads,(OLD24/"events.jsonl").read_bytes().splitlines()))
    require(any(e["event"]=="failure" and e["name"]=="report" and
                "V23_tables.md" in e["error"] for e in events),"different failure")
    done = state["completed"]
    paid = {s["name"]:s["cost"] for s in doc["stages"] if s["cost"]}
    require(set(done)==set(paid)|{"preflight","pilot","diagnostics","verify","science"}
            and len(paid)==21 and set(paid.values())=={800}
            and state["charged"]=={k:done[k]["attempt"] for k in paid}
            and sum(e["event"]=="launch" and e["name"] in paid for e in events)==21,"paid stage")
    originals = {}
    for stage in doc["stages"][:26]:
        item = done[stage["name"]]
        require(item["inputs"]=={p:basis[p] for p in stage["inputs"]}
                and set(item["outputs"])==set(stage["outputs"]),"broken dependency")
        require(digests(item["outputs"])==item["outputs"],"damaged source")
        basis.update(item["outputs"])
        if stage["name"] not in ("verify","science"):
            originals.update(item["outputs"])
    require(len(originals)==113,"expected 113 artifacts")
    return dict(pins=pins,outputs=originals,charged=state["charged"],cost=state["spent"],
                replay_budget=0,frames=visual_order(read(OLD24/"source.json")))


def preflight(w):
    proof = lineage()
    study24.preflight(w)
    write(w/"provenance.json",proof)


def pilot(w):
    proof = read(w/"provenance.json")
    study24.pilot(w)
    for path,expected in proof["outputs"].items():
        p = Path(path)
        require(p.parent==OLD24 and sha(p)==expected,"origin object")
        q = w/p.name
        if p.name=="cohort.json":
            frozen = json.loads(p.read_text().replace(str(OLD24),str(w)))
            frozen["experiment"]["run_id"] = PLAN["run_id"]
            require(read(q)==frozen,"IDs, documents or limits changed")
            continue
        if not q.exists():
            with p.open("rb") as src, q.open("xb") as dest:
                shutil.copyfileobj(src,dest)
        require(sha(q)==expected,"copy mismatch")
    manifest = read(w/"cohort.json")["documents"]
    require({Path(d["file"]) for d in manifest.values()}==
            {w/"publish/reports/v2.4"/f for f in ("V24.md","V24_tables.md")},"document registration")
    print("reused",len(proof["charged"]),"units without training")


def science(w):
    study24.science(w)
    original,current = (read(p/"science.json") for p in (OLD24,w))
    for run,doc in ((OLD24,original),(w,current)):
        require(doc.pop("score_sha256")==sha(run/"scored.jsonl"),"different score ledger")
    require(original==current and sha(w/"training.json")==sha(OLD24/"training.json"),
            "changed estimates, decisions or weight records")
    count = 0
    with (OLD24/"scored.jsonl").open() as a,(w/"scored.jsonl").open() as b:
        for old,new in zip(a,b,strict=True):
            require(dict(json.loads(old),run_id=PLAN["run_id"])==json.loads(new),"changed record")
            count += 1
    require(count==40320,"different cohort")
    print("identical scientific results, records",count)


if __name__=="__main__":
    {"preflight":preflight,"pilot":pilot,"science":science}[sys.argv[1]](Path(sys.argv[2]).resolve())
