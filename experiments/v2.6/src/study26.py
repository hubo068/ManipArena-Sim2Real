"""Frozen V2.6 orchestration. Reuse the V2.5 roster, frame checks and causality tests."""
import sys
import subprocess
from pathlib import Path
import numpy as np

import fit22
import fit23
import fit24
import fit25
import fit26
import study23
import study24
import study25
from data22 import read, write, load, sha, save, require, episode, record
from scope26 import (OLD22, OLD23, OLD24, OLD25, CONFIG, HERE, PLAN, RECEIPT25,
                     UNITS, TAGS, VERSIONS, ids)


def preflight(w):
    require(sha(RECEIPT25)==CONFIG["receipt"] and sha(OLD25/"state.json")==CONFIG["state"],
            "previous state")
    receipt,state = read(RECEIPT25),read(OLD25/"state.json")
    require(receipt["status"]==state["status"]=="PASS" and receipt["valid"]==48384 and
            receipt["study"]==sha(OLD25/"science.json") and state["remaining"]==0 and
            not state["pending"],"previous result")
    for name,info in state["completed"].items():
        if name.endswith("_motion") or name in ("preflight","diagnostics"):
            for path,h in info["outputs"].items():
                require(sha(Path(path))==h,"source drift")
    study25.preflight(w)
    require(read(w/"source.json")==read(OLD25/"source.json") and
            sha(OLD22/"input.jsonl")==sha(OLD25/"input.jsonl"),"selection drift")


def motion():
    for t,seeds in VERSIONS.items():
        for s in seeds:
            fit25.run(OLD25,OLD22,t,s,"motion",True)
    return 3*sum(map(len,VERSIONS.values()))


def pilot(w):
    subprocess.run([sys.executable,"-B","-m","unittest","discover","-s",str(HERE/"tests")],check=True)
    check = fit26.pilot(OLD22)
    check.update(full=study23.reproduce(),face=study24.replay_prior(),dual=study25.dual(),motion=motion())
    rows = read(w/"source.json")
    for row in rows:
        if row["key"].endswith("_00"):
            sample = record(row)
            episode(sample,row["tag"]=="new_fit",True)
    write(w/"probe.json",check)
    manifest = w/"input.jsonl"
    write(manifest,(OLD22/"input.jsonl").read_text())
    expected = [k for tag in TAGS for k in ids(tag)]
    require(len(expected)==len(set(expected))==37632 and len(manifest.read_text().splitlines())==2304,
            "input/output denominator")
    exp = dict(run_id=PLAN["run_id"],input=str(manifest),input_sha256=sha(manifest),expected_ids=expected,
               results=str(w/"scored.jsonl"),shards=str(w/"shards.json"),min_score=0,max_score=10000)
    root = w/"publish/reports/v2.6"
    rules = ["Sim V2.6","积木","水果","按钮","95%","真机","配对"]
    docs = dict(study=dict(file=str(root/"V26.md"),required=rules+["摘要","实验目的","整体结论","实验方法",
                "实验结果","问题分析","下一步计划","45 条验证","45 条盲测","双腕","监督","实发","校准","INTACT","静止","位移"],
                forbidden=["待填写","TODO"]),tables=dict(file=str(root/"V26_tables.md"),
                required=rules+["261270","261272","消融"],forbidden=["待填写","TODO"]))
    write(w/"cohort.json",dict(experiment=exp,documents=docs))
    print("population frozen, no new updates",check)



def diagnostics(w):
    diag = study25.prepare(w,False)
    require(diag==read(OLD25/"diagnostics.json"),"labels or temporal alignment changed")
    for t in VERSIONS:
        a,b = [load(z/f"sem_{t}.npz") for z in (w,OLD25)]
        require(set(a)==set(b) and all(np.array_equal(a[k],b[k]) for k in a),"label mask")
    write(w/"diagnostics.json",diag)


def train(w,t,s,v):
    require((t,int(s),v) in UNITS,"unplanned unit")
    fit26.run(w,OLD22,t,int(s),v)


def verify(w):
    import path26
    import score26
    require(study25.prepare(w,True)==read(w/"diagnostics.json"),"diagnostic replay")
    units = []
    for t,seeds in VERSIONS.items():
        for s in seeds:
            fit22.run(OLD22,t,s,True)
            fit23.run(OLD23,OLD22,t,s,"wrist",True)
            fit24.run(OLD24,OLD22,t,s,"dual",True)
            prior = fit25.run(OLD25,OLD22,t,s,"motion",True)
            for a,b,v in UNITS:
                if (a,b)==(t,s):
                    units.append(fit26.run(w,OLD22,t,s,v,True))
            group = [m for u in units[-3:] for m in u["models"].values()]
            require({m["initial_shared"] for m in group}=={prior["models"]["A"]["initial_all"]}
                    and len({m["prefix"] for m in group})==1,"initialization or real stream")
            interventions = {}
            for arm in "RAE":
                observed = path26.probe(w,t,s,arm)
                require(set(observed)=={"full","motion","actor"},"intervention groups")
                for view,items in observed.items():
                    for name,value in items.items():
                        interventions[f"{view}_{arm}_{name}"] = value
            save(w/f"path_{t}_{s}.npz",interventions)
    require(len(units)==21 and sum(u["updates"] for u in units)==PLAN["budget"],"budget")
    write(w/"training.json",units)
    score26.process(w,False)


def science(w):
    import score26
    score26.process(w,True)


def report(w):
    import report26
    report26.main(w)


if __name__=="__main__":
    methods = {f.__name__:f for f in (preflight,pilot,diagnostics,train,verify,science,report)}
    methods[sys.argv[1]](Path(sys.argv[2]).resolve(),*sys.argv[3:])
