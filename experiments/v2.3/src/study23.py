"""All experiments are dispatched by run.sh sim v2.3, never a training loop in this driver."""
import sys
import subprocess
from pathlib import Path
import numpy as np

import fit22
import fit23
from data22 import SEEDS, TASKS, read, write, sha, require, load, record, episode
from scope23 import (OLD22, HERE, PLAN, CONFIG, RECEIPT, MARKS, VERSIONS, UNITS, TAGS, ids)
import study22
import diagnostics23


def preflight(w):
    require(sha(RECEIPT)==CONFIG["receipt"] and sha(OLD22/"state.json")==CONFIG["state"]
            and sha(MARKS)==CONFIG["anchors"],"prior hashes")
    receipt,state = read(RECEIPT),read(OLD22/"state.json")
    require(receipt["status"]==state["status"]=="PASS" and receipt["valid"]==24192
            and receipt["study"]==sha(OLD22/"science.json") and receipt["input"]==sha(OLD22/"input.jsonl")
            and not state["pending"] and state["remaining"]==0,"prior acceptance")
    for name,expected in state["external"].items():
        require(sha(Path(name))==expected,"V2.2 frozen dependency "+Path(name).name)
    for s,info in state["completed"].items():
        if s.startswith(("train_","labels_")) or s in ("preflight","pilot","science"):
            for path,h in info["outputs"].items():
                require(sha(Path(path))==h,"prior output mismatch")
    study22.preflight(w)
    require(read(w/"source.json")==read(OLD22/"source.json"),"changed split")


def reproduce():
    import score23
    from paired22 import compare,verify_pairs
    from data22 import subset
    hist = read(OLD22/"science.json")["tasks"]
    for t in TASKS:
        truth = subset(load(OLD22/f"{t}.npz"),"real_check")
        runs = []
        for seed in SEEDS:
            fit22.run(OLD22,t,seed,True)
            runs.append(score23.metrics(truth,load(OLD22/f"{t}_{seed}.npz"),False))
        arrays = {k:np.stack([r[k] for r in runs]).reshape(7,3,24,16) for k in ("goal","packet")}
        restored = compare(arrays)
        verify_pairs(arrays,restored)
        for k,r in restored.items():
            for field in r:
                np.testing.assert_allclose(r[field],hist[t]["paired"][k][field],rtol=0,atol=1e-9)
    return len(SEEDS)*3*3


def pilot(w):
    subprocess.run([sys.executable,"-B","-m","unittest","discover","-s",str(HERE/"tests")],check=True)
    check = fit23.pilot(OLD22)
    check["prior"] = reproduce()
    rows = read(w/"source.json")
    for row in rows:
        if row["key"].endswith("_00"):
            sample = record(row)
            diagnostics23.align(sample)
            episode(sample,row["tag"]=="new_fit",True)
    write(w/"probe.json",check)
    manifest = w/"input.jsonl"
    write(manifest,(OLD22/"input.jsonl").read_text())
    expected = [k for tag in TAGS for k in ids(tag)]
    require(len(expected)==len(set(expected))==32256 and len(manifest.read_text().splitlines())==2304,
            "input/output denominator")
    exp = dict(run_id=PLAN["run_id"],input=str(manifest),input_sha256=sha(manifest),expected_ids=expected,
               results=str(w/"scored.jsonl"),shards=str(w/"shards.json"),min_score=0,max_score=10000)
    root = w/"publish/reports/v2.3"
    rules = ["Sim V2.3","积木","水果","按钮","95%","真机","配对"]
    docs = dict(study=dict(file=str(root/"V23.md"),required=rules+["摘要","实验目的","整体结论","实验方法",
                "实验结果","问题分析","下一步计划","45 条验证","45 条盲测","腕视","监督","实发","代理","INTACT"],
                forbidden=["待填写","TODO"]),tables=dict(file=str(root/"V23_tables.md"),
                required=rules+["261270","261272","历史"],forbidden=["待填写","TODO"]))
    write(w/"cohort.json",dict(experiment=exp,documents=docs))
    print("population frozen, no new updates",check)


def diagnostics(w):
    write(w/"diagnostics.json",diagnostics23.compute(read(w/"source.json")))


def train(w,t,s,v):
    require((t,int(s),v) in UNITS,"unplanned update")
    fit23.run(w,OLD22,t,int(s),v)


def verify(w):
    import score23
    require(diagnostics23.compute(read(w/"source.json"))==read(w/"diagnostics.json"),"audit replay")
    units = []
    for t,seeds in VERSIONS.items():
        for s in seeds:
            fit22.run(OLD22,t,s,True)
            for a,b,v in UNITS:
                if (t,s)==(a,b):
                    units.append(fit23.run(w,OLD22,t,s,v,True))
    require(len(units)==21 and sum(u["updates"] for u in units)==PLAN["budget"],"budget")
    write(w/"training.json",units)
    score23.process(w,False)


def science(w):
    import score23
    score23.process(w,True)


def report(w):
    import report23
    report23.main(w)


if __name__=="__main__":
    methods = {f.__name__:f for f in (preflight,pilot,diagnostics,train,verify,science,report)}
    methods[sys.argv[1]](Path(sys.argv[2]).resolve(),*sys.argv[3:])
