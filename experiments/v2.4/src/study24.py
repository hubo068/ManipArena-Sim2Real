"""Registered V2.4 stage bodies, including zero-cost regression and raw-data replay."""
import json
import sys
import subprocess
from pathlib import Path
import numpy as np

import feedback24
import fit22
import fit23
import fit24
import study23
import semantic24
from data22 import (read, write, load, sha, save, TASKS, FOLDS, require, episode, record,
                    materialize, subset, CFG)
from scope24 import (OLD22, OLD23, CONFIG, HERE, PLAN, RECEIPT23, LABELS,
                     UNITS, TAGS, VERSIONS, ids)


def preflight(w):
    require(sha(RECEIPT23)==CONFIG["receipt"] and sha(OLD23/"state.json")==CONFIG["state"]
            and [sha(p) for p in LABELS]==CONFIG["labels"],"unexpected sources")
    previous,state = read(RECEIPT23),read(OLD23/"state.json")
    require(previous["status"]==state["status"]=="PASS" and previous["valid"]==32256
            and previous["study"]==sha(OLD23/"science.json") and state["remaining"]==0
            and not state["pending"],"incomplete previous experiment")
    for key,v in state["completed"].items():
        if key in ("preflight","diagnostics","science","pilot") or key.endswith("_wrist"):
            for name,h in v["outputs"].items():
                require(sha(Path(name))==h,"changed archive")
    study23.preflight(w)
    require(read(w/"source.json")==read(OLD23/"source.json") and
            sha(OLD22/"input.jsonl")==sha(OLD23/"input.jsonl"),"selection changed")


def replay_prior():
    import score23
    hist = read(OLD23/"science.json")["tasks"]
    for t,seeds in VERSIONS.items():
        y = subset(load(OLD22/f"{t}.npz"),"real_check")
        records = []
        for s in seeds:
            fit23.run(OLD23,OLD22,t,s,"wrist",True)
            p = load(OLD23/f"{t}_{s}_wrist.npz")
            records.append(score23.metrics(y,p,True))
        for name in ("goal","packet"):
            x = np.stack([r[name] for r in records])
            np.testing.assert_allclose(x.mean((0,2)),hist[t]["scores"][name]["wrist"],atol=1e-9,rtol=0)
    return 3*sum(len(seeds) for seeds in VERSIONS.values())


def pilot(w):
    subprocess.run([sys.executable,"-B","-m","unittest","discover","-s",str(HERE/"tests")],check=True)
    check = fit24.pilot(OLD22)
    check.update(full=study23.reproduce(),face=replay_prior())
    rows = read(w/"source.json")
    for row in rows:
        if row["key"].endswith("_00"):
            sample = record(row)
            episode(sample,row["tag"]=="new_fit",True)
    write(w/"probe.json",check)
    manifest = w/"input.jsonl"
    write(manifest,(OLD22/"input.jsonl").read_text())
    expected = [k for tag in TAGS for k in ids(tag)]
    require(len(expected)==len(set(expected))==40320 and len(manifest.read_text().splitlines())==2304,
            "input/output denominator")
    exp = dict(run_id=PLAN["run_id"],input=str(manifest),input_sha256=sha(manifest),expected_ids=expected,
               results=str(w/"scored.jsonl"),shards=str(w/"shards.json"),min_score=0,max_score=10000)
    root = w/"publish/reports/v2.4"
    rules = ["Sim V2.4","积木","水果","按钮","95%","真机","配对"]
    docs = dict(study=dict(file=str(root/"V24.md"),required=rules+["摘要","实验目的","整体结论","实验方法",
                "实验结果","问题分析","下一步计划","45 条验证","45 条盲测","腕视","监督","实发","门控","INTACT"],
                forbidden=["待填写","TODO"]),tables=dict(file=str(root/"V24_tables.md"),
                required=rules+["261270","261272","历史"],forbidden=["待填写","TODO"]))
    write(w/"cohort.json",dict(experiment=exp,documents=docs))
    print("population frozen, no new updates",check)



def prepare(w,verify):
    rows = read(w/"source.json")
    docs = list(map(read,LABELS))
    keys = {f"{t}_{tag}_{j}" for t in TASKS for tag in FOLDS
            for j in range(0,24 if tag=="real_check" else 12,12)}
    require(all(set(d)==keys and all(len(v)==12 for v in d.values()) for d in docs),"labels")
    require(CONFIG["window"]==7 and CONFIG["agreement_px"]==16 and CONFIG["motion_px"]==8,"protocol")
    diag = dict(history=feedback24.audit(rows),quality={},errors={})
    lines = [json.loads(v) for v in (w/"input.jsonl").read_bytes().splitlines()]
    require(len(lines)==2304,"manifest")
    for index,row in enumerate(rows):
        pack = record(row)
        for j,item in enumerate(lines[16*index:16*(index+1)]):
            require((item["key"],item["j"],item["frame"])==(row["key"],j,pack["t"][j]),
                    "episode or anchor drift")
    for t in TASKS:
        error = materialize(OLD22,t,rows,verify=True)
        require(error==read(OLD22/f"audit_{t}.json")["error"],"geometry changed")
        diag["errors"][t] = error
        data = {}
        for tag,n in zip(FOLDS,(12,12,24),strict=True):
            y,m,quality = semantic24.fold(t,tag,n,docs,CONFIG)
            require(m.any() and np.isfinite(y).all() and np.all(np.nonzero(m)[0]%16==7),
                    "invalid sparse fold")
            diag["quality"][t+"_"+tag] = quality
            data.update({tag+"_y":y,tag+"_mask":m})
        target = w/f"sem_{t}.npz"
        if verify:
            stored = load(target)
            require(stored.keys()==data.keys() and all(np.array_equal(stored[k],v) for k,v in data.items()),
                    "semantic replay")
        else:
            save(target,data)
        print(t, "reconstructed",error)
    return diag


def diagnostics(w):
    write(w/"diagnostics.json",prepare(w,False))


def train(w,t,s,v):
    require((t,int(s),v) in UNITS,"unplanned unit")
    fit24.run(w,OLD22,t,int(s),v)


def verify(w):
    import score24
    require(prepare(w,True)==read(w/"diagnostics.json"),"diagnostic replay")
    units = []
    for t,seeds in VERSIONS.items():
        for s in seeds:
            fit22.run(OLD22,t,s,True)
            fit23.run(OLD23,OLD22,t,s,"wrist",True)
            for a,b,v in UNITS:
                if (a,b)==(t,s):
                    units.append(fit24.run(w,OLD22,t,s,v,True))
            group = [m for u in units[-3:] for m in u["models"].values()]
            require(len({m["initial_all"] for m in group})==1 and
                    len({m["prefix"] for m in group})==1 and
                    all(m["parameters_all"]==242266 for m in group),"initialization")
    require(len(units)==21 and sum(u["updates"] for u in units)==PLAN.get("origin_budget",PLAN["budget"]),"budget")
    write(w/"training.json",units)
    score24.process(w,False)


def science(w):
    import score24
    score24.process(w,True)


def report(w):
    import report24
    report24.main(w)


if __name__=="__main__":
    methods = {f.__name__:f for f in (preflight,pilot,diagnostics,train,verify,science,report)}
    methods[sys.argv[1]](Path(sys.argv[2]).resolve(),*sys.argv[3:])
