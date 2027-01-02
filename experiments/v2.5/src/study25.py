"""Registered V2.5 stage bodies, including zero-cost regression and raw-data replay."""
import json
import sys
import subprocess
from pathlib import Path
import numpy as np

import feedback24
import fit22
import fit23
import fit24
import fit25
import dense25
import study24
import study23
from data22 import (read, write, load, sha, save, TASKS, FOLDS, require, episode, record,
                    materialize, subset, CFG)
from scope25 import (OLD22, OLD23, CONFIG, HERE, PLAN, PREVIOUS, RECEIPT24, LABELS, DENSE, PANELS,
                     UNITS, TAGS, VERSIONS, ids)


def preflight(w):
    require(sha(RECEIPT24)==CONFIG["receipt"] and sha(PREVIOUS/"state.json")==CONFIG["state"]
            and [sha(p) for p in DENSE]==CONFIG["dense"] and sha(PANELS)==CONFIG["panels"],
            "unexpected sources")
    previous,state = read(RECEIPT24),read(PREVIOUS/"state.json")
    require(previous["status"]==state["status"]=="PASS" and previous["valid"]==40320
            and previous["study"]==sha(PREVIOUS/"science.json") and state["remaining"]==0
            and not state["pending"],"incomplete previous experiment")
    for name,h in state["completed"]["pilot"]["outputs"].items():
        if "_dual" in Path(name).name:
            require(sha(Path(name))==h,"dual archive drift")
    study24.preflight(w)
    require(read(w/"source.json")==read(PREVIOUS/"source.json") and
            sha(OLD22/"input.jsonl")==sha(PREVIOUS/"input.jsonl"),"selection changed")


def dual():
    n = 0
    for t,seeds in VERSIONS.items():
        for s in seeds:
            fit24.run(PREVIOUS,OLD22,t,s,"dual",True)
            n += 3
    return n


def pilot(w):
    subprocess.run([sys.executable,"-B","-m","unittest","discover","-s",str(HERE/"tests")],check=True)
    check = fit25.pilot(OLD22)
    check.update(full=study23.reproduce(),face=study24.replay_prior(),dual=dual())
    rows = read(w/"source.json")
    for row in rows:
        if row["key"].endswith("_00"):
            sample = record(row)
            episode(sample,row["tag"]=="new_fit",True)
    write(w/"probe.json",check)
    manifest = w/"input.jsonl"
    write(manifest,(OLD22/"input.jsonl").read_text())
    expected = [k for tag in TAGS for k in ids(tag)]
    require(len(expected)==len(set(expected))==48384 and len(manifest.read_text().splitlines())==2304,
            "input/output denominator")
    exp = dict(run_id=PLAN["run_id"],input=str(manifest),input_sha256=sha(manifest),expected_ids=expected,
               results=str(w/"scored.jsonl"),shards=str(w/"shards.json"),min_score=0,max_score=10000)
    root = w/"publish/reports/v2.5"
    rules = ["Sim V2.5","积木","水果","按钮","95%","真机","配对"]
    docs = dict(study=dict(file=str(root/"V25.md"),required=rules+["摘要","实验目的","整体结论","实验方法",
                "实验结果","问题分析","下一步计划","45 条验证","45 条盲测","双腕","监督","实发","投影","INTACT","遮挡","接触"],
                forbidden=["待填写","TODO"]),tables=dict(file=str(root/"V25_tables.md"),
                required=rules+["261270","261272","冲突"],forbidden=["待填写","TODO"]))
    write(w/"cohort.json",dict(experiment=exp,documents=docs))
    print("population frozen, no new updates",check)



def prepare(w,verify):
    rows = read(w/"source.json")
    docs = list(map(read,LABELS))
    keys = {f"{t}_{tag}_{j}" for t in TASKS for tag in FOLDS
            for j in range(0,24 if tag=="real_check" else 12,12)}
    require(all(set(d)==keys and all(len(v)==12 for v in d.values()) for d in docs),"labels")
    require(CONFIG["window"]==7 and CONFIG["agreement_px"]==16 and CONFIG["motion_px"]==8,"protocol")
    dense = list(map(read,DENSE))
    panels = {f"{tag}_{i}" for tag,n in zip(FOLDS,(12,12,24)) for i in range(0,n,4)}
    require(all(set(d)==panels and all(len(z)==4 for z in d.values()) for d in dense),"annotation order")
    diag = dict(history=feedback24.audit(rows),quality={},errors={},
                frames=dense25.panels(PANELS,rows,record))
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
            y,m,aux,quality = dense25.fold(t,tag,n,docs,dense,CONFIG)
            data.update({tag+"_"+k:v for k,v in aux.items()})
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
    fit25.run(w,OLD22,t,int(s),v)


def verify(w):
    import score25
    require(prepare(w,True)==read(w/"diagnostics.json"),"diagnostic replay")
    units = []
    for t,seeds in VERSIONS.items():
        for s in seeds:
            fit22.run(OLD22,t,s,True)
            fit23.run(OLD23,OLD22,t,s,"wrist",True)
            fit24.run(PREVIOUS,OLD22,t,s,"dual",True)
            for a,b,v in UNITS:
                if (a,b)==(t,s):
                    units.append(fit25.run(w,OLD22,t,s,v,True))
            group = [m for u in units[-3:] for m in u["models"].values()]
            require(len({m["initial_all"] for m in group})==1 and
                    len({m["prefix"] for m in group})==1 and
                    all(m["parameters_all"]==fit25.N_PARAMS for m in group),"initialization")
    require(len(units)==21 and sum(u["updates"] for u in units)==PLAN.get("origin_budget",PLAN["budget"]),"budget")
    write(w/"training.json",units)
    score25.process(w,False)


def science(w):
    import score25
    score25.process(w,True)


def report(w):
    import report25
    report25.main(w)


if __name__=="__main__":
    methods = {f.__name__:f for f in (preflight,pilot,diagnostics,train,verify,science,report)}
    methods[sys.argv[1]](Path(sys.argv[2]).resolve(),*sys.argv[3:])
