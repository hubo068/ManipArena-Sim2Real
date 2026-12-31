"""Sim V2.2 entry stages. All formal executions are owned by the shared supervisor."""
import json
import sys
import subprocess
from pathlib import Path

import numpy as np
import torch
from data22 import (HERE,ROOT,CFG,read,write,sha,load,SEEDS,TASKS,FOLDS,WINDOWS,require,
                    roster,materialize,subset,record,episode)
from images22 import CACHE, signature
import chain22
import fit22
import score22


def preflight(w):
    fit22.setup()
    for ver,key,count in (("v2.1.1","previous",22),("v2.1","receipt21",101780)):
        fp = ROOT/f".sim-work/receipts/{ver}.json"
        require(sha(fp)==CFG[key] and read(fp)["status"]=="PASS" and read(fp)["valid"]==count,"receipt")
    rows = [r for t in TASKS for r in roster(t)]
    require(len(rows)==len({r["key"] for r in rows})==144,"expected tracks")
    digests = set()
    for r in rows:
        path = CACHE/r["key"]
        meta = read(path.with_suffix(".json"))
        require(meta["version"]==signature(r) and meta["sha"]==sha(path.with_suffix(".npz")),
                "authentication")
        r["hashes"] = meta["sources"]
        digests.update(r["hashes"])
    require(len(digests)==576,"duplicate camera or table")
    # Keep paths off public artifacts, and keep exact cache tokens for replay.
    for r in rows:
        del r["hashes"]
    write(w/"source.json",rows)
    print("v2.1, v2.1.1 PASS. 144 verified trajectories, 576 sources.")


def pilot(w):
    subprocess.run([sys.executable,"-B","-m","unittest","discover","-s",str(HERE/"tests")],check=True)
    rows = read(w/"source.json")
    probe = chain22.integration(rows)
    high,_ = fit22.setup()
    torch.manual_seed(SEEDS[0])
    model = fit22.Heads(high)
    start = fit22.bridge21.signature(model)
    sample = episode(record(rows[0]),False,True)
    y = fit22.features({k:sample[k] for k in ("obs","sg","packet","mask","rel","visual")})
    pred = model(y["obs"])
    loss = fit22.losses(pred,y)
    loss.backward()
    require(all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0
                for p in model.parameters()) and fit22.bridge21.signature(model)==start,"pilot gradient")
    write(w/"probe.json",probe)
    manifest = w/"input.jsonl"
    lines = []
    for row in rows:
        t = record(row)["t"]
        for j,k in enumerate(t):
            lines.append(json.dumps(dict(key=row["key"],version=signature(row),j=j,frame=int(k),
                                         history=[int(k)-5,int(k)-1],targets=(k+np.array([2,10,20])).tolist())))
    require(len(set(lines))==2304,"input count")
    write(manifest,"\n".join(lines)+"\n")
    ids = [k for t in TASKS for seed in SEEDS for k in score22.ids(t,seed)]
    require(len(ids)==len(set(ids))==24192,"scoring population")
    cfg = read(HERE/"workflow.json")
    exp = dict(run_id=cfg["run_id"],input=str(manifest),input_sha256=sha(manifest),expected_ids=ids,
               results=str(w/"scored.jsonl"),shards=str(w/"shards.json"),min_score=0,max_score=10000)
    root = w/"publish/reports/v2.2"
    rules = ["Sim V2.2","积木","水果","按钮","95%","真机"]
    docs = dict(study=dict(file=str(root/"V22.md"),required=rules+["摘要","实验目的","整体结论","实验方法",
                "实验结果","问题分析","下一步计划","45 条验证","45 条盲测","20 Hz","30 Hz","实发","INTACT","三视角"],
                forbidden=["待填写","TODO"]),tables=dict(file=str(root/"V22_tables.md"),
                required=rules+["261270","261276","配对"],forbidden=["待填写","TODO"]))
    write(w/"cohort.json",dict(experiment=exp,documents=docs))
    print("population frozen, zero updates",probe["native"],probe["parameters"])


def labels(w,task):
    rows = read(w/"source.json")
    materialize(w,task,rows)
    error = materialize(w,task,rows,True)
    write(w/f"audit_{task}.json",dict(error=error,sha=sha(w/f"{task}.npz")))
    print(task,"dual arm, camera and identity labels",error)


def verify(w):
    rows = read(w/"source.json")
    require(chain22.integration(rows)==read(w/"probe.json"),"integration replay")
    units = []
    for task in TASKS:
        error = materialize(w,task,rows,True)
        require(read(w/f"audit_{task}.json")==dict(error=error,sha=sha(w/f"{task}.npz")),"label replay")
        for seed in SEEDS:
            u = fit22.run(w,task,seed,True)
            for k,v in u["models"].items():
                require(v["parameters"]==read(w/"probe.json")["parameters"] and
                        (v["real"],v["sim"])=={"R":(51200,0),"A":(102400,0),"E":(51200,51200)}[k],
                        "exposure")
            units.append(u)
        print(task,"independent labels, 21 state dicts and all input interventions matched")
    require(sum(u["updates"] for u in units)==16800 and len(units)==21,"updates")
    write(w/"training.json",units)
    score22.process(w,False)


def science(w):
    score22.process(w,True)


def report(w):
    import report22
    report22.main(w)


if __name__=="__main__":
    methods = {f.__name__:f for f in (preflight,pilot,labels,verify,science,report)}
    methods[sys.argv[1]](Path(sys.argv[2]).resolve(),*sys.argv[3:])
