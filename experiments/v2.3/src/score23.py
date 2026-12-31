"""Score both endpoints, then replay via independent geometry and paired resampling."""
import json
import numpy as np
from data22 import read, sha, write, require, load, subset
from scope23 import VERSIONS, PLAN, OLD22, TAGS, ids
from pairs23 import ARMS, VARIANTS, compare, verify_pairs


def metrics(y,p,alternate):
    result = {"goal":[],"packet":[]}
    for a in ARMS:
        for k,field,n in (("goal","sg",3),("packet","packet",5)):
            pred,truth = p[a+"_full_"+field],y[field]
            require(pred.shape==truth.shape==(384,n,2,7) and np.isfinite(pred).all(),"shape or value")
            d = pred[...,:3]-truth[...,:3]
            if alternate:
                left,right = (np.sqrt(sum(d[:,:,b,j]**2 for j in range(3)))*1000 for b in range(2))
                e = np.maximum(left,right)
            else:
                e = np.linalg.norm(d,axis=-1).max(-1)*1000
            result[k].append(e[:,-1] if k=="goal" else e.mean(-1))
    return {k:np.stack(v) for k,v in result.items()}


def pair_errors(y,p,strict):
    valid = y["mask"][:,2,8].astype(bool)
    require(strict.shape==valid.shape and not np.any(strict & ~valid),"strict labels")
    result = {}
    for a in (*ARMS,"zero"):
        pred = 0 if a=="zero" else p[a+"_full_rel"][:,2,8:10]
        d = (pred-y["rel"][:,2,8:10])*[160,90]
        e = np.linalg.norm(d,axis=1)
        result[a] = [float(e[take].mean()) if take.any() else None for take in (valid,strict)]
    return result


def shard(w,tag,values,exp,replay):
    target = w/("rows_"+tag+".jsonl")
    rows = [dict(id=key,score=float(value),input_sha256=exp["input_sha256"],
                 run_id=exp["run_id"],status="ok")
            for key,value in zip(ids(tag),values["goal"].ravel(),strict=True)]
    if replay:
        for x,y in zip(map(json.loads,target.read_bytes().splitlines()),rows,strict=True):
            require(abs(x["score"]-y["score"])<1e-8 and dict(x,score=y["score"])==y,"score ledger")
    else:
        write(target,"".join(json.dumps(row,allow_nan=False)+"\n" for row in rows))
    return target


def process(w,replay):
    exp = read(w/"cohort.json")["experiment"]
    audit = read(w/"diagnostics.json")
    tasks,shards = {},{}
    ledger = bytearray()
    for t,seeds in VERSIONS.items():
        y = subset(load(OLD22/f"{t}.npz"),"real_check")
        blocks,rel = [],{v:[] for v in VARIANTS}
        for s in seeds:
            for v in VARIANTS:
                tag = f"{t}_{s}_{v}"
                p = load(OLD22/f"{t}_{s}.npz" if v=="full" else w/f"{tag}.npz")
                x = metrics(y,p,replay)
                if replay:
                    ref = metrics(y,p,False)
                    for name in x:
                        np.testing.assert_allclose(ref[name],x[name],rtol=0,atol=1e-8)
                blocks.append(x)
                rel[v].append(pair_errors(y,p,np.array(audit["strict"][t])))
                f = shard(w,tag,x,exp,replay)
                shards[f.name] = sha(f)
                ledger.extend(f.read_bytes())
        if replay:
            arr = {k:np.stack([q[k] for q in blocks]).reshape(len(seeds),4,3,24,16)
                   for k in ("goal","packet")}
            stats = compare(arr)
            verify_pairs(arr,stats)
            values = {k:dict(zip(VARIANTS,b.mean((0,3,4)).tolist(),strict=True)) for k,b in arr.items()}
            means = {v:{a:[float(np.mean([r[a][j] for r in rs])) if rs[0][a][j] is not None else None
                           for j in range(2)] for a in (*ARMS,"zero")} for v,rs in rel.items()}
            tasks[t] = dict(paired=stats,scores=values,pair=means)
    require(len(shards)==28 and set(shards)=={p.name for p in w.glob("rows_*.jsonl")}
            and len(ledger.splitlines())==32256,"ledger size")
    if not replay:
        with (w/"scored.jsonl").open("xb") as f:
            f.write(ledger)
        write(w/"shards.json",dict(shards=shards))
        return
    require(read(w/"shards.json")==dict(shards=shards) and ledger==(w/"scored.jsonl").read_bytes(),
            "source scores")
    stats,decisions = {},{}
    for v in VARIANTS[1:]:
        k = "fruit_"+v
        stats[k] = {"fruit":tasks["fruit"]["paired"][f"goal_{v}_dER"]["ci"][1]}
        decisions[k] = bool(stats[k]["fruit"]<0)
        k = "A_"+v
        stats[k] = {t:x["paired"][f"goal_{v}_A"]["ci"][0] for t,x in tasks.items()}
        decisions[k] = all(a>0 for a in stats[k].values())
    write(w/"science.json",dict(level="offline",metrics=PLAN["metrics"],tasks=tasks,
          score_sha256=sha(w/"scored.jsonl"),statistics=stats,decisions=decisions))
    print("replayed",len(shards),len(exp["expected_ids"]),decisions)
