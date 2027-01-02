"""Compare real demonstration prediction on the disjoint evaluation suffix only."""
import json
import numpy as np
from data22 import read, write, load, subset, require, sha
from scope26 import VERSIONS, PLAN, OLD22, OLD23, OLD24, OLD25, ids
from stats26 import ARMS, VIEWS, compare, verify_pairs, paired, check
from score23 import metrics
from path26 import DONOR
from cal26 import evaluate

CUT = 8*16


def measure(y,p,alternate):
    # Keep all 384 for reproduction of previous aggregate baselines only.
    return {k:v[:,CUT:] for k,v in metrics(y,p,alternate).items()}


def source(w,t,s,v):
    root,suffix = {"full":(OLD22,""),"face":(OLD23,"_wrist"),"dual":(OLD24,"_dual"),
                   "motion":(OLD25,"_motion")}.get(v,(w,"_"+v))
    return root/f"{t}_{s}{suffix}.npz"


def shard(w,tag,values,exp,replay):
    path = w/("rows_"+tag+".jsonl")
    rows = [dict(id=k,score=float(e),run_id=exp["run_id"],status="ok",input_sha256=exp["input_sha256"])
            for k,e in zip(ids(tag),values["goal"].ravel(),strict=True)]
    if replay:
        for x,y in zip(map(json.loads,path.read_bytes().splitlines()),rows,strict=True):
            require(abs(x["score"]-y["score"])<1e-8 and dict(x,score=y["score"])==y,"row replay")
    else:
        write(path,"".join(json.dumps(row,allow_nan=False)+"\n" for row in rows))
    return path


def trace(w,t,seeds,scores):
    paths = [load(w/f"path_{t}_{s}.npz") for s in seeds]
    out = {}
    for v,donor in DONOR.items():
        out[v] = {}
        for i,a in enumerate(ARMS):
            prefix = v+"_"+a+"_"
            def stack(k):
                return np.stack([p[prefix+k] for p in paths])
            np.testing.assert_allclose(stack("base"),scores["packet"][:,VIEWS.index(v),i],atol=1e-8,rtol=0)
            diff = scores["goal"][:,VIEWS.index(donor),i]-scores["goal"][:,VIEWS.index(v),i]
            np.testing.assert_allclose(stack("swap1000_goal_change"),diff,atol=1e-8,rtol=0)
            items = {}
            for key in ("zero100","zero500","zero1000","swap100","swap1000"):
                fields = ["move","change"]
                if key.startswith("swap"):
                    fields.extend(["goal_move","goal_change"])
                for field in fields:
                    name = key+"_"+field
                    data = stack(name)
                    if field.endswith("move"):
                        require(data.min()>=0,"negative displacement")
                    items[name] = paired(data)
                    check(data,items[name])
            out[v][a] = items
    require(all(len(p)==135 for p in paths),"intervention coverage")
    return out


def panel(w,t,seeds,blocks):
    scores = {k:np.stack([q[k] for q in blocks]).reshape(len(seeds),7,3,16,16)
              for k in ("goal","packet")}
    contrasts = compare(scores)
    verify_pairs(scores,contrasts)
    values = {k:dict(zip(VIEWS,b.mean((0,3,4)).tolist(),strict=True)) for k,b in scores.items()}
    y = subset(load(OLD22/f"{t}.npz"),"real_check")
    prior = read(OLD25/"science.json")["tasks"][t]["scores"]
    sem = load(w/f"sem_{t}.npz")
    relation = {}
    for v in VIEWS:
        series = [load(source(w,t,s,v)) for s in seeds]
        if v in VIEWS[:4]:
            full = [metrics(y,z,False) for z in series]
            for field in ("goal","packet"):
                observed = np.stack([u[field] for u in full])
                np.testing.assert_allclose(observed.mean((0,2)),prior[field][v],atol=1e-8,rtol=0)
        if v in ("motion","actor"):
            relation[v] = {a:evaluate(sem,series,a) for a in ARMS}
    return dict(scores=values,paired=contrasts,paths=trace(w,t,seeds,scores),relation=relation)


def process(w,replay):
    exp = read(w/"cohort.json")["experiment"]
    tasks,shards = {},{}
    ledger = bytearray()
    for t,seeds in VERSIONS.items():
        y = subset(load(OLD22/f"{t}.npz"),"real_check")
        blocks = []
        for s in seeds:
            for v in VIEWS:
                tag = f"{t}_{s}_{v}"
                p = load(source(w,t,s,v))
                x = measure(y,p,replay)
                if replay:
                    ref = measure(y,p,False)
                    for name in x:
                        np.testing.assert_allclose(ref[name],x[name],rtol=0,atol=1e-8)
                blocks.append(x)
                f = shard(w,tag,x,exp,replay)
                shards[f.name] = sha(f)
                ledger.extend(f.read_bytes())
        if replay:
            tasks[t] = panel(w,t,seeds,blocks)
    require(len(shards)==49 and set(shards)=={p.name for p in w.glob("rows_*.jsonl")}
            and len(ledger.splitlines())==37632,"ledger size")
    if not replay:
        with (w/"scored.jsonl").open("xb") as f:
            f.write(ledger)
        write(w/"shards.json",dict(shards=shards))
        return
    require(read(w/"shards.json")==dict(shards=shards) and ledger==(w/"scored.jsonl").read_bytes(),
            "source scores")
    stats = {k:{t:x["paired"][k+"_E"]["ci"][1] for t,x in tasks.items()} for k in PLAN["hypotheses"]}
    decisions = {k:all(u<0 for u in d.values()) for k,d in stats.items()}
    write(w/"science.json",dict(level="offline",metrics=PLAN["metrics"],tasks=tasks,
          score_sha256=sha(w/"scored.jsonl"),statistics=stats,decisions=decisions))
    print("replayed",len(shards),len(exp["expected_ids"]),decisions)
