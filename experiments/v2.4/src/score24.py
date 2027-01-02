"""Reconstruct predictions, attributes and per-trajectory comparisons from accepted shards."""
import numpy as np
from data22 import read, write, sha, load, subset, require
from scope24 import VERSIONS, PLAN, OLD22, OLD23, CONFIG
from stats24 import ARMS, VIEWS, compare, verify_pairs
from score23 import metrics, shard
import semantic24


def source(w,t,s,v):
    if v=="full":
        return OLD22/f"{t}_{s}.npz"
    if v=="face":
        return OLD23/f"{t}_{s}_wrist.npz"
    return w/f"{t}_{s}_{v}.npz"


def panel(w,t,seeds,blocks):
    scores = {k:np.stack([q[k] for q in blocks]).reshape(len(seeds),5,3,24,16)
              for k in ("goal","packet")}
    paired = compare(scores)
    verify_pairs(scores,paired)
    values = {k:dict(zip(VIEWS,b.mean((0,3,4)).tolist(),strict=True)) for k,b in scores.items()}
    train = {(r["seed"],r["variant"]):r for r in read(w/"training.json") if r["task"]==t}
    sem = load(w/f"sem_{t}.npz")
    forecast,details = {},{}
    for v in VIEWS[2:]:
        series = [load(source(w,t,s,v)) for s in seeds]
        details[v] = {}
        for a in ARMS:
            cos = [train[s,v]["cosine"][a] for s in seeds]
            g = np.stack([q[a+"_gate"] for q in series]).astype(float)
            require(g.shape==(len(seeds),384,3) and np.isfinite(g).all() and np.all(g>=0)
                    and np.allclose(g.sum(-1),2 if v=="dual" else 3,atol=1e-5,rtol=0)
                    and all(-1<=x<=1 for x in cos),"camera/gradient evidence")
            details[v][a] = dict(mean=g.mean((0,1)).tolist(),spread=g.std(1).mean(0).tolist(),cos=cos)
            if v=="semantic":
                forecast[a] = np.stack([q[a+"_semantic"] for q in series])
    relation = semantic24.summarize(sem["real_check_y"],sem["real_check_mask"],
                                    forecast,CONFIG["motion_px"])
    # Independent loop over accepted window/role indices. Never score hidden pairs.
    ref = {name:{a:[] for a in ("zero",*ARMS)} for name in ("all","still","moving")}
    for i,j in np.argwhere(sem["real_check_mask"][:,::2]):
        u = slice(j*2,j*2+2)
        y = sem["real_check_y"][i,u]*[320,180]
        baseline = float(np.hypot(*y))
        for name in ("all","still" if baseline<8 else "moving"):
            ref[name]["zero"].append(baseline)
            for arm in ARMS:
                err = forecast[arm][:,i,u]*[320,180]-y
                ref[name][arm].append(np.hypot(*err.T).mean())
    for name,group in ref.items():
        for a,items in group.items():
            r = relation[name]
            require(len(items)==r["n"] and ((not items and r[a] is None)
                    or (items and abs(r[a]-np.mean(items))<1e-8)),"pixel audit")
    return dict(scores=values,paired=paired,heads=details,relation=relation)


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
                x = metrics(y,p,replay)
                if replay:
                    ref = metrics(y,p,False)
                    for name in x:
                        np.testing.assert_allclose(ref[name],x[name],rtol=0,atol=1e-8)
                blocks.append(x)
                f = shard(w,tag,x,exp,replay)
                shards[f.name] = sha(f)
                ledger.extend(f.read_bytes())
        if replay:
            tasks[t] = panel(w,t,seeds,blocks)
            prior = read(OLD23/"science.json")["tasks"][t]
            for k in ("goal","packet"):
                for v,old in (("full","full"),("face","wrist")):
                    np.testing.assert_allclose(tasks[t]["scores"][k][v],prior["scores"][k][old],
                                               rtol=0,atol=1e-8)
    require(len(shards)==35 and set(shards)=={p.name for p in w.glob("rows_*.jsonl")}
            and len(ledger.splitlines())==40320,"ledger size")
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
