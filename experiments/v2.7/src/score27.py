"""Independent endpoint, packet, rejection, physical and paired checks."""
import numpy as np
import pack27
import score26
import reject27
from data22 import read, write, load, subset, require, sha
from scope27 import (VERSIONS, PLAN, OLD22, OLD26, CORE, BASE, UNITS, PRIOR, VIEWS,
                     NEW, ARMS, NAMES, TAGS)
from stats27 import paired, check

SERIES = ("actor","aligned","matched")
FIELDS = ("packet","quarter","goal")
PAIR = ("aligned-actor","aligned-matched","aligned-nohist","aligned-nogoal","aligned-nostate",
        "aligned-full","aligned-face","aligned-dual","aligned-motion","actor-motion")


def quarter(y,p,v,alternate):
    rows = []
    for a in ARMS:
        z = p[a+"_full_sg"]
        if v in PRIOR:
            # Linear estimate between two available predicted XYZ goals only.
            value = (5*z[:,0]+3*z[:,1])/8 if alternate else z[:,0]+.375*(z[:,1]-z[:,0])
        else:
            value = z[:,1]
        d = value[128:,:,:3]-y["packet"][128:,4,:,:3]
        mm = np.sqrt(sum(d[...,k]**2 for k in range(3))) if alternate else np.linalg.norm(d,axis=-1)
        rows.append(mm.max(1)*1000.)
    return np.stack(rows)


def checked(d):
    value = paired(d)
    check(d,value)
    return value


def panel(w,t,data):
    seeds = CORE[t]
    prior = read(OLD26/"science.json")["tasks"][t]["scores"]
    def matrix(v,m,which=seeds):
        return np.stack([data[s,v][m] for s in which]).reshape(len(which),3,16,16)
    for v in PRIOR:
        for m in ("goal","packet"):
            np.testing.assert_allclose(matrix(v,m,VERSIONS[t]).mean((0,2,3)),prior[m][v],rtol=0,atol=1.e-8)
    values,diffs = {},{}
    for m in FIELDS+("p1","p2","p3","p4","last","shift","harm"):
        methods = VIEWS if m in FIELDS else SERIES
        values[m] = {}
        for v in methods:
            x = matrix(v,m)
            values[m][v] = x.mean((0,2,3)).tolist()
            if m in FIELDS:
                for i,j in ((2,1),(2,0),(1,0)):
                    diffs[f"{m}_{v}_{ARMS[i]}{ARMS[j]}"] = checked(x[:,i]-x[:,j])
            if m=="harm":
                for i,a in enumerate(ARMS):
                    diffs[f"{m}_{v}_{a}"] = checked(x[:,i])
        for key in PAIR if m in FIELDS else PAIR[:2]:
            u,v = key.split("-")
            delta = matrix(u,m)-matrix(v,m)
            for i,a in enumerate(ARMS):
                diffs[f"{m}_{key}_{a}"] = checked(delta[:,i])
    require(len(diffs)==231,"paired coverage")
    extra = {}
    if t=="fruit":
        for m in FIELDS+("p4","last"):
            d = matrix("aligned",m,VERSIONS[t])-matrix("actor",m,VERSIONS[t])
            extra[m] = {a:checked(d[:,i]) for i,a in enumerate(ARMS)}
    rel = {}
    sem = load(w/f"sem_{t}.npz")
    for v in SERIES:
        root = OLD26 if v=="actor" else w
        series = [load(root/f"{t}_{s}_{v}.npz") for s in seeds]
        rel[v] = {a:reject27.summarize([reject27.evaluate(p,sem,a) for p in series]) for a in ARMS}
    return dict(scores=values,paired=diffs,relation=rel,sensitivity=extra)


def physical(w):
    raw,summary = {},{}
    for v in NAMES:
        z = load(w/f"plant_{v}.npz")
        doc = read(w/f"plant_{v}.json")
        def mm(delta):
            return 1000*np.hypot(np.hypot(delta[...,0],delta[...,1]),delta[...,2])
        u = {}
        for i,pre in enumerate(("","pulse_")):
            u[pre+"command_mm"] = mm(z["pos"][:,i]-z["cmd"][:,i]).mean((1,2))
            u[pre+"demonstration_mm"] = mm(z["pos"][:,i]-z["demo"]).mean((1,2))
        r = mm(z["pos"][:,1]-z["pos"][:,0])
        u.update(recovery_mm=r[:,20:].mean((1,2)),peak_mm=r.mean(-1).max(1),
                 ik_pct=100*z["ik"].mean((1,2)))
        require(set(u)==set(doc)-{"branches"} and doc["branches"]==32,"physics metrics")
        for k,x in u.items():
            np.testing.assert_allclose(doc[k],x.mean(),rtol=0,atol=1.e-8)
        raw[v],summary[v] = u,doc
    # One paired observation per trajectory. Resample only the trajectory axis.
    summary["paired"] = {k:checked(np.repeat((x-raw["actor"][k])[None,:,None],16,axis=2))
                         for k,x in raw["aligned"].items()}
    return summary


def process(w,replay):
    exp = read(w/"cohort.json")["experiment"]
    tasks,shards = {},{}
    ledger = bytearray()
    for t in VERSIONS:
        y = subset(load(OLD22/f"{t}.npz"),"real_check")
        truth = pack27.geometry(w,t)
        data = {}
        for task,s,v in BASE+UNITS:
            if t!=task:
                continue
            tag = f"{t}_{s}_{v}"
            path = score26.source(OLD26 if v=="actor" else w,t,s,v)
            p = load(path)
            if v in SERIES and not replay:
                pack27.run(w,t,s,v,p)
            def compute(alt):
                x = score26.measure(y,p,alt)
                x["quarter"] = quarter(y,p,v,alt)
                if v in SERIES:
                    x.update(pack27.errors(w,t,s,v,p,truth,alt))
                    np.testing.assert_allclose(x["p1"],x["packet"],rtol=0,atol=1.e-8)
                return x
            x = compute(replay)
            if replay:
                ref = compute(False)
                for name in x:
                    np.testing.assert_allclose(ref[name],x[name],rtol=0,atol=1.e-8)
            data[s,v] = x
            # The delivery ledger uses the primary five-tick packet error.
            f = score26.shard(w,tag,{"goal":x["packet"]},exp,replay)
            shards[f.name] = sha(f)
            ledger.extend(f.read_bytes())
        if replay:
            tasks[t] = panel(w,t,data)
    require(set(shards)=={p.name for p in w.glob("rows_*.jsonl")}=={"rows_"+tag+".jsonl" for tag in TAGS}
            and len(ledger.splitlines())==43008,"ledger coverage")
    if not replay:
        with (w/"scored.jsonl").open("xb") as f:
            f.write(ledger)
        write(w/"shards.json",dict(shards=shards))
        return
    require(read(w/"shards.json")==dict(shards=shards) and ledger==(w/"scored.jsonl").read_bytes(),
            "source scores")
    stats = {k:{t:x["paired"][k+"_E"]["ci"][1] for t,x in tasks.items()} for k in PLAN["hypotheses"]}
    decisions = {k:all(u<0 for u in d.values()) for k,d in stats.items()}
    write(w/"science.json",dict(level=PLAN["level"],metrics=PLAN["metrics"],tasks=tasks,
          physical=physical(w),score_sha256=sha(w/"scored.jsonl"),statistics=stats,decisions=decisions))
    print("replayed",len(shards),len(exp["expected_ids"]),decisions)
