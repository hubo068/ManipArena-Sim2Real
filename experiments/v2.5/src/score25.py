"""Reconstruct predictions, attributes and per-trajectory comparisons from accepted shards."""
import numpy as np
from data22 import read, write, sha, load, subset, require
from scope25 import VERSIONS, PLAN, OLD22, OLD23, PREVIOUS
from stats25 import ARMS, VIEWS, compare, verify_pairs
from score23 import metrics, shard



def source(w,t,s,v):
    if v=="full":
        return OLD22/f"{t}_{s}.npz"
    if v=="face":
        return OLD23/f"{t}_{s}_wrist.npz"
    return (PREVIOUS if v=="dual" else w)/f"{t}_{s}_{v}.npz"


def panel(w,t,seeds,blocks):
    scores = {k:np.stack([q[k] for q in blocks]).reshape(len(seeds),6,3,24,16)
              for k in ("goal","packet")}
    paired = compare(scores)
    verify_pairs(scores,paired)
    values = {k:dict(zip(VIEWS,b.mean((0,3,4)).tolist(),strict=True)) for k,b in scores.items()}
    train = {(r["seed"],r["variant"]):r for r in read(w/"training.json") if r["task"]==t}
    sem = load(w/f"sem_{t}.npz")
    details,relation = {},{}
    for v in VIEWS[3:]:
        logs = [train[s,v] for s in seeds]
        gradients = {}
        for name in ("conflicts","corrections"):
            counts = np.array([u[name] for u in logs])
            require(counts.shape==(len(seeds),4,3) and np.all((0<=counts)&(counts<=200)),
                    "invalid gradient counts")
            gradients[name] = counts.sum(0).tolist()
        details[v] = dict(**gradients,cos={a:[u["cosine"][a] for u in logs] for a in ARMS})
        if v!="coord":
            series = [load(source(w,t,s,v)) for s in seeds]
            relation[v] = {a:evaluate(sem,series,a) for a in ARMS}
    return dict(scores=values,paired=paired,heads=details,relation=relation)


def evaluate(labels,series,a):
    """Each relation contributes once after averaging over the paired seeds."""
    scale = np.array([320,180],np.float32)
    valid = labels["real_check_mask"][...,::2]
    y = labels["real_check_y"].reshape(384,3,3,2)*scale
    p = np.stack([q[a+"_prob"] for q in series]).astype(float)
    d = np.stack([q[a+"_delta"] for q in series]).reshape(-1,384,3,3,2).astype(float)*scale
    require(p.shape==(len(series),384,3,3) and np.isfinite(d).all() and
            np.all((0<=p)&(p<=1)),"invalid motion output")
    norm = lambda x:np.linalg.norm(x,axis=-1)
    zero = norm(y)
    move = zero>=8
    err = norm(d*p[...,None]-y)
    hard = norm(d*(p>=.5)[...,None]-y)
    brier = (p-move)**2
    # Independent per-relation evaluation, including both static and moving cases.
    for i,h,j in np.argwhere(valid):
        target = y[i,h,j].astype(float)
        r = np.hypot(*target)
        require(abs(zero[i,h,j]-r)<5e-5 and move[i,h,j]==(r>=8),"motion boundary")
        for seed,q in enumerate(series):
            prob = float(q[a+"_prob"][i,h,j])
            z = q[a+"_delta"][i,h,2*j:2*j+2]*[320.,180.]
            expected = [np.hypot(*(z*prob-target)), np.hypot(*(z*int(prob>=.5)-target)),
                        (prob-int(r>=8))**2]
            actual = [v[seed,i,h,j] for v in (err,hard,brier)]
            np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=0)
    groups = {}
    for h,k in enumerate(("100","500","1000")):
        selected = np.zeros_like(valid)
        selected[:,h] = valid[:,h]
        groups[k] = selected
    final = groups["1000"]
    groups.update(moving=final & move,still=final & ~move)
    if "real_check_state" in labels:
        states = labels["real_check_state"]
        for key,col,val in (("contact",1,1),("separate",1,0),("partial",0,1),("clear",0,2),
                            ("inside",2,1),("outside",2,0)):
            flag = (states[:,10,col]==val).repeat(16)
            groups[key] = final & flag[:,None,None]
    out = {}
    for name,s in groups.items():
        avg = lambda x:float(x.mean()) if x.size else None
        active = move & s
        out[name] = dict(n=int(s.sum()),moving=int(active.sum()),zero=avg(zero[s].astype(float)),
                         soft=avg(err[:,s]),hard=avg(hard[:,s]),brier=avg(brier[:,s]),
                         always_static=avg(move[s]),accuracy=avg((p[:,s]>=.5)==move[s]),
                         conditional=avg(norm(d-y)[:,active]))
    return out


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
            prior = read(PREVIOUS/"science.json")["tasks"][t]
            for k in ("goal","packet"):
                for v,old in (("full","full"),("face","face"),("dual","dual")):
                    np.testing.assert_allclose(tasks[t]["scores"][k][v],prior["scores"][k][old],
                                               rtol=0,atol=1e-8)
    require(len(shards)==42 and set(shards)=={p.name for p in w.glob("rows_*.jsonl")}
            and len(ledger.splitlines())==48384,"ledger size")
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
