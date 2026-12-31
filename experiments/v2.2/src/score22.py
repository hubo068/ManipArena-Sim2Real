"""After prediction: raw-window metrics and independent geometric replay."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from paired22 import compare,verify_pairs
from data22 import CFG, read, write, load, sha, SEEDS, TASKS, coverage, require, subset
from fit22 import BRANCHES, VIEWS

N = 24*16
NAMES = ("short","half","goal","packet","angle","closure","left","right",
         "no_wrist","no_vision","no_history")
PRIMARY = ("goal_E_A","goal_E_R","packet_E_A","packet_E_R")


def ids(task,seed):
    return [f"{task}_{seed}_{k}_{traj:02d}_{i:02d}" for k in BRANCHES for traj in range(24) for i in range(16)]


def geodesic(x,y,alternate):
    a,b = [Rotation.from_rotvec(z.reshape(-1,3)) for z in (x,y)]
    if alternate:
        chord = np.linalg.norm(a.as_matrix()-b.as_matrix(),axis=(1,2))
        angle = 2*np.arcsin((chord/np.sqrt(8)).clip(0,1))
    else:
        angle = (a*b.inv()).magnitude()
    return angle.reshape(x.shape[:-1])


def evaluate(truth,out,branch,alternate):
    def distance(d):
        if alternate:
            return np.sqrt(np.einsum("...i,...i->...",d,d)*1e6)
        return np.linalg.norm(d,axis=-1)*1000
    def get(k):
        value = out[branch+"_"+k]
        require(np.isfinite(value).all(),"nonfinite output")
        return value
    p,y = get("full_sg"),truth["sg"]
    a,b = get("full_packet"),truth["packet"]
    require(p.shape==y.shape==(N,3,2,7) and a.shape==b.shape==(N,5,2,7),"shape")
    xyz = distance(p[...,:3]-y[...,:3])
    goal = xyz.max(-1)
    error = distance(a[...,:3]-b[...,:3]).max(-1).mean(1)
    angle = geodesic(p[:,2,:,3:6],y[:,2,:,3:6],alternate).max(-1)
    closure = abs(p[:,2,:,6]-y[:,2,:,6]).max(-1)
    metrics = dict(short=goal[:,0],half=goal[:,1],goal=goal[:,2],packet=error,
                   angle=angle,closure=closure,left=xyz[:,2,0],right=xyz[:,2,1])
    for key in VIEWS[1:]:
        metrics[key] = distance(get(key+"_sg")[:,2,:,:3]-y[:,2,:,:3]).max(-1)
    require(tuple(metrics)==NAMES and all(x.shape==(N,) and np.isfinite(x).all()
            for x in metrics.values()),"metric shape")
    return metrics


def rows(w,task,seed,truth,exp,replay):
    tag = f"{task}_{seed}"
    out = load(w/(tag+".npz"))
    target = w/("rows_"+tag+".jsonl")
    data = [evaluate(truth,out,k,replay) for k in BRANCHES]
    group = {k:np.stack([record[k] for record in data]) for k in NAMES}
    score_rows = [dict(id=key,score=float(value),input_sha256=exp["input_sha256"],
                       run_id=exp["run_id"],status="ok")
                  for key,value in zip(ids(task,seed),group["goal"].ravel(),strict=True)]
    if replay:
        for x,y in zip(map(json.loads,target.read_bytes().splitlines()),score_rows,strict=True):
            require(abs(x["score"]-y["score"])<1e-8 and dict(x,score=y["score"])==y,"ledger")
        oracle = [evaluate(truth,out,k,False) for k in BRANCHES]
        for k,x in group.items():
            np.testing.assert_allclose(x,np.stack([a[k] for a in oracle]),rtol=0,atol=1e-8)
    else:
        write(target,"".join(json.dumps(row,allow_nan=False)+"\n" for row in score_rows))
    masks = truth["mask"][:,:,8].astype(bool)
    rel = []
    for k in BRANCHES:
        v = out[k+"_full_rel"][:,:,8:10]-truth["rel"][:,:,8:10]
        err = np.linalg.norm(v,axis=-1)
        rel.append([float(err[masks[:,h],h].mean()) if masks[:,h].any() else None for h in range(3)])
    return group,rel


def process(w,replay):
    exp = read(w/"cohort.json")["experiment"]
    tasks,shards = {},{}
    ledger = bytearray()
    for task in TASKS:
        trained = load(w/(task+".npz"))
        truth = subset(trained,"real_check")
        blocks,relations = [],[]
        for seed in SEEDS:
            table,relative = rows(w,task,seed,truth,exp,replay)
            blocks.append(table)
            relations.append(relative)
            f = w/f"rows_{task}_{seed}.jsonl"
            shards[f.name] = sha(f)
            ledger.extend(f.read_bytes())
        if replay:
            arrays = {k:np.stack([x[k] for x in blocks]).reshape(7,3,24,16) for k in NAMES}
            stats = compare(arrays,CFG["bootstrap_seed"])
            verify_pairs(arrays,stats)
            values = {k:dict(zip(BRANCHES,v.mean((0,2,3)).tolist(),strict=True)) for k,v in arrays.items()}
            masks = {}
            for name in VIEWS[1:]:
                pairs = np.stack((arrays["goal"][:,0],arrays["goal"][:,1],arrays[name][:,1]),1)
                other = compare({"mask":pairs})
                verify_pairs({"mask":pairs},other)
                masks[name] = other["mask_E_A"]
            relation = {k:[float(np.mean([r[b][h] for r in relations])) if relations[0][b][h] is not None
                           else None for h in range(3)] for b,k in enumerate(BRANCHES)}
            tasks[task] = dict(scores=values,paired=stats,coverage=coverage(trained),relation=relation,
                               mask_minus_full_A=masks)
    require(len(shards)==21 and set(shards)=={p.name for p in w.glob("rows_*.jsonl")}
            and len(ledger.splitlines())==24192,"ledger size")
    if not replay:
        with (w/"scored.jsonl").open("xb") as f:
            f.write(ledger)
        write(w/"shards.json",dict(shards=shards))
        return
    require(read(w/"shards.json")==dict(shards=shards) and ledger==(w/"scored.jsonl").read_bytes(),
            "source scores")
    stats = {k:{t:v["paired"][k]["ci"][1] for t,v in tasks.items()} for k in PRIMARY}
    decisions = {k:all(x<0 for x in v.values()) for k,v in stats.items()}
    config = read(__import__("data22").HERE/"workflow.json")
    write(w/"science.json",dict(level="offline",metrics=config["metrics"],tasks=tasks,
          score_sha256=sha(w/"scored.jsonl"),statistics=stats,decisions=decisions))
    print("paired replay",len(shards),len(exp["expected_ids"]),decisions)
