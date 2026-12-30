"""Independent V1.8 numerical replay. No project imports, training, control or writes."""
from collections import Counter
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError("assertions required")

W = Path(sys.argv[1]).resolve()
assert W.name == "sim18_semantic_01_verify"
OLD = W.parent/"sim17_matched_01"
SRC = Path("experiments/v1.8")
read = lambda p: json.loads(p.read_bytes())
sha = lambda b: hashlib.sha256(b).hexdigest()
config = read(SRC/"configs/v18.json")
science = read(W/"science.json")
priority = read(W/"priority.json")
training = read(W/"training.json")
assert training["fruit"] == priority
assert (training["heads"],training["steps"]) == (126,100800)
assert science["seeds"] == list(range(261270,261277))
assert (science["bootstrap_seed"],science["bootstrap"]) == (261285,4000)
paper = (W/"publish/reports/v1.8/V18.md").read_text(encoding="utf8")
appendix = (W/"publish/reports/v1.8/V18_tables.md").read_text(encoding="utf8")
inputs = (W/"input.jsonl").read_bytes()
old_inputs = (OLD/"input.jsonl").read_bytes()
assert sha(old_inputs) == config["input17"]
roster = list(map(json.loads,inputs.splitlines()))
assert len(roster) == 19071 and sum(r["loop"] for r in roster)==75
for a,b in zip(roster,map(json.loads,old_inputs.splitlines()),strict=True):
    assert dict(a,loop=b["loop"]) == b and (b["loop"] or not a["loop"])
ledger = (W/"scored.jsonl").read_bytes()
assert sha(ledger)==science["score_sha256"]
shards = read(W/"shards.json")["shards"]
assert len(shards)==21
cohort = read(W/"cohort.json")["experiment"]
assert cohort["run_id"] == W.name and cohort["input_sha256"]==sha(inputs)
rows = list(map(json.loads,ledger.splitlines()))
assert len(rows)==50211 and len({r["id"] for r in rows})==50211
assert [r["id"] for r in rows]==cohort["expected_ids"]
assert all(r["status"]=="ok" and r["run_id"]==W.name and r["input_sha256"]==cohort["input_sha256"]
           and 0<=r["score"]<=10000 for r in rows)
nextrow=iter(rows)
joined=hashlib.sha256()
totals=Counter()
maximum=0.
primary="calibrated_d calibrated_reject tracking recovery recovery_kine recovery_pose recovery_joint recovery_history".split()
assert read(SRC/"workflow.json")["hypotheses"]==primary
verdict=dict.fromkeys(primary,True)
methods="linear_goal kine adaptive no_pose no_joint no_history".split()
cases="slew slew_wave p120 p120_wave p240 p240_wave".split()
sources="d visual blank quarter reject rank calibrated".split()
prob_keys={"reject":"prob","rank":"raw","calibrated":"cal"}
assert config["controllers"]==methods and config["cases"]==cases and config["sources"]==sources

def close(actual,expected,eps=1e-8):
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    np.testing.assert_allclose(actual,expected,rtol=0,atol=eps)

def score(key,value,kind):
    global maximum
    row=next(nextrow)
    assert row["id"]==key, (key,row["id"])
    maximum=max(maximum,abs(row["score"]-float(value)))
    assert np.isfinite(value) and maximum<1e-8
    totals[kind]+=1

def mm(x):
    assert x.shape[-2:]==(2,3)
    return np.sqrt(np.max(np.sum(x*x,axis=-1),axis=-1))*1000

def middle(n,m):
    return np.floor((np.arange(m)+.5)*n/m).astype("i8")

def check_interval(x,ref,panel=False):
    assert x.ndim==2 and x.shape[0]==7
    m=x.shape[1]
    # Explicit indexing in independent blocks instead of the official weighted matrix products.
    s,t=np.random.SeedSequence(261285).spawn(2)
    i=np.random.default_rng(s).integers(7,size=(4000,7))
    j=np.random.default_rng(t).integers(m,size=(4000,m))
    boot=np.concatenate([x[a[:,:,None],b[:,None,:]].mean((1,2))
                         for a,b in zip(np.split(i,40),np.split(j,40))])
    lo,hi=np.percentile(boot,[2.5,97.5])
    close([x.mean(),lo,hi],[ref["diff"],*ref["ci"]])
    if not panel:
        close(x.mean(1),ref["seeds"])
        close(np.percentile(x.mean(0)[j].mean(1),[2.5,97.5]),ref["episode_ci"])
        close([x.mean(0).min(),x.mean(0).max(),x.mean(0)[0]],[ref["best"],ref["worst"],ref["first"]])
        totals["pairs"]+=1
    else:
        totals["fruit_ci"]+=1
    label=f'{ref["diff"]:+.3f} [{ref["ci"][0]:+.3f}, {ref["ci"][1]:+.3f}]'
    assert label in (paper if panel else appendix),label
    return hi

def annotations(dom,truth,original):
    aux=priority[dom]
    assert [aux["n"],aux["valid"],aux["side"]]==[32,31,32]
    labels=config["annotation"][dom]
    assert len(labels)==32 and labels.count(None)==1
    chosen=middle(len(truth),32)[[v is not None for v in labels]]
    for item in labels:
        if item is not None:
            label,x,y,u,v=item
            assert label in ("apple","pear","banana","grape")
            assert max(abs(x-u),abs(y-v))>=8 and min(x,u,y,v)>=4 and max(x,u)<=316 and max(y,v)<=176
    with np.load(W/"fruit.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(chosen,f[dom+"_ids"])
        np.testing.assert_array_equal(truth[chosen].reshape(31,6),f[dom+"_truth"])
        pred=f[dom+"_pred"]
    assert pred.shape==(7,4,31,6) and np.isfinite(pred).all()
    np.testing.assert_array_equal(pred[:,0],original[:,chosen])
    z=pred.reshape(7,4,31,2,3)
    costs=mm(z-truth[chosen])
    motion=mm(z-z[:,0:1])
    totals["fruit"]+=costs.size
    close(costs[:,0].mean(),aux["base"])
    for k,key in enumerate(("object","background","swap"),1):
        ref=aux["edits"][key]
        close([costs[:,k].mean(),motion[:,k].mean()],[ref["mean"],ref["move"]])
        check_interval(costs[:,k]-costs[:,0],ref,True)
    check_interval(costs[:,1]-costs[:,2],aux["contrast"],True)
    print("fruit",dom,"IDs, truth, prediction baseline, scores, edits and 4 CIs",costs.size)

def gate_counts(p,q,d,record):
    hit=p>=.60
    good=q<d
    bad=q>d
    assert [p.size,hit.sum(),good.sum(),bad.sum(),(hit&good).sum(),(hit&bad).sum()]==[
        record[k] for k in ("n","accepted","good","bad","good_accepted","bad_accepted")]
    auc=[]
    for values,wins in zip(p,good):
        delta=values[wins][:,None]-values[~wins][None,:]
        assert delta.size
        auc.append(((delta>0)+.5*(delta==0)).mean())
    close([p.mean(),np.mean(auc),np.mean((p-good)**2)],
          [record[k] for k in ("forecast","auc","brier")],1e-12)
    totals["auc"]+=1
    totals["opportunities"]+=p.size
    totals["fired"]+=int(hit.sum())

for task,n,n_sim,prior_size,count in (("blocks",72,99,32,18),("fruit",129,100,56,31),("buttons",107,132,47,26)):
    result=science["tasks"][task]
    assert (result["real_n"],result["sim_n"],result["loop_n"])==(n,n_sim,count)
    sub=middle(prior_size,count)
    take=middle(n,prior_size)[sub]
    truth={}
    origin={}
    forecasts={d:[] for d in ("real","sim")}
    endpoints={d:[] for d in forecasts}
    visuals={d:[] for d in forecasts}
    stats=[]
    for dom,tag,size in (("real","real_check",n),("sim","new_check",n_sim)):
        part=[r for r in roster if r["task"]==task and r["fold"]==tag]
        with np.load(f"v05/cache/{task}_{tag}.npz",allow_pickle=False) as f:
            length=f["sizes"]
            assert len(length)==size and np.all(length>20)
            ix=np.r_[0,np.cumsum(length[:-1])]+np.random.default_rng(261279).integers(length-20)
            assert np.all(ix+20<length.cumsum())
            state=f["x"][ix[:,None]+np.arange(21)][...,[0,1,2,7,8,9]].astype("d")
        np.testing.assert_array_equal(ix,[r["row"] for r in part])
        if dom=="real":
            np.testing.assert_array_equal(take,np.flatnonzero([r["loop"] for r in part]))
            sign=np.array([r["sign"] for r in part])[take]
            initial=state[take,0].reshape(count,2,3)
        origin[dom]=ix
        # Exact interpolation via integer time fractions at the 30 Hz scoring clock.
        index,remainder=np.divmod(2*np.arange(1,31),3)
        truth[dom]=(state[:,index]+(state[:,np.minimum(index+1,20)]-state[:,index])*
                    (remainder/3.)[None,:,None]).reshape(-1,30,2,3)
    for seed in range(261270,261277):
        tag=f"{task}_{seed}"
        piece=W/f"rows_{tag}.jsonl"
        payload=piece.read_bytes()
        assert sha(payload)==shards[piece.name]
        joined.update(payload)
        with np.load(W/f"goals_{tag}.npz",allow_pickle=False) as g, np.load(OLD/f"goals_{tag}.npz",allow_pickle=False) as old:
            for dom in forecasts:
                key=dom+"_"
                np.testing.assert_array_equal(g[key+"rows"],origin[dom])
                for name in ("d","visual","blank","quarter","reject","prob"):
                    np.testing.assert_array_equal(g[key+name],old[key+name])
                d,v,q=(g[key+k] for k in ("d","visual","quarter"))
                close(q,(3*d+v)/4,1e-13)
                if dom=="real":
                    goal=d[take]
                visuals[dom].append(v)
                probabilities={}
                for name,suffix in prob_keys.items():
                    prob=probabilities[name]=g[key+suffix]
                    assert prob.shape==origin[dom].shape and np.all((0<=prob)&(prob<=1))
                    np.testing.assert_array_equal(g[key+name],np.where(prob[:,None]>=.6,q,d))
                assert np.all(np.diff(probabilities["calibrated"][np.argsort(probabilities["rank"])])>=0)
                forecasts[dom].append(probabilities)
                errors={name:mm(g[key+name].reshape(-1,2,3)-truth[dom][:,-1]) for name in sources}
                endpoints[dom].append(errors)
                for i in range(len(d)):
                    for name in sources:
                        score(f"{tag}_goal_{dom}_{i:03d}_{name}",errors[name][i],"offline")
        with np.load(W/f"loop_{tag}.npz",allow_pickle=False) as z, np.load(OLD/f"loop_{tag}.npz",allow_pickle=False) as old:
            p,c,u,gains=z["pos"],z["cmd"],z["drive"],z["gain"]
            assert p.shape==c.shape==u.shape==(count,6,6,30,2,3)
            assert gains.shape==(count,6,6,3) and np.all((0<=gains)&(gains<=1))
            assert np.all(gains[:,0]==0) and np.all(gains[:,1]==1)
            totals["gain_count"]+=gains.size
            np.testing.assert_array_equal(z["real_rows"],origin["real"][take])
            np.testing.assert_array_equal(z["sign"],sign)
            np.testing.assert_array_equal(z["start_xyz"],initial)
            close(z["d_goal"],goal,1e-5)
            assert not z["qvel"].any()
            for field in ("baseline_cmd","baseline_pos"):
                np.testing.assert_array_equal(z[field],old[field])
            for field in ("pos","cmd","drive","injection","qvel","timer_ms","ik","caps"):
                np.testing.assert_array_equal(z[field][:,:2,:2],old[field][np.ix_(sub,[0,2],[6,8])])
            reuse=np.zeros((count,6,6),bool)
            reuse[:,:2,:2]=True
            np.testing.assert_array_equal(z["reused"],reuse)
            assert np.all(c[:,:,:,:8]==c[:,:1,:1,:8])
            assert np.all(p[:,:,:,:8]==p[:,:1,:,:8])
            assert np.all(p[:,:,1::2,:4]==p[:,:,::2,:4])
            previous=np.broadcast_to(initial[:,None,None,None],u[:,:,:,:1].shape)
            previous=np.concatenate((previous,u[:,:,:,:-1]),axis=3)
            beta=.65+.30*np.sin(2*np.pi*(np.arange(1,31)[None,:]/15+np.arange(6)[:,None]//2/3))
            close(u,previous+beta[...,None,None]*(c-previous),1e-12)
            injected=np.zeros_like(p)
            wave=.02*np.sin(np.arange(1,17)*np.pi/8)
            injected[:,:,1::2,4:20,0,1]=sign[:,None,None,None]*wave
            injected[:,:,1::2,4:20,1,1]=-sign[:,None,None,None]*wave
            close(z["injection"],injected,1e-12)
            reference=mm(p-truth["real"][take,None,None])
            target=np.array([0,0,2,2,4,4])
            residual=mm(p-p[:,:,target])
            drift=mm(c[:,:,:,-10:]-c[:,:,target,-10:]).mean(-1)
            stats.append(dict(mean=reference.mean(-1),end=reference[...,-1],arrival=residual[...,7],
                              follow=mm(p-c).mean(-1),residual=residual[...,-10:].mean(-1),drift=drift,
                              ik=z["ik"],caps=z["caps"],timer=z["timer_ms"],gain=gains))
            for i,trial in zip(take,stats[-1]["mean"]):
                for a,name in enumerate(methods):
                    for b,case in enumerate(cases):
                        score(f"{tag}_loop_{i:03d}_{name}_{case}",trial[a,b],"loop")
    pairs={}
    for dom,prefix in (("real",""),("sim","sim_")):
        e={key:np.stack([sample[key] for sample in endpoints[dom]]) for key in sources}
        prob={key:np.stack([sample[key] for sample in forecasts[dom]]) for key in prob_keys}
        for key in sources:
            close(e[key].mean(),result["goals"][dom][key])
        for key in prob:
            gate_counts(prob[key],e["quarter"],e["d"],result["gate"][dom][key])
        for lhs,rhs in (("visual","d"),("rank","d"),("calibrated","d"),("calibrated","reject"),("calibrated","rank")):
            pairs[prefix+lhs+"_"+rhs]=e[lhs]-e[rhs]
        good=e["quarter"]<e["d"]
        pairs[prefix+"brier"]=(prob["calibrated"]-good)**2-(prob["rank"]-good)**2
        if task=="fruit":
            annotations(dom,truth[dom][:,-1],np.stack(visuals[dom]))
    matrices={k:np.stack([v[k] for v in stats]) for k in stats[0]}
    for i,method in enumerate(methods):
        for j,case in enumerate(cases):
            cell=result["sets"][method][case]
            trial={k:v[:,:,i,j] for k,v in matrices.items()}
            assert cell["count"]==7*count
            for k in ("mean","end","arrival","follow","residual","drift","gain"):
                close(cell[k],trial[k].mean())
            for k in ("caps","ik"):
                assert cell[k]==trial[k].sum()
            close(np.percentile(trial["timer"],95),cell["p95_ms"])
            close(np.percentile(trial["mean"].mean(0),95),cell["p95"])
            totals["cells"]+=1
    for idx,suffix in ((0,""),(1,"_kine"),(3,"_pose"),(4,"_joint"),(5,"_history")):
        for metric,title,cases0 in (("mean","tracking",[0,2,4]),("drift","drift",[1,3,5]),("residual","recovery",[1,3,5])):
            gap=matrices[metric][:,:,2]-matrices[metric][:,:,idx]
            pairs[title+suffix]=gap[:,:,cases0].mean(-1)
            if metric=="residual":
                for k in range(3):
                    pairs[f"recovery{k*120}"+suffix]=gap[:,:,1+2*k]
    assert len(pairs)==42 and set(pairs)==set(result["paired"])
    for key,values in pairs.items():
        record=result["paired"][key]
        high=check_interval(values,record)
        if key in primary:
            close(high,science["statistics"][key][task])
            verdict[key]&=bool(high<0)
    print(task,"42 contrasts and 36 cells matched; recovery delta (mm) by phase",
          [round(float(pairs[f"recovery{k}"].mean()),5) for k in (0,120,240)])
assert next(nextrow,None) is None and joined.hexdigest()==science["score_sha256"]
assert verdict==science["decisions"]
expected=dict(offline=31311,loop=18900,fruit=1736,fruit_ci=8,pairs=126,cells=108,
              gain_count=56700,auc=18,opportunities=13419)
assert all(totals[k]==v for k,v in expected.items()),totals
print("Independent replay PASS",dict(totals),"max. ledger error (mm)",maximum)
print("Primary decisions",verdict)
