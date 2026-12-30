"""Exploratory speed standardisation and independent two-domain bootstrap."""
import sys,json
from pathlib import Path
import numpy as np
w=Path(sys.argv[1])
prior=json.loads((w/"priority.json").read_bytes())
hist=w
def dist(v):
    return np.sqrt((v.reshape(-1,2,3)**2).sum(-1).max(-1))*1000
for task in ("blocks","fruit","buttons"):
    err,speed={},{}
    for dom,tag in (("sim","new_check"),("real","real_check")):
        with np.load(f"v05/cache/{task}_{tag}.npz",allow_pickle=False) as z:
            length=z["sizes"]
            ix=np.r_[0,np.cumsum(length[:-1])]+np.random.default_rng(261279).integers(length-20)
            state=z["x"][ix].astype(float)
            target=z["x"][ix+20][:,[0,1,2,7,8,9]].astype(float)
        speed[dom]=dist(state[:,[26,27,28,33,34,35]]*20.)
        items=[]
        for seed in range(261270,261277):
            with np.load(hist/f"goals_{task}_{seed}.npz",allow_pickle=False) as f:
                np.testing.assert_array_equal(f[dom+"_rows"],ix)
                items.append(dist(f[dom+"_visual"]-target)-dist(f[dom+"_d"]-target))
        err[dom]=np.stack(items)
    cut=np.percentile(np.r_[speed["real"],speed["sim"]],[100/3,200/3])
    print(task,"cut",cut)
    masks={k:np.searchsorted(cut,a,side="right") for k,a in speed.items()}
    samples=np.random.SeedSequence(261285).spawn(3)
    def counts(n,r):
        a=np.random.default_rng(r).integers(n,size=(4000,n))
        c=np.zeros((4000,n))
        np.add.at(c,(np.arange(4000)[:,None],a),1)
        return c/n
    weights=counts(7,samples[0])
    def paired(m,counts):
        return ((weights@m)*counts).sum(1)
    observed=np.diff([err[k].mean() for k in ("real","sim")])[0]
    score=paired(err["sim"],counts(err["sim"].shape[1],samples[1]))-paired(err["real"],counts(err["real"].shape[1],samples[2]))
    limits=np.percentile(score,[2.5,97.5])
    np.testing.assert_allclose([observed,*limits],[prior[task]["domain"]["diff"],*prior[task]["domain"]["ci"]],rtol=0,atol=1e-8)
    print("unadjusted",observed,limits)
    seeds=np.random.SeedSequence(261295).spawn(7)
    weights=counts(7,seeds[0])
    rates=[]
    boots=[]
    for i in range(3):
        a,b=[err[k][:,masks[k]==i] for k in ("sim","real")]
        print(i,a.shape[1],b.shape[1],"means",a.mean(),b.mean())
        assert min(a.shape[1],b.shape[1])>0
        rates.append(a.mean()-b.mean())
        boots.append(paired(a,counts(a.shape[1],seeds[i*2+1]))-paired(b,counts(b.shape[1],seeds[i*2+2])))
    print("equal strata",np.mean(rates),np.percentile(np.mean(boots,axis=0),[2.5,97.5]))
