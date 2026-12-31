"""Train the paired small supervision heads only. INTACT is a separate no-update probe."""
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import bridge21
from data22 import CFG, SEEDS, TASKS, WINDOWS, S, load, read, save, sha, subset, write
from ports211 import require

BRANCHES = ("R","A","E")
VIEWS = ("full","no_wrist","no_vision","no_history")


class Heads(nn.Module):
    """Three H-JEPA transitions. All normalization is fixed before fitting."""
    def __init__(self, high):
        super().__init__()
        planner = high.model86()
        self.context = nn.Linear(96,215)
        self.visual = nn.Linear(248,96)
        self.encoder = planner.encode
        self.transitions = planner.predict[:3]
        self.appearance = nn.Linear(96,36)
        self.tracks = nn.Linear(96,10)
        self.goal = nn.Sequential(nn.Linear(106,48),nn.SiLU(),nn.Linear(48,14))
        self.motor = nn.Sequential(nn.Linear(96+42,64),nn.SiLU(),nn.Linear(64,70))

    def forward(self,x):
        z = self.visual(x[:,96:])
        rep = self.encoder(torch.cat([self.context(x[:,:96]),z,x[:,26:96]],1))
        ys = []
        for step in self.transitions:
            z = z+step(torch.cat([z,rep],1))
            ys.append(z)
        h = torch.stack(ys,1)
        rel = self.tracks(h)
        sg = self.goal(torch.cat([h,rel],-1))
        pkt = self.motor(torch.cat([rep,sg.flatten(1)],1))
        return dict(hidden=h,visual=self.appearance(h),rel=rel,sg=sg.view(-1,3,2,7),
                    packet=pkt.view(-1,5,2,7))


def features(z):
    factors = dict(sg=S,packet=S,rel=.1)
    return {k:torch.as_tensor(v/factors.get(k,1.),dtype=torch.float32)
            for k,v in z.items() if k!="visible"}


def losses(pred,truth):
    f = lambda k:F.smooth_l1_loss(pred[k],truth[k])
    mask = truth["mask"]
    r = F.smooth_l1_loss(pred["rel"],truth["rel"],reduction="none")
    relation = (mask*r).sum()/mask.sum().clamp_min(1.)
    return f("sg")+f("packet")+.2*f("visual")+.2*relation


def setup():
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and not torch.cuda.is_initialized()
            and torch.get_num_threads()==1 and os.nice(0)>=10, "CPU boundary")
    require(CFG["steps"]==400 and CFG["pretrain"]==200 and CFG["batch"]==256
            and CFG["horizons20"]==[2,10,20] and CFG["horizons30"]==[3,15,30],"budget")
    torch.use_deterministic_algorithms(True)
    return bridge21.kernels()[:2]


def intervention(x,key):
    require(key in VIEWS,"view")
    if key=="full":
        return x
    z = x.clone()
    cut = {"no_wrist":(168,312),"no_vision":(96,344),"no_history":(26,96)}[key]
    z[:,slice(*cut)] = 0
    return z


@torch.no_grad()
def predict(net,x):
    out = {}
    for key in VIEWS:
        p = net(intervention(x,key))
        for k in (("sg","packet","rel") if key=="full" else ("sg",)):
            out[key+"_"+k] = p[k].numpy()*(.1 if k=="rel" else S)
    return out


def schedule(seed,domain,steps):
    rng = np.random.default_rng([seed,domain,22])
    m = 12*WINDOWS
    draws = steps*CFG["batch"]
    return np.concatenate([rng.permutation(m) for _ in range((draws+m-1)//m)])[:draws].reshape(steps,-1)


def fingerprint(t):
    return bridge21.digest(np.ascontiguousarray(t).tobytes())


def run(w,task,seed,replay=False):
    require(task in TASKS and seed in SEEDS,"unit")
    high,_ = setup()
    data = load(w/(task+".npz"))
    tag = f"{task}_{seed}"
    test = features(subset(data,"real_check"))["obs"]
    streams = [schedule(seed,0,400),schedule(seed,1,200)]
    fits = [features(subset(data,d)) for d in ("real_fit","new_fit")]
    versions,outputs = {},{}
    for arm in ("A","E"):
        torch.manual_seed(seed)
        model = Heads(high)
        start = bridge21.signature(model)
        if not replay:
            optim = torch.optim.AdamW(model.parameters(),lr=CFG["lr"],weight_decay=CFG["wd"],foreach=False)
        # There is no sim indexing or fitted source statistic in the A path.
        for stage in range(2):
            key = "R" if arm=="A" and stage==0 else arm
            sim = int(arm=="E" and stage==0)
            lower = stage*200 if arm=="A" else 0
            ix = streams[sim][lower:lower+200]
            if not replay:
                block = []
                for row in torch.from_numpy(ix):
                    y = {k:t.index_select(0,row) for k,t in fits[sim].items()}
                    optim.zero_grad(set_to_none=True)
                    loss = losses(model(y["obs"]),y)
                    loss.backward()
                    optim.step()
                    block.append(loss.item())
                require(len(block)==200 and np.isfinite(block).all(),"training divergence")
            if arm=="E" and stage==0:
                continue
            dest = w/(tag+"_"+key+".pt")
            cnt = 400 if key=="A" else 200
            real_ids = streams[0][:cnt]
            desc = dict(initial=start,parameters=sum(p.numel() for p in model.parameters()),
                        steps=200 if key=="R" else 400,real=int(real_ids.size),sim=51200 if arm=="E" else 0,
                        real_stream=fingerprint(real_ids),sim_stream=fingerprint(streams[1]) if arm=="E" else None,
                        prefix=fingerprint(real_ids[:200]),unique_real=len(np.unique(real_ids//WINDOWS)),
                        unique_sim=len(np.unique(streams[1]//WINDOWS)) if arm=="E" else 0)
            if not replay:
                with dest.open("xb") as f:
                    torch.save(model.state_dict(),f)
            else:
                model.load_state_dict(torch.load(dest,map_location="cpu",weights_only=True),strict=True)
            desc.update(terminal=bridge21.signature(model),sha=sha(dest))
            versions[key] = desc
            for k,v in predict(model,test).items():
                outputs[key+"_"+k] = v
    require(len({r["initial"] for r in versions.values()})==1 and
            len({r["terminal"] for r in versions.values()})==3 and
            len({r["prefix"] for r in versions.values()})==1 and
            all(r["unique_real"]==12 for r in versions.values()) and
            versions["R"]["real_stream"]==versions["E"]["real_stream"]
            and versions["E"]["unique_sim"]==12 and not torch.cuda.is_initialized(),"unpaired")
    record = dict(task=task,seed=seed,updates=800,models=versions)
    model_path = w/(tag+".json")
    dest = w/(tag+".npz")
    if replay:
        stored = load(dest)
        require(record==read(model_path) and set(stored)==set(outputs) and
                all(np.array_equal(stored[k],v) for k,v in outputs.items()),"prediction replay")
    else:
        save(dest,outputs)
        write(model_path,record)
        print(tag,"800 steps, 3 checkpoints, same real stream",versions["R"]["prefix"])
    return record


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
