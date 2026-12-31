"""CPU-only wiring probe for the project's H-JEPA and the pinned INTACT core.

Three tasks, two training domains, two trajectories in each cell. Uses measured
EE increments as action proxies. The exported tensor is never sent to a device.
No checkpoints, optimizer, labels from evaluation folds or upstream run scripts.
"""
import hashlib
import json
import os
from pathlib import Path
from types import ModuleType

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PRIOR = ROOT/".sim-work/runs/sim20_interface_01_verify"
TASKS = ("blocks","fruit","buttons")
FOLDS = ("real_fit","new_fit")
PINS = {
    "hjepa86.py":"554d47ec071c80d8809209aefb13006714bca8833d9d1cf12b9fae854b0a8aec",
    "original90.py":"6e480f0fb346c9e47bb53ef6009616bf1c8adb2086f24ce4a1afbf41dd159dc7",
}
SEED = 261270
HORIZONS = (5,10,20,35)
EE = np.array([.25,.25,.25,1.,1.,1.,5.]*2)
INC = np.array([.01,.01,.01,.1,.1,.1,.25]*2)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_file(path, expected):
    require(path.resolve()==path and path.is_file(),"missing or indirect upstream dependency")
    payload = path.read_bytes()
    require(digest(payload)==expected,"network dependency drift "+path.name)
    return payload


def kernels():
    """No changes to sys.path, cwd, source, weights or persistent thread limits."""
    configured = json.loads((ROOT/"configs/v01.json").read_bytes())["main"]
    base = Path(os.path.expandvars(configured)).expanduser()
    require(base.is_absolute() and base.resolve()==base,"main project root")
    modules = []
    for name,h in PINS.items():
        path = base/"src"/name
        code = verify_file(path,h)
        mod = ModuleType("sim21_"+path.stem)
        mod.__file__ = str(path)
        # The V0.6 script sets its CLI thread defaults at import time. Torch
        # and NumPy already run at one thread. Restore all settings on return.
        names = ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS")
        old = {k:os.environ.get(k) for k in names}
        try:
            exec(compile(code,str(path),"exec"),mod.__dict__)
        finally:
            for key,val in old.items():
                if val is None:
                    os.environ.pop(key,None)
                else:
                    os.environ[key] = val
        modules.append(mod)
    high,low = modules
    low.AUTHOR = base/low.AUTHOR
    for name,h in low.FILES.items():
        verify_file(low.AUTHOR/name,h)
    low.check90()
    return high,low,{**PINS,**low.FILES}


def window(x, sizes, ix, obs, task, episode):
    """Five causal measurements ending now, then seven future teacher chunks."""
    require(task in TASKS and episode in (0,1) and len(ix)==768 and x.shape==(sum(sizes),52),
            "fit window scope")
    group = np.arange(64)+64*episode
    subset = ix[group]
    ends = sizes.cumsum()
    seq = np.searchsorted(ends,subset,side="right")
    require(np.all(seq==seq[0]) and seq[0]<len(ends) and np.all(np.diff(subset)>0)
            and len(set(obs.episode[group]))==1,"crossed episode")
    end = ends[seq[0]]
    start = end-sizes[seq[0]]
    eligible = subset[(subset>=start+4)&(subset+35<end)]
    require(len(eligible)>0,"short episode")
    now = eligible[len(eligible)//2]
    at = now+np.arange(8)*5
    rows = at[:,None]+np.arange(-4,1)
    # Camera features are sampled more sparsely than the proprioceptive clock.
    # Use last observed frame only. Never round forward to the nearest image.
    found = np.searchsorted(subset,at,side="right")-1
    cameras = group[found]
    age = at-ix[cameras]
    require(found.min()>=0 and rows.min()>=start and rows.max()<end and age.min()>=0
            and age[0]==0 and np.allclose(obs.seconds[cameras,-1]*20,ix[cameras]-start+2,
                                          rtol=0,atol=1e-7),"camera or robot clock")
    fresh = age<=10
    slots = obs.objects[cameras].copy()
    slots[~fresh] = 0.
    require(not slots[slots[:,:,0]==0].any(),"missing object mask")
    state = x[rows]
    # EE14, aligned q12, and two observed jaw increments. The previous five
    # increments are measured feedback, not a record of issued commands.
    robot = np.concatenate([state[...,:14]/EE,state[...,14:26],
                            state[...,[32,39]]/.25],axis=-1)
    previous = state[...,26:40]/INC
    task_id = np.eye(3)[[TASKS.index(task)]*8]
    context = np.column_stack((robot.reshape(8,140),previous.reshape(8,70),
                               task_id,fresh,np.minimum(age,11)/10))
    out = dict(context=context.clip(-5,5),objects=slots.clip(-5,5),
               motion=previous.clip(-5,5),fresh=fresh)
    require(context.shape==(8,215) and all(np.isfinite(v).all() for v in out.values()),
            "nonfinite training observation")
    return {k:v.astype(np.float32) for k,v in out.items()}


def batch():
    from train20 import observation,cache,upstream
    meta,_ = upstream()
    seq = []
    for task in TASKS:
        for fold in FOLDS:
            data = cache(task,fold,meta)
            ix,obs = observation(PRIOR,task,fold,data)
            require(obs.episode[0]!=obs.episode[64],"duplicate bridge episode")
            for episode in range(2):
                seq.append(window(data["x"],data["sizes"],ix,obs,task,episode))
    return {k:np.stack([r[k] for r in seq]) for k in seq[0]}


def initial(sequence):
    """The planner and inverse model can see only the observation at index 0."""
    return tuple(sequence[k][:,0].clone() for k in ("context","objects","motion"))


def network(high,low):
    import torch
    from torch import nn

    class Combined(nn.Module):
        def __init__(self):
            super().__init__()
            self.planner = high.model86()
            self.core = low.build90(70,False)
            # Match the upstream 192-d latent interface, replacing the image
            # encoder with a causal state + object adapter. No pretrained ViT.
            self.encode = nn.Sequential(nn.Linear(215+192,192),nn.LayerNorm(192))
            self.goal = nn.Linear(4*(96+6+4),192)

        @staticmethod
        def visual(objects):
            # Fixed per-slot projection. No future image or supervised class ID.
            return objects[...,[0,1,2,3,4,5,11,12]].flatten(-2)

        def state(self,context,objects):
            packed = torch.cat((context,objects.flatten(-2)),dim=-1)
            return self.core.projector(self.encode(packed.reshape(-1,407))).reshape(*packed.shape[:-1],192)

        def forward(self,context,objects,motion):
            # Hold vs repeat last measured velocity. Both proposals are causal.
            candidate = motion[:,-1:].expand(-1,5,14).flatten(1)
            choices = torch.stack((torch.zeros_like(candidate),candidate),1)
            pred = self.planner(context[:,None].expand(-1,2,-1),
                                self.visual(objects)[:,None].expand(-1,2,-1),choices)
            features = torch.cat((pred["pred"],pred["links"],pred["subgoals"]),dim=-1).flatten(-2)
            weights = pred["scores"][...,0].softmax(dim=1)
            target = self.goal((features*weights[...,None]).sum(1))
            z = self.state(context,objects)
            previous = motion.flatten(1)
            actions,_ = low.direct90(self.core,z,target,previous)
            return actions,target,pred,z,previous

        def losses(self,sequence,actions):
            context,objects = sequence["context"],sequence["objects"]
            feedback = sequence["motion"].flatten(-2)
            states = self.state(context,objects)
            # Only the training objective sees future actions and observations.
            total,terms = low.objective90(self.core,states,feedback[:,1:],feedback[:,:7])
            visual = self.visual(objects)
            forecast = self.planner(context[:,0],visual[:,0],feedback[:,1])["pred"]
            horizons = [t//5 for t in HORIZONS]
            mask = sequence["fresh"][:,horizons]
            require(mask.sum().item()>0,"no observed visual targets")
            error = (forecast-visual[:,horizons].detach()).square().mean(-1)
            terms["visual"] = (error*mask).sum()/mask.sum()
            terms["direct"] = nn.functional.smooth_l1_loss(actions,feedback[:,1:6])
            return total+terms["visual"]+terms["direct"],terms

    return Combined().eval()


def signature(model):
    h = hashlib.sha256()
    for item in model.state_dict().values():
        h.update(item.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def probe(high,low,sources):
    import torch
    torch.manual_seed(SEED)
    model = network(high,low)
    before = signature(model)
    seq = {k:torch.from_numpy(a) for k,a in batch().items()}
    current = initial(seq)
    actions,target,pred,z,prev = model(*current)
    require(actions.shape==(12,5,70) and pred["pred"].shape==(12,2,4,96)
            and torch.isfinite(actions).all(),"planner or action shape")
    with torch.no_grad():
        # Replace every future frame/teacher label, never just the last target.
        changed = {k:v.clone() for k,v in seq.items()}
        for field in changed.values():
            field[:,1:] = field[:,1:].flip(0)+1
        repeated = model(*initial(changed))[0]
        require(torch.equal(actions,repeated),"future leakage")
        context,objects,motion = current
        removed = model(context,torch.zeros_like(objects),motion)[0]
        neutral = context.clone()
        neutral[:,140:210] = 0
        neutral[:,26:140:28] = 0
        neutral[:,27:140:28] = 0
        no_history = model(neutral,objects,torch.zeros_like(motion))[0]
        no_target,_ = low.direct90(model.core,z,z,prev)
        copy,_ = low.direct90(model.core,z,target,prev,mode="copy")
        require(torch.equal(actions[:,0],copy[:,0]),"first action depends on recursive future")
        def effect(other):
            value = float((actions-other).abs().max())
            require(np.isfinite(value) and value>0,"unused input path")
            return value
        effects = dict(image_effect=effect(removed),history_effect=effect(no_history),
                       goal_effect=effect(no_target),rollout_effect=effect(copy))
    total,terms = model.losses(seq,actions)
    require(torch.isfinite(total),"nonfinite objective")
    # Prove action loss alone trains the hierarchical path. A gradient on
    # the auxiliary visual objective would not suffice.
    links = (pred["pred"],pred["links"],pred["subgoals"],pred["scores"])
    grads = torch.autograd.grad(terms["direct"],links,retain_graph=True)
    norms = {k:float(g.norm()) for k,g in zip(("latent","links","subgoals","scores"),grads)}
    total.backward()
    parts = dict(planner=model.planner,core=model.core,actor=model.core.intent_actor,
                 dynamics=model.core.predictor,goal=model.goal,observation=model.encode)
    for name,part in parts.items():
        finite = [p.grad.detach() for p in part.parameters() if p.grad is not None]
        require(finite and all(torch.isfinite(g).all() for g in finite),"invalid gradient "+name)
        norms[name] = float(sum(g.square().sum() for g in finite).sqrt())
    require(all(np.isfinite(v) and v>0 for v in norms.values()),"missing action gradient")
    require(signature(model)==before,"parameter or buffer mutation")
    def count(component):
        return sum(p.numel() for p in component.parameters())
    counts = dict(planner=count(model.planner),core=count(model.core),
                  adapters=count(model.goal)+count(model.encode))
    return dict(episodes=12,per_cell=2,tasks=list(TASKS),folds=list(FOLDS),updates=0,seed=SEED,
                parameters=counts,action_shape=list(actions.reshape(12,5,5,14).shape),
                pred_shape=list(pred["pred"].shape),horizons=list(HORIZONS),
                stale=int((seq["fresh"]==0).sum()),future_max=0.,gradients=norms,
                losses={k:float(v.detach()) for k,v in dict(terms,total=total).items()},
                source_sha=sources,initial=before,action_sha=digest(actions.detach().numpy().tobytes()),
                input_sha=digest(b"".join(seq[k].numpy().tobytes() for k in sorted(seq))),**effects)


def measure():
    import torch
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and not torch.cuda.is_initialized()
            and torch.get_num_threads()==1 and os.nice(0)>=10,"CPU-only probe")
    high,low,sources = kernels()
    with torch.random.fork_rng(devices=[]):
        report = probe(high,low,sources)
    require(not torch.cuda.is_initialized() and torch.get_num_threads()==1,"CPU drift")
    return report


if __name__=="__main__":
    print(json.dumps(measure(),sort_keys=True,allow_nan=False))
