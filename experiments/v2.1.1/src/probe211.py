"""Paired, read-only signal audit. No dispatch, fitted weights, optimization or hardware."""
import ast
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch

import bridge21 as prior
from ports211 import (require, SCALE, DELTA, feedback, history, jaw, pose, slots,
                      right_goal, decode, resample)

ROOT = prior.ROOT
HERE = Path(__file__).resolve().parents[1]
CFG = json.loads((HERE/"configs/v211.json").read_bytes())
MAIN = Path(os.path.expandvars(json.loads((ROOT/"configs/v01.json").read_bytes())["main"])).expanduser()
NPZ = MAIN/"cache/v055c/train00.npz"
OLD = ROOT/".sim-work/runs/sim21_scale_01/bridge.json"


def sources():
    require(MAIN.resolve()==MAIN and os.environ["CUDA_VISIBLE_DEVICES"]==""
            and torch.get_num_threads()==1 and not torch.cuda.is_initialized() and os.nice(0)>=10,
            "CPU-only contract")
    prior.verify_file(OLD, CFG["bridge"])
    prior.verify_file(NPZ, CFG["main_cache"])
    return {k:prior.verify_file(MAIN/"src"/(k+".py"),h) for k,h in CFG["sources"].items()}


def functions(code, names, **context):
    """Run only the named upstream pure functions. Exclude I/O, drivers and CLI."""
    ns = dict(np=np, Rotation=Rotation, require=require, **context)
    body = [f for f in ast.parse(code).body if isinstance(f,ast.FunctionDef) and f.name in names]
    require({f.name for f in body}==set(names), "missing upstream functions")
    exec(compile(ast.Module(body=body,type_ignores=[]),"<verified>", "exec"),ns)
    return SimpleNamespace(**{k:ns[k] for k in names})


def readers(code):
    w = functions(code["windows62"],"_quat _mul _euler _pair encode decode".split())
    c = functions(code["calibrate65"],"_grip closure jaw_value _near history_indices resample_plan".split(),
                  JAWS=[6,13], DOMAIN_HZ={"sim":30,"real":20}, W=w)
    s = functions(code["sensor65"],["tcp","wrist","measurements"], closure=c.closure,
                  jaw_value=c.jaw_value,SCALE=SCALE[:7],DELTA=DELTA[:7])
    d = functions(code["robotdata91"],"_require previous91 normalize91 decode91".split(), SCALE=SCALE)
    return c,s,d


def worst(*arrays):
    v = max(float(np.max(abs(x))) for x in arrays)
    require(np.isfinite(v),"nonfinite")
    return v


def main_sample():
    with np.load(NPZ,allow_pickle=False) as z:
        expected = random.Random(650612).sample(range(72000000,78000000),100)[:10]
        require(np.array_equal(z["seed"],expected),"train00 membership")
        # No task scores, success filters or privileged labels. Read feedback
        # separately from the only two decision instants tested.
        return {k:z[k][:,:2] for k in ("robot","views","prev","ids","goals","skills","y")}


def main_cases(z, sensor, ds):
    x = torch.tensor(z["prev"])
    ref = torch.tensor(z["robot"][:,0,:,:14])*torch.tensor(SCALE,dtype=torch.float32)
    mu = torch.linspace(-.01,.01,14)
    sd = torch.tensor(SCALE,dtype=torch.float32)
    stats = dict(mean=mu,std=sd,absolute_mean=-mu,absolute_std=sd)
    actual = ds.previous91(dict(prev=x[:,1]),stats,ref)
    zero = ds.previous91(dict(prev=x[:,0]),stats,None)
    y = z["y"][:,0]
    residual = decode(actual.numpy(),mu.numpy(),sd.numpy(),"residual",ref.numpy())
    absolute = ds.previous91(dict(prev=x[:,1]),stats,absolute=True)
    plain = decode(absolute.numpy(),-mu.numpy(),sd.numpy(),"absolute")
    decoded = ds.decode91(actual,stats).numpy()+ref.numpy()
    for i in range(10):
        m = z["robot"][i,0]
        tcp = m[:,:14]*SCALE
        issued = z["prev"][i,0]*SCALE
        wrist = pose(tcp,"world_sim",False)
        issued_wrist = pose(issued,"world_sim",False)
        a,b = sensor.measurements(wrist,issued_wrist)
        rb,pb = feedback(tcp,issued,"issued_tcp")
        transform = worst(pose(wrist,"world_sim",True)-tcp, sensor.tcp(wrist)-tcp,
                          sensor.wrist(tcp)-wrist, sensor.tcp(issued_wrist)-issued)
        feedback_err = worst(rb-m,pb-z["prev"][i,0],a-rb,b-pb)
        issued_err = worst(z["prev"][i,1]*SCALE-y[i])
        residual_err = worst(plain[i]-y[i],residual[i]-y[i],decoded[i]-y[i],
                             zero[i].numpy()*sd.numpy()+mu.numpy())
        yield dict(transform=transform,feedback=feedback_err,issued=issued_err,decode=residual_err)


def forward(z, model, high, low):
    # Project the observed three-camera teacher twice to 192 for this wiring
    # diagnostic only. Does not load Robot92's learned visual encoding.
    x = {k:z[k][:,:1] for k in ("robot","prev","views","ids","goals")}
    last = x["prev"][:,0,-1:]*SCALE
    motion = np.diff(x["prev"][:,0,-2:],axis=1)*SCALE
    packets = [last+np.arange(1,6)[None,:,None]*v for v in (0*motion,motion)]
    h = [high.policy_input(dict(x,raw=a[:,None])) for a in packets]
    ctx, visual, action = [torch.tensor(np.stack([u[k] for u in h],axis=1),dtype=torch.float32)
                           for k in ("context","z0","action")]
    expected = np.column_stack([x["robot"].reshape(10,-1),x["prev"].reshape(10,-1),
                                x["ids"][:,0,1],x["goals"][:,0,1]])
    require(np.allclose(ctx[:,0],expected,atol=1e-6,rtol=0) and
            np.allclose(visual[:,0],x["views"].astype("f").reshape(10,96,12).mean(-1))
            and np.allclose(action[:,0],0,atol=1.e-6), "H-JEPA input mismatch")
    pred = model.planner(ctx,visual,action)
    state = model.core.projector(visual[:,0].repeat(1,2))
    previous = torch.tensor(x["prev"][:,0]).flatten(1)
    def act(sub):
        raw = torch.cat([pred["pred"],pred["links"],sub],-1).flatten(-2)
        weight = pred["scores"][...,0].softmax(1)
        goal = model.goal((raw*weight[...,None]).sum(1))
        return low.direct90(model.core,state,goal,previous)[0][:,0].view(-1,5,14)
    return pred["subgoals"],act


def gradients(z):
    high,low,_ = prior.kernels()
    torch.manual_seed(CFG["seed"])
    model = prior.network(high,low)
    before = prior.signature(model)
    sub,action = forward(z,model,high,low)
    base = action(sub)
    # Targets are seen only after proposal generation. Fixed channel scales
    # are diagnostic constants, not train-set or checkpoint normalization.
    truth = torch.tensor(z["y"][:,0]/SCALE,dtype=torch.float32)
    loss = torch.nn.functional.smooth_l1_loss(base,truth)
    via,head = torch.autograd.grad(loss,(sub,model.planner.adapter[-1].weight))
    require(torch.isfinite(head).all() and head.norm()>0, "no gradient to subgoal weights")
    with torch.no_grad():
        poisoned = {k:v.copy() for k,v in z.items()}
        for key,val in poisoned.items():
            val[:,1:] = 1
        poisoned["y"][:] = 1
        sg,mutated = forward(poisoned,model,high,low)
        alternative = mutated(sg)
        require(torch.equal(alternative,base), "future dependence")
        delta = []
        for t in range(4):
            changed = sub.clone()
            changed[:,:,t,0] += .1
            delta.append((action(changed)-base).abs().flatten(1).amax(1))
        mu = np.zeros(4)
        scale = np.array([.01,.01,.01,.1])
        val = sub[:,0].numpy()
        decoded = high.goal_adapter86(val,dict(subgoals=(mu,scale)))
        tcp = z["robot"][:,0,-1,:14]*SCALE
        goal = right_goal(decoded,tcp,high.H)
        require(np.allclose(goal["right_xyz"]-tcp[:,None,7:10],val[:,:,:3]*.01)
                and np.allclose(goal["right_closure"],val[:,:,3]*.1),"right TCP")
    require(prior.signature(model)==before, "updated tensors")
    return [dict(future=worst((base[i].detach()-alternative[i]).numpy()),
                 effects=[float(v[i]) for v in delta],
                 gradients=via[i].norm(dim=-1).amax(dim=0).tolist()) for i in range(10)]


def fit_cases(cal):
    from train20 import observation,cache,upstream
    meta,_ = upstream()
    for task in prior.TASKS:
        for fold in prior.FOLDS:
            data = cache(task,fold,meta)
            ix,obs = observation(prior.PRIOR,task,fold,data)
            for episode in range(2):
                x,sizes = data["x"],data["sizes"]
                seq = prior.window(x,sizes,ix,obs,task,episode)
                part = ix[episode*64:(episode+1)*64]
                ends = sizes.cumsum()
                i = np.searchsorted(ends,part[0],side="right")
                eligible = part[(part>=ends[i]-sizes[i]+4)&(part+35<ends[i])]
                now = int(eligible[len(eligible)//2])
                packet = x[now-4:now+5,:14].astype(float)
                hist = packet[:5]
                np.testing.assert_allclose(seq["context"][0,:140].reshape(5,28)[:,:14],
                                           (hist/prior.EE).clip(-5,5),rtol=0,atol=5.e-7)
                # Shift both clocks to a common origin four 20 Hz ticks ago.
                clock = np.arange(9)*3
                sel,valid = history(clock,clock,12,clock*0,0)
                a,b = cal.history_indices(np.arange(9)/20,.2)
                require(valid.all() and np.array_equal(a,sel) and np.array_equal(valid,b)
                        and sel.tolist()==[1,2,2,3,4],"clock")
                changed = x.copy()
                changed[now+1:] = 1
                alt = prior.window(changed,sizes,ix,obs,task,episode)
                require(all(np.array_equal(arr[0],alt[k][0]) for k,arr in seq.items()),"future")
                label = packet[4:]
                expected = cal.resample_plan(label[0],label[1:])
                result = resample(label,"supervision")
                r = lambda y: Rotation.from_euler("xyz",y.reshape(-1,7)[:,3:6])
                angle = (r(result)*r(expected).inv()).magnitude()
                domain = "sim" if fold=="new_fit" else "real"
                j = hist[:,[6,13]]
                v = jaw(j,domain)
                err = worst(v-cal.closure(j,domain),jaw(v,domain,True)-j)
                slot = slots(seq["objects"][0],True)
                require(not slot["metric_hand_valid"].any() and not slot["confidence_valid"].any()
                        and np.array_equal(slot["views"],[1,0,0]),"invented relation")
                fields = [0,1,2,6,7,8,9,13]
                yield dict(clock=0, jaw=err, future=0, angle=worst(angle),
                           linear=worst((expected-result)[:,fields]),
                           visible=int(slot["visible"].sum()),velocity=int(slot["velocity_valid"].sum()),
                           joint_lag=int(round(20*(obs.seconds[np.where(ix==now)[0][0],2]-
                                                   obs.joint_seconds[np.where(ix==now)[0][0]]))))


def audit():
    cal,sensor,ds = readers(sources())
    z = main_sample()
    main = [dict(**a,**b) for a,b in zip(main_cases(z,sensor,ds),gradients(z),strict=True)]
    paired = list(fit_cases(cal))
    require(len(main)==10 and len(paired)==12 and not torch.cuda.is_initialized(),"coverage")
    return dict(main=main, paired=paired)


if __name__=="__main__":
    data = audit()
    for key, rows in data.items():
        print(key,len(rows),{k:(np.min([r[k] for r in rows]),np.max([r[k] for r in rows]))
                             for k in rows[0]})
