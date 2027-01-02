"""Four causal packets in predicted state, and a separate physical feedback adapter."""
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import fit22
import fit26
import fit27
from data22 import S, load, save, read, sha, require, record, target
from scope27 import OLD22, OLD26, NAMES, ARMS

CUT = 128


def geometry(w, task, audit=False):
    rows = read(w/"source.json")
    folds = ("real_fit","new_fit","real_check") if audit else ("real_check",)
    archive = load(OLD22/f"{task}.npz")
    for tag in folds:
        frames = []
        for row in rows:
            if row["task"]!=task or row["tag"]!=tag:
                continue
            c = record(row)
            t = c["t"]
            dates = t[:,None]+np.arange(1,21)
            # The recorded action column is a shifted state, not evidence of issuance.
            require(np.array_equal(c["action"][dates[:,:5]-1], c["x"][dates[:,:5],:14]),
                    "packet/endpoint alignment")
            frames.append(target(c["x"][t,:14], c["x"][dates,:14], tag=="new_fit"))
        y = np.concatenate(frames)
        np.testing.assert_allclose(y[:,:5],archive[tag+"_packet"],rtol=0,atol=1.e-9)
        np.testing.assert_allclose(y[:,[1,9,19]],archive[tag+"_sg"],rtol=0,atol=1.e-9)
    return y[CUT:]


def advance(x, packet):
    """Packet deltas reference one common origin. Never sum steps inside a packet."""
    n = len(x)
    require(x.shape==(n,344) and packet.shape==(n,5,2,7) and np.isfinite(packet).all(),"packet")
    z = x.copy()
    pose = x[:,:14].astype(float).reshape(n,2,7)
    ee = pose.copy()
    ee[:,:,:3] += packet[:,-1,:,:3]/.25
    ee[:,:,6] = packet[:,-1,:,6]
    rot = Rotation.from_rotvec(packet[...,3:6].reshape(-1,3)).as_matrix().reshape(n,5,2,3,3)
    before = Rotation.from_euler("xyz", pose[...,3:6].reshape(-1,3)).as_matrix().reshape(n,2,3,3)
    end = rot[:,-1]@before
    ee[:,:,3:6] = Rotation.from_matrix(end.reshape(-1,3,3)).as_euler("xyz").reshape(n,2,3)
    past = packet.copy()
    past[...,:3] -= packet[:,4:5,:,:3]
    relative = rot@rot[:,4:5].swapaxes(-1,-2)
    past[...,3:6] = Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(n,5,2,3)
    z[:,:14] = ee.reshape(n,14)
    z[:,26:96] = (past/S).reshape(n,70)
    # No image refresh, no access to real joints or demonstration states after t=0.
    return np.clip(z,-5,5)


def model(w,t,s,v,a):
    high,low = fit22.setup()
    lib,path = (fit26,OLD26) if v=="actor" else (fit27,w)
    tag = f"{t}_{s}_{v}"
    weights = path/f"{tag}_{a}.pt"
    require(sha(weights)==read(path/f"{tag}.json")["models"][a]["sha"],"weight receipt")
    net = lib.Model(high,low,v).eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
    @torch.no_grad()
    def infer(x, perturb=False):
        inp = torch.as_tensor(x,dtype=torch.float32)
        p = net(inp,v)
        value = p["packet"].numpy()*S
        if not perturb:
            return value
        sg = p["sg"].clone()
        sg[:,1] = 0.
        return value,lib.decode(net,inp,p["rep"],sg).numpy()*S
    return infer


def physics(w,v,replay=False):
    import plant27
    require(v in NAMES,"plant plan")
    return plant27.probe(w,OLD22,v,model(w,"fruit",261270,v,"A"),replay=replay)


def run(w,t,s,v,output):
    obs = load(OLD22/f"{t}.npz")["real_check_obs"]
    series = {}
    for a in ARMS:
        infer = model(w,t,s,v,a)
        x = np.zeros_like(obs)
        x[CUT:] = obs[CUT:]
        packet,off = infer(x,True)
        np.testing.assert_array_equal(packet[CUT:],output[a+"_full_packet"][CUT:])
        series[a+"_off"] = off[CUT:]
        seq = [packet[CUT:]]
        state = x[CUT:]
        for j in range(3):
            state = advance(state,seq[-1])
            np.testing.assert_array_equal(state[:,96:],obs[CUT:,96:])
            np.testing.assert_array_equal(state[:,14:26],obs[CUT:,14:26])
            seq.append(infer(state))
        series[a+"_ar"] = np.stack(seq,axis=1)
    save(w/f"series_{t}_{s}_{v}.npz",series)


def errors(w,t,s,v,p,y,alternate):
    data = load(w/f"series_{t}_{s}_{v}.npz")
    require(len(data)==6 and y.shape==(256,20,2,7),"series geometry")
    def metric(d):
        if alternate:
            return 1000*np.maximum(*(np.hypot(np.hypot(a[...,0],a[...,1]),a[...,2])
                                      for a in (d[...,0,:],d[...,1,:])))
        return np.linalg.norm(d,axis=-1).max(-1)*1000
    result = []
    for a in ARMS:
        raw = data[a+"_ar"]
        require(raw.shape==(256,4,5,2,7) and np.isfinite(raw).all(),"AR")
        pkt = p[a+"_full_packet"][CUT:]
        np.testing.assert_array_equal(raw[:,0],pkt)
        pred = raw[...,:3].copy()
        if alternate:
            for i in range(1,4):
                pred[:,i] += pred[:,i-1,4:5]
        else:
            pred[:,1:] += np.cumsum(raw[:,:3,4:5,:,:3],axis=1)
        e = metric(pred.reshape(256,20,2,3)-y[...,:3]).reshape(256,4,5)
        off = data[a+"_off"][...,:3]
        r = {f"p{j+1}":e[:,j].mean(1) for j in range(4)}
        r.update(last=e[:,-1,-1],shift=metric(off-pkt[...,:3]).mean(1),
                 harm=metric(off-y[:,:5,:,:3]).mean(1)-r["p1"])
        result.append(r)
    return {k:np.stack([row[k] for row in result]) for k in result[0]}
