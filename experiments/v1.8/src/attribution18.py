"""Point-labelled current fruit vs equal-area background. Never a policy input."""
import json
from pathlib import Path
import sys
import numpy as np

from base18 import CFG, PREV, PIXELS, SEEDS, VISION, check, digest, bounds, save_npz
from panel18 import encode, sha, TAGS, midpoint

EDITS = ("object","background","swap")


def modify(rgb,point,kind):
    check(rgb.shape==(3,720,1280,3) and rgb.dtype==np.uint8 and kind in EDITS, "pixel request")
    cls,x,y,u,v = point
    check(cls in ("apple","pear","banana","grape") and max(abs(x-u),abs(y-v))>=8,"point pair")
    if kind!="object":
        x,y = u,v
    x,y = x*4,y*4
    check(CFG["side"]==32 and 16<=x<=1264 and 16<=y<=704,"equal area")
    out = rgb.copy()
    box = out[:,y-16:y+16,x-16:x+16]
    check(box.shape==(3,32,32,3),"truncated edit")
    box[:] = 255-box if kind=="swap" else 127
    return out


def prepare(dom):
    labels = CFG["annotation"][dom]
    check(len(labels)==32 and labels.count(None)==1,"annotation roster")
    with np.load(PREV/f"frames_fruit_{TAGS[dom]}.npz",allow_pickle=False) as f:
        x,hashes = f["x"],f["sha256"]
    features = {k:x.copy() for k in EDITS}
    chosen = []
    for j,i in enumerate(midpoint(len(x),32)):
        p = PIXELS/f"{dom}_{j}.npz"
        check(p.resolve()==p,"indirect frame")
        with np.load(p,allow_pickle=False) as z:
            rgb = z["rgb"]
            check(z["key"].item()==sha(rgb.tobytes()) and z["video"].item()==hashes[i]
                  and z["anchor"].item()==i and np.array_equal(encode(rgb),x[i]),"unmatched panel")
        if labels[j] is None:
            continue
        chosen.append(i)
        for k,a in features.items():
            a[i] = encode(modify(rgb,labels[j],k))
    return np.array(chosen),features


def compute(work):
    import torch
    import train12 as frozen
    from head10 import XYZ
    from train11 import data
    from base10 import upstream,prev,cache
    meta,old = upstream()
    fit = cache("fruit","new_fit",meta)
    out = {}
    for dom,tag in TAGS.items():
        ids,edits = prepare(dom)
        key = dom+"_"
        out[key+"ids"] = ids
        predictions = []
        for seed in SEEDS:
            stem = f"fruit_{seed}"
            z = data(work,tag,"fruit",meta,fit,prev.load("fruit",seed,"dq",old))
            check(z["y"] is None,"forbidden label")
            heads = []
            with np.load(VISION/f"goals_{stem}.npz",allow_pickle=False) as prior:
                for src in ("single","multi","object"):
                    net = frozen.model(seed)
                    p = VISION/f"{stem}_{src}.pt"
                    weights = json.loads((VISION/f"train_{stem}.json").read_bytes())["models"]
                    check(digest(p)==weights[src]["file"],"frozen visual head")
                    net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
                    scale = prior[src+"_scale"]
                    net.eval()
                    base = frozen.design(z,scale,src)
                    branch = []
                    for image in [z["image"],*edits.values()]:
                        inp = frozen.design(dict(z,image=image),scale,src)
                        check(np.array_equal(inp[:,:58],base[:,:58]),"nonvisual change")
                        branch.append(frozen.predict(net,inp,z["anchor"]))
                    check(np.array_equal(branch[0],prior[key+src]),"head baseline")
                    heads.append(np.stack(branch))
            with np.load(PREV/f"goals_{stem}.npz",allow_pickle=False) as record:
                avg = np.stack(heads,axis=2).mean(2)
                check(np.array_equal(record[key+"visual"],avg[0])
                      and np.array_equal(record[key+"rows"],z["ix"]),"old V")
            predictions.append(avg[:,ids])
        check(len(set(ids))==31,"selection")
        out[key+"pred"] = np.stack(predictions)
        obs = cache("fruit",tag,meta)
        ix = z["ix"][ids]
        bounds(ix,obs["sizes"])
        out[key+"truth"] = obs["x"][ix+20][:,XYZ].astype(float)
    return out


def score(out,independent=False):
    from science10 import weights
    result = {}
    for dom in TAGS:
        p,y = out[dom+"_pred"],out[dom+"_truth"]
        check(p.shape==(7,4,31,6) and y.shape==(31,6) and np.isfinite(p).all(),"fruit matrix")
        def dist(z):
            a = z.reshape(7,4,31,2,3)
            n = np.sqrt((a*a).sum(-1)) if independent else np.linalg.norm(a,axis=-1)
            return n.max(-1)*1000
        error,move = dist(p-y),dist(p-p[:,:1])
        def estimate(x):
            r,s = np.random.SeedSequence(261285).spawn(2)
            if independent:
                i = np.random.default_rng(r).integers(7,size=(4000,7))
                j = np.random.default_rng(s).integers(31,size=(4000,31))
                samples = x[i[:,:,None],j[:,None,:]].mean((1,2))
            else:
                samples = ((weights(7,r,4000)@x)*weights(31,s,4000)).sum(1)
            return dict(diff=float(x.mean()),ci=np.percentile(samples,[2.5,97.5]).tolist())
        result[dom] = dict(n=32,valid=31,side=32,base=float(error[:,0].mean()),
            edits={k:dict(mean=float(error[:,j].mean()),move=float(move[:,j].mean()),
                          **estimate(error[:,j]-error[:,0])) for j,k in enumerate(EDITS,1)},
            contrast=estimate(error[:,1]-error[:,2]))
    return result


def audit(work):
    prior = json.loads((work/"priority.json").read_bytes())
    with np.load(work/"fruit.npz",allow_pickle=False) as f:
        fresh = compute(work)
        check(set(f.files)==set(fresh) and all(np.array_equal(f[k],v) for k,v in fresh.items()),
              "fruit replay drift")
        other = score(f,True)
    def compare(x,y):
        if isinstance(x,dict):
            check(set(x)==set(y),"attribution keys")
            for key in x:
                compare(x[key],y[key])
        else:
            np.testing.assert_allclose(x,y,rtol=0,atol=1.e-9)
    compare(prior,other)
    return prior


if __name__=="__main__":
    from train05 import setup
    setup()
    root = Path(sys.argv[1]).resolve()
    values = compute(root)
    save_npz(root/"fruit.npz",**values)
    doc = score(values)
    with (root/"priority.json").open("x") as f:
        json.dump(doc,f,allow_nan=False)
    print(doc)
