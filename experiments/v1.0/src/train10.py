"""Paired simulation-only residual fits, fixed terminal step and shared random draws."""
import sys
import time
import numpy as np
import torch
from base10 import (CFG, CONFIG, DATA, WEIGHTS, array_hash, cache, check, digest, heads,
                    prev, save, scaler, stamp, upstream)
from head10 import examples, make
from train05 import fingerprint, plan, setup


def fit(x, y, order, seed, enabled, steps):
    model = make(seed)
    initial = fingerprint(model)
    optim = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001, foreach=False)
    criterion = torch.nn.SmoothL1Loss(beta=1.)
    features = torch.from_numpy(x.copy())
    if not enabled:
        features[:, 58:64] = 0
    target = torch.from_numpy(y)
    losses = []
    for idx in torch.from_numpy(order[:steps]):
        optim.zero_grad(set_to_none=True)
        loss = criterion(model(features.index_select(0, idx)), target.index_select(0, idx))
        loss.backward()
        optim.step()
        losses.append(loss.item())
    check(np.isfinite(losses).all(), "nonfinite loss")
    return model, dict(initial=initial, terminal=fingerprint(model), steps=steps,
                       parameters=sum(p.numel() for p in model.parameters()),
                       loss=[np.mean(losses[i:i+400]) for i in range(0, steps, 400)])


def main(tasks):
    setup()
    meta, old = upstream()
    start = time.monotonic()
    pilot = tasks == ["pilot"]
    if pilot:
        tasks = ["blocks"]
    if not tasks:
        tasks = list(CFG["tasks"])
    for t in tasks:
        check(t in CFG["tasks"], "task")
        z = cache(t, CFG["fit"], meta)
        for seed in (CFG["seeds"][:1] if pilot else CFG["seeds"]):
            dest = DATA/f"train_{t}_{seed}.json"
            if dest.exists():
                heads(t, seed)
                print("verified", t, seed)
                continue
            m = prev.load(t, seed, "dq", old)
            x, y = examples(z, seed, t, scaler(z), m)
            order = plan(seed, len(x))
            check(order.shape == (CFG["steps"], CFG["batch"]), "budget")
            run = dict(config=digest(CONFIG), src=stamp("train"), task=t, seed=seed, n=len(x),
                       x=array_hash(x), y=array_hash(y), order=array_hash(order), models={},
                       teacher=fingerprint(m), torch=str(torch.__version__), numpy=np.__version__)
            for name in CFG["heads"]:
                obj, rec = fit(x, y, order, seed, name == "guided", CFG["steps"])
                p = WEIGHTS/f"{t}_{seed}_{name}.pt"
                temp = p.with_suffix(".part")
                check(p.resolve() == p and temp.resolve() == temp, "linked checkpoint")
                torch.save(obj.state_dict(), temp)
                temp.replace(p)
                rec["file"] = digest(p)
                run["models"][name] = rec
            check(len({a["initial"] for a in run["models"].values()}) == 1, "pair")
            check(not torch.cuda.is_initialized(), "unexpected GPU")
            save(dest, run)
            heads(t, seed)
            print(t, seed, len(x), round(time.monotonic()-start, 2))
            del x, y
        del z


if __name__ == "__main__":
    main(sys.argv[1:])
