"""Fixed-budget paired training. No evaluation sets or model selection in this stage."""
import hashlib
import time
import numpy as np
import torch
from torch import nn
from base04 import (CFG, ROOT, DATA, WEIGHTS, cache, check, checkpoint, digest, features,
                    manifest, save, scaler)


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    check(torch.empty(0).device.type == "cpu", "expected CPU default")
    check(not torch.cuda.is_initialized(), "GPU initialized")


def model(seed):
    torch.manual_seed(seed)
    w = CFG["hidden"]
    return nn.Sequential(nn.Linear(52, w), nn.SiLU(), nn.Linear(w, w),
                         nn.SiLU(), nn.Linear(w, 28))


def fingerprint(m):
    h = hashlib.sha256()
    for x in m.parameters():
        h.update(x.detach().numpy().tobytes())
    return h.hexdigest()


def plan(seed, n):
    return np.random.Generator(np.random.PCG64(seed)).integers(
        0, n, size=(CFG["steps"], CFG["batch"]), dtype=np.int64)


def fit(x, y, idx, seed):
    m = model(seed)
    initial = fingerprint(m)
    opt = torch.optim.AdamW(m.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"],
                            foreach=False)
    loss_fn = nn.SmoothL1Loss(beta=CFG["loss_beta"])
    check(len(idx) == CFG["steps"] and idx.shape[1] == CFG["batch"], "budget")
    curve = []
    acc = 0.
    for i, batch in enumerate(idx, 1):
        opt.zero_grad(set_to_none=True)
        output = m(x.index_select(0, batch))
        loss = loss_fn(output, y.index_select(0, batch))
        loss.backward()
        opt.step()
        acc += loss.item()
        if i % CFG["log_every"] == 0:
            curve.append(acc/CFG["log_every"])
            acc = 0.
    check(torch.isfinite(torch.cat([p.ravel() for p in m.parameters()])).all().item()
          and np.isfinite(curve).all() and len(curve)*CFG["log_every"] == CFG["steps"],
          "non-finite model or incomplete loss curve")
    return m, dict(initial=initial, terminal=fingerprint(m),
                   parameters=sum(p.numel() for p in m.parameters()),
                   steps=i, samples=idx.numel(), loss=curve)


def main():
    setup()
    meta = manifest()
    run = dict(config=meta["config"], inputs=digest(DATA/"inputs.json"),
               trainer=digest(ROOT/"src/train04.py"), models={},
               software=dict(torch=str(torch.__version__), numpy=np.__version__))
    begin = time.monotonic()
    for task in CFG["tasks"]:
        z = cache(task, "new_fit", meta)
        y = torch.from_numpy((z["y"]-z["ym"])/z["ys"])
        print("training", task, len(y), "unique eligible starts")
        for seed in CFG["seeds"]:
            order = plan(seed, len(y))
            batch_hash = hashlib.sha256(order.tobytes()).hexdigest()
            idx = torch.from_numpy(order)
            seen = len(np.unique(order))
            init = None
            for hist in CFG["history"]:
                for mode in CFG["modes"]:
                    key = checkpoint(task, hist, seed, mode)
                    x = torch.from_numpy(features(z, scaler(z), mode, hist))
                    m, rec = fit(x, y, idx, seed)
                    if init is None:
                        init = rec["initial"]
                    check(rec["initial"] == init, "unpaired initialization")
                    path = WEIGHTS/(key+".pt")
                    temp = path.with_suffix(".part")
                    check(path.resolve() == path and temp.resolve() == temp, "linked model")
                    torch.save(m.state_dict(), temp)
                    temp.replace(path)
                    rec.update(sha256=digest(path), batches=batch_hash, distinct_windows=seen)
                    run["models"][key] = rec
                    print(key, "loss", round(rec["loss"][0], 6), round(rec["loss"][-1], 6),
                          "elapsed", round(time.monotonic()-begin, 1), flush=True)
    check(not torch.cuda.is_initialized(), "unexpected GPU")
    save(DATA/"training.json", run)
    print("OK", len(run["models"]), "terminal checkpoints, CPU only")


if __name__ == "__main__":
    main()
