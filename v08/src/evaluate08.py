"""Score predeclared rules at the same starts with all terminal seeds."""
import numpy as np
import torch
from base08 import (CFG, ROOT, DATA, WEIGHTS, check, digest, save, read, conditions,
                    inputs, key, obs, scales, stamp)
from base05 import cache
from train05 import setup, model, fingerprint
from metrics05 import episode_mean
from paired08 import paired
from support08 import analyze
from coords03 import geometry, DATA as GEOM
import base07
import evaluate07


def load(task, seed, name, run):
    tag = key(task, seed, name)
    rec = run["models"][tag]
    path = WEIGHTS/(tag+".pt")
    check(digest(path) == rec["file"], "weight changed")
    m = model(seed)
    m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    check(fingerprint(m) == rec["terminal"], "parameter mismatch")
    return m.eval()


@torch.inference_mode()
def predict(m, x, s):
    y = torch.cat([m(v) for v in torch.from_numpy(x).split(4096)]).numpy()
    return y*s["ys"]+s["ym"]


def snapshot():
    run = read(DATA/"training.json")
    check(run["stamp"] == stamp(), "training inputs")
    return run


def record(names):
    return dict(training=digest(DATA/"training.json"),
                sources={name: digest(ROOT/"src"/name) for name in names}, sets={})


def xyz(pred, labels):
    delta = (pred-labels.astype(float)).reshape(-1, 4, 2, 7)
    return 1000*np.linalg.norm(delta[..., :3], axis=3).max(2)


def groups(fit, z):
    def speed(a):
        return 1000*np.linalg.norm(a["x"][:, 26:40].astype(float).reshape(-1, 2, 7)[:, :, :3],
                                  axis=2).max(1)
    def rms(a):
        v = (a["x"][:, 40:].astype(float)-fit["xm"][40:])/fit["xs"][40:]
        return np.sqrt(np.mean(v*v, axis=1))
    lo, hi = np.quantile(speed(fit), [1/3, 2/3])
    cut = np.percentile(rms(fit), 95)
    v, large = speed(z), rms(z) > cut
    return dict(cuts=[lo, hi, cut]), dict(slow=v <= lo, mid=(v > lo) & (v <= hi), fast=v > hi,
                                          tail=large, core=~large)


def compare(a, b):
    return paired(a, b, CFG["bootstrap_seed"], CFG["bootstrap"])


def earlier():
    check(digest(base07.CONFIG) == CFG["earlier_config"] and
          base07.CFG["seeds"] == CFG["earlier"], "original seeds")
    run = evaluate07.snapshot()
    prior = read(base07.DATA/"results.json")
    check(prior["training"] == digest(base07.DATA/"training.json"), "old training")
    return run, prior["sets"]


def score(t, d, fit, z, run, old, ref, chains):
    s = scales(fit)
    sizes = z["sizes"]
    out, masks = groups(fit, z)
    out.update(n=len(sizes), windows=len(z["x"]), horizons={}, strata={}, p95={})
    episode, ten = {}, {}
    for name in CFG["common"]:
        x = obs(z, s, t, name)
        check(np.array_equal(x, base07.obs(z, s, t, name)), "representation changed")
        ep, raw = [], []
        for seed in CFG["seeds"] + CFG["earlier"]:
            m = (load(t, seed, name, run) if seed in CFG["seeds"]
                 else evaluate07.load(t, seed, name, old))
            e = xyz(predict(m, x, s), z["y"])
            ep.append(episode_mean(e, sizes))
            if seed in CFG["seeds"]:
                raw.append(e[:, 2].copy())
        episode[name] = np.stack(ep)
        check(np.allclose(episode[name][-3:].mean(1), ref["scores"][name]["seed_xyz"],
                          atol=1e-7, rtol=0), "old scores not reproduced")
        ten[name] = np.stack(raw)
        out["p95"][name] = np.percentile(ten[name], 95, axis=1).mean()
    n = len(CFG["seeds"])
    for j, h in enumerate(CFG["horizons"]):
        a, b = [episode[k][:, :, j] for k in ("dq", "ee")]
        out["horizons"][str(h)] = compare(a[:n], b[:n])
        if h == 10:
            out["pooled"] = compare(a, b)
    for label, take in masks.items():
        ns = np.add.reduceat(take, np.cumsum(sizes)-sizes, dtype=np.int64)
        if not ns.any():
            continue
        lengths = ns[ns > 0]
        a, b = [episode_mean(ten[k][:, take].T, lengths).T for k in ("dq", "ee")]
        out["strata"][label] = dict(n=len(lengths), windows=int(take.sum()), **compare(a, b))
    if t == "fruit":
        out["support"] = analyze(fit, z, d.split("_")[0], chains, {k: v.mean(0) for k, v in ten.items()})
    print(t, d, out["horizons"]["10"]["diff"], out["horizons"]["10"]["ci"])
    return out


def main():
    setup()
    meta, run = inputs(), snapshot()
    old, prev = earlier()
    chains = geometry()
    r = record(["evaluate08.py", "paired08.py", "support08.py"])
    r["geometry"] = digest(GEOM/"geometry.json")
    r["old"] = digest(base07.DATA/"training.json")
    for t in CFG["tasks"]:
        fit = cache(t, "new_fit", meta)
        for d in CFG["subsets"]:
            k = t+"_"+d
            r["sets"][k] = score(t, d, fit, cache(t, d, meta), run, old, prev[k], chains)
        del fit
    check(not torch.cuda.is_initialized(), "unexpected GPU")
    save(DATA/"results.json", r)


if __name__ == "__main__":
    main()
