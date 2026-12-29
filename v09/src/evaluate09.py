"""Frozen V0.8 strata. All contrasts are within corresponding seeds and episodes."""
import numpy as np
from base09 import CFG, DATA, inputs, snapshot, record, feature, load, cache, save, check, digest
from base05 import scaler
from train05 import setup
from metrics05 import episode_mean
from evaluate08 import predict, groups, xyz
from paired08 import paired
from match09 import coverage
from coords03 import geometry
import base08


def contrast(a, b):
    return paired(a, b, CFG["bootstrap_seed"], CFG["bootstrap"])


def subset(errors, sizes, take):
    counts = np.add.reduceat(take, sizes.cumsum()-sizes, dtype=np.int64)
    used = counts[counts > 0]
    if not len(used):
        return dict(n=0, windows=0)
    means = {m: episode_mean(x[:, take].T, used).T for m, x in errors.items()}
    out = dict(n=len(used), windows=int(used.sum()), dq_ee=contrast(means["dq"], means["ee"]))
    if "rare" in means:
        for a, b in (("rare", "dq"), ("placebo", "dq"), ("rare", "placebo")):
            out[a+"_"+b] = contrast(means[a], means[b])
    return out


def block_masks(m, sizes):
    offset = np.arange(sum(sizes))-np.repeat(sizes.cumsum()-sizes, sizes)
    first = 2*offset < np.repeat(sizes, sizes)
    tail = m["tail"]
    prev = np.roll(tail, 1) & (offset > 0)
    out = dict(tail=tail, core=~tail, onset=tail & ~prev, sustained=tail & prev,
               first=tail & first, second=tail & ~first)
    for name in ("slow", "mid", "fast"):
        out["tail_"+name] = tail & m[name]
        out["core_"+name] = ~tail & m[name]
    return out


def score(t, d, fit, z, run):
    size = z["sizes"]
    s = scaler(fit)
    out, masks = groups(fit, z)
    out.update(n=len(size), windows=len(z["x"]), horizons={})
    errors, ep = {}, {}
    for mode in CFG["tasks"][t]:
        if mode == "mask_dq":
            continue
        x = feature(z, s, t, mode)
        raw, means = [], []
        for seed in CFG["seeds"]:
            y = predict(load(t, seed, mode, run), x, s)
            e = xyz(y, z["y"])
            raw.append(e[:, 2].copy())
            means.append(episode_mean(e, size))
        errors[mode] = np.stack(raw)
        ep[mode] = np.stack(means)
    for j, h in enumerate(CFG["horizons"]):
        out["horizons"][str(h)] = contrast(ep["dq"][:, :, j], ep["ee"][:, :, j])
    out["full"] = subset(errors, size, np.ones(size.sum(), bool))
    if t == "blocks":
        out["layers"] = {k: subset(errors, size, take)
                         for k, take in block_masks(masks, size).items()}
    if t == "fruit":
        ix, grids, out["coverage"] = coverage(fit, z, d.split("_")[0], geometry())
        sample = {k: a[:, ix] for k, a in errors.items()}
        lens = np.full(len(size), out["coverage"]["samples"], dtype=int)
        out["samples"] = {k: subset(sample, lens, take) for k, take in grids.items()}
    return out


def main():
    setup()
    meta, run = inputs(), snapshot()
    r = record("evaluate", "match")
    r["prior"] = {n: digest(base08.ROOT/"src"/(n+"08.py")) for n in ("evaluate", "paired", "support")}
    for t in CFG["tasks"]:
        fit = cache(t, "new_fit", meta)
        for d in CFG["subsets"]:
            k = t+"_"+d
            a = score(t, d, fit, cache(t, d, meta), run)
            check(abs(a["full"]["dq_ee"]["diff"]-a["horizons"]["10"]["diff"]) < 1e-9, "mean")
            r["sets"][k] = a
            if t == "blocks":
                v = a["layers"]["tail"]["dq_ee"]
            elif t == "fruit":
                v = a["samples"]["miss"]["rare_dq"]
            else:
                v = a["full"]["dq_ee"]
            print(k, v["diff"], v["ci"])
        del fit
    save(DATA/"results.json", r)


if __name__ == "__main__":
    main()
