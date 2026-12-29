"""Post hoc audit of offsets and episode support for the t+10 jaw stratum."""
import numpy as np
from base05 import (CFG, DATA, ROOT, JAWS, cache, check, digest, features, manifest, read,
                    save, scaler)
from evaluate05 import validate_run, frozen, predict
from metrics05 import episode_mean
from train05 import setup


def diff(a, b):
    """Paired bootstrap over episodes with at least one active start."""
    values = a-b
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    idx = rng.integers(len(a), size=(CFG["bootstrap_repeats"], len(a)))
    return dict(delta=values.mean(), ci=np.percentile(values[idx].mean(1), [2.5, 97.5]))


def study(task, z, scale, run, previous):
    active = abs(z["y"][:, 28:42][:, JAWS]).max(1) >= CFG["jaw_active"]
    size = z["sizes"]
    count = np.add.reduceat(active, np.cumsum(size)-size, dtype=np.int64)
    eligible = count[count > 0]
    check(len(eligible) and sum(eligible) == previous["active"][2], "no active episodes")
    out = dict(episodes=len(eligible), windows=int(sum(eligible)), scores={})
    means = {}
    target = z["y"][active, 28:42].astype(float).reshape(-1, 2, 7)
    for jaw in CFG["jaw"]:
        x = features(z, scale, "ee", jaw)[active]
        per_seed = []
        for seed in CFG["seeds"]:
            m = frozen(task, jaw, seed, "ee", run)
            pred = predict(m, x, scale)[:, 28:42].astype(float).reshape(-1, 2, 7)
            delta = pred - target
            xyz = np.linalg.norm(delta[:, :, :3], axis=2).max(1)*1000
            grip = abs(delta[:, :, 6]).max(1)
            per_seed.append(np.stack([xyz, grip], axis=1))
        all_windows = np.mean(per_seed, axis=0)
        expected = np.array(previous["scores"][jaw+"_ee"]["active"][2])[[0, 2]]
        check(np.allclose(all_windows.mean(0), expected, atol=2e-4, rtol=1e-5), "replay")
        means[jaw] = episode_mean(all_windows, eligible)
        out["scores"][jaw] = means[jaw].mean(0)
    out["paired"] = {j: diff(means[j][:, 1], means["raw"][:, 1]) for j in ("relative", "mask")}
    return out


def main():
    setup()
    meta = manifest()
    run = validate_run(meta)
    prev = read(DATA/"results.json")
    check(prev["training"] == digest(DATA/"training.json"), "training changed")
    r = dict(source=digest(ROOT/"src/probe05.py"), results=digest(DATA/"results.json"),
             fit={}, sets={})
    for t in CFG["tasks"]:
        fit = cache(t, "new_fit", meta)
        scale = scaler(fit)
        raw, rel = [features(fit, scale, "ee", j)[:, JAWS] for j in ("raw", "relative")]
        gap = abs(raw-rel)
        r["fit"][t] = dict(mean=gap.mean(dtype=float), maximum=gap.max())
        del fit
        for d in ("real_check", "real_fit"):
            key = t+"_"+d
            row = study(t, cache(t, d, meta), scale, run, prev["sets"][key])
            print(key, row["windows"], "windows in", row["episodes"], "episodes")
            r["sets"][key] = row
    save(DATA/"probe.json", r)


if __name__ == "__main__":
    main()
