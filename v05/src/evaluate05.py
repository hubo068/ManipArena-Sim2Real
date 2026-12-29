"""Read frozen weights, score shared windows and test the initial jaw offset."""
from collections import defaultdict
from itertools import product
import numpy as np
import torch
from base05 import (CFG, ROOT, DATA, WEIGHTS, cache, check, checkpoint, digest, features,
                    manifest, read, save, scaler)
from features05 import velocity
from jaw05 import profile
from metrics05 import errors, episode_mean, paired
from train05 import model, setup, fingerprint


def validate_run(meta):
    run = read(DATA/"training.json")
    check(run["inputs"] == digest(DATA/"inputs.json") and run["config"] == meta["config"]
          and run["trainer"] == digest(ROOT/"src/train05.py"), "training inputs changed")
    configs = list(product(CFG["tasks"], CFG["jaw"], CFG["seeds"], CFG["modes"]))
    check(set(run["models"]) == {checkpoint(*v) for v in configs}, "missing models")
    for task, seed in product(CFG["tasks"], CFG["seeds"]):
        pair = [run["models"][checkpoint(task, jaw, seed, mode)]
                for jaw, mode in product(CFG["jaw"], CFG["modes"])]
        for col in ("initial", "batches", "distinct_windows", "parameters"):
            check(len({r[col] for r in pair}) == 1, "unmatched budget: "+col)
        check(all(r["steps"] == CFG["steps"] and r["samples"] == CFG["steps"]*CFG["batch"]
                  for r in pair), "training length")
    return run


def frozen(task, jaw, seed, mode, run):
    key = checkpoint(task, jaw, seed, mode)
    rec = run["models"][key]
    path = WEIGHTS/(key+".pt")
    check(digest(path) == rec["sha256"], "weight digest")
    m = model(seed)
    m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    check(fingerprint(m) == rec["terminal"], "checkpoint mismatch")
    return m.eval()


@torch.inference_mode()
def predict(m, x, scales):
    pred = torch.cat([m(v) for v in torch.from_numpy(x).split(4096)]).numpy()
    return pred*scales["ys"] + scales["ym"]


def rebase(x, z, scales, origin):
    """Only shift jaw levels at evaluation, keeping the raw model and scales."""
    a = x.copy()
    a[:, [6, 13]] = (z["x"][:, [6, 13]] - z["start"] + origin -
                     scales["xm"][[6, 13]]) / scales["xs"][[6, 13]]
    return a


def contrasts():
    for j in CFG["jaw"]:
        yield j+"_aligned", j+"_ee"
        for m in CFG["modes"]:
            yield j+"_"+m, "velocity"
    for j in ("relative", "mask", "rebase"):
        for m in CFG["modes"]:
            yield j+"_"+m, "raw_"+m


def initial(z):
    offsets = np.cumsum(z["sizes"]) - z["sizes"]
    a = z["start"][offsets]
    return dict(level=np.percentile(a, [0, 5, 50, 95, 100], axis=0),
                distinct=[len(np.unique(side)) for side in a.T])


def evaluate(task, subset, z, fit, run):
    y, sizes = z["y"], z["sizes"]
    scales = scaler(fit)
    starts = np.cumsum(fit["sizes"]) - fit["sizes"]
    origin = fit["start"][starts].mean(0, dtype=np.float64).astype(np.float32)
    active = np.abs(y.reshape(-1, 4, 2, 7)[:, :, :, 6]).max(axis=2) >= CFG["jaw_active"]
    amount = active.sum(0)
    out = dict(n=len(sizes), windows=len(y), active=amount, origin=origin,
               profile=profile(fit, z), scores={}, paired={},
               fit_initial=initial(fit), initial=initial(z))
    episodes, p95, moving = (defaultdict(list) for _ in range(3))

    def score(label, pred):
        err = errors(pred, y)
        episodes[label].append(episode_mean(err, sizes))
        p95[label].append(np.percentile(err, 95, axis=0))
        # Empty strata are serialized as null below.
        moving[label].append((err*active[:, :, None]).sum(0)/np.maximum(1, amount[:, None]))

    score("velocity", velocity(z["x"]))
    score("hold", np.zeros_like(y))
    for jaw, mode in product(CFG["jaw"], CFG["modes"]):
        x = features(z, scales, mode, jaw)
        for seed in CFG["seeds"]:
            m = frozen(task, jaw, seed, mode, run)
            score(jaw+"_"+mode, predict(m, x, scales))
            if jaw == "raw":
                score("rebase_"+mode, predict(m, rebase(x, z, scales, origin), scales))
    rows = {}
    for name, values in episodes.items():
        e = np.stack(values)
        activity = np.mean(moving[name], axis=0)
        out["scores"][name] = dict(mean=e.mean((0, 1)), p95=np.mean(p95[name], axis=0),
                                   active=[row if n else None for n, row in zip(amount, activity)],
                                   seed_xyz=e.mean(1)[:, :, 0])
        # Deterministic baselines share the same value for each training seed.
        rows[name] = np.broadcast_to(e[:, :, :, 0], (len(CFG["seeds"]), len(sizes), 4))
    for a, b in contrasts():
        out["paired"][a+"-"+b] = paired(rows[a], rows[b], CFG["bootstrap_seed"],
                                         CFG["bootstrap_repeats"])
    print(task, subset, "complete", len(sizes), len(y), flush=True)
    return out


def main():
    setup()
    meta = manifest()
    run = validate_run(meta)
    r = dict(training=digest(DATA/"training.json"), source={n: digest(ROOT/"src"/n) for n in
             ("metrics05.py", "jaw05.py", "evaluate05.py")}, sets={})
    for task in CFG["tasks"]:
        fit = cache(task, "new_fit", meta)
        for subset in CFG["evaluation"]:
            z = cache(task, subset, meta)
            r["sets"][task+"_"+subset] = evaluate(task, subset, z, fit, run)
            del z
        del fit
    check(not torch.cuda.is_initialized(), "unexpected GPU")
    save(DATA/"results.json", r)
    print("OK all frozen evaluations")


if __name__ == "__main__":
    main()
