"""Read frozen weights, score common windows and intervene on joint timing only."""
from collections import defaultdict
from itertools import product
import numpy as np
import torch
from base04 import (CFG, ROOT, DATA, WEIGHTS, cache, check, checkpoint, digest, features,
                    manifest, read, save, scaler)
from features04 import errors
from paired04 import METHODS, paired
from train04 import model, setup, fingerprint


def validate_run(meta):
    run = read(DATA/"training.json")
    check(run["inputs"] == digest(DATA/"inputs.json") and run["config"] == meta["config"]
          and run["trainer"] == digest(ROOT/"src/train04.py"), "training inputs changed")
    configs = list(product(CFG["tasks"], CFG["history"], CFG["seeds"], CFG["modes"]))
    check(set(run["models"]) == {checkpoint(*v) for v in configs}, "missing models")
    for task, seed in product(CFG["tasks"], CFG["seeds"]):
        pair = [run["models"][checkpoint(task, hist, seed, mode)]
                for hist, mode in product(CFG["history"], CFG["modes"])]
        for col in ("initial", "batches", "distinct_windows", "parameters"):
            check(len({r[col] for r in pair}) == 1, "unmatched budget: "+col)
        check(all(r["steps"] == CFG["steps"] and r["samples"] == CFG["steps"]*CFG["batch"]
                  for r in pair), "training length")
    return run


def frozen(task, hist, seed, mode, run):
    key = checkpoint(task, hist, seed, mode)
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


def reduce_errors(value, sizes):
    check(value.shape == (sizes.sum(), 2, 3) and sizes.min() > 0, "episode sizes")
    start = np.cumsum(sizes)-sizes
    return np.add.reduceat(value, start, axis=0)/sizes[:, None, None]


def summary(X, y, mask, lengths):
    err = errors(X, y)
    episodes = reduce_errors(err, lengths)
    return dict(episodes=episodes, mean=episodes.mean(0),
                p95=np.percentile(err, 95, axis=0),
                moving=err[mask, :, 0].mean(0))


def summarize_seed_rows(rows, early, sim):
    # Episode means are retained in memory only. Paired comparisons see the
    # same order of episodes and initializations for all representations.
    vals = {}
    for name, runs in rows.items():
        vals[name] = {k: np.mean([z[k] for z in runs], axis=0) for k in ("mean", "p95", "moving")}
        if sim:
            for key, take in (("early", early), ("late", ~early)):
                vals[name][key] = np.mean([z["episodes"][take, :, 0].mean(0) for z in runs], axis=0)
    contrasts = {}
    for i, h in enumerate(CFG["horizons"]):
        scores = {m: np.stack([z["episodes"][:, i, 0] for z in rows[m]]) for m in METHODS}
        contrasts[str(h)] = paired(scores, CFG["bootstrap_seed"], CFG["bootstrap_repeats"])
    return dict(scores=vals, paired=contrasts)


def intervene(raw, aligned, cols):
    switched = raw.copy()
    switched[:, cols] = aligned[:, cols]
    return switched


def evaluate(task, domain, z, scales, run):
    y, lengths = z["y"], z["sizes"]
    unchanged = np.zeros_like(y)
    v = z["aligned"][:, 26:40]
    velocity = np.column_stack([v, 5*v])
    moving = np.maximum(np.linalg.norm(y[:, :3], axis=1), np.linalg.norm(y[:, 7:10], axis=1)) > .005
    check(moving.any(), "no moving frames")
    out = dict(n=len(lengths), windows=len(y), moving=int(moving.sum()), baseline={})
    for name, pred in (("hold", unchanged), ("velocity", velocity)):
        q = summary(pred, y, moving, lengths)
        out["baseline"][name] = {k: q[k] for k in ("mean", "p95", "moving")}
    if domain == "new":
        out.update(early=int(z["early"].sum()), late=int((~z["early"]).sum()))
    for hist in CFG["history"]:
        x = {k: features(z, scales, k, hist) for k in CFG["modes"]}
        if domain == "real":
            check(np.array_equal(x["aligned"], x["raw"]), "real data must be synchronous")
        scores = defaultdict(list)
        for seed in CFG["seeds"]:
            models = {m: frozen(task, hist, seed, m, run) for m in CFG["modes"]}
            def test(name, key, obs):
                pred = predict(models[key], obs, scales)
                scores[name].append(summary(pred, y, moving, lengths))
            for m in CFG["modes"]:
                test(m, m, x[m])
            if domain == "new":
                test("switch", "raw", x["aligned"])
                test("inject", "aligned", x["raw"])
                # Hybrid inputs are a mechanism diagnostic, not executable trajectories.
                if hist == "delta":
                    test("q_only", "raw", intervene(x["raw"], x["aligned"], slice(14, 26)))
                    test("dq_only", "raw", intervene(x["raw"], x["aligned"], slice(40, 52)))
            else:
                # The same input is already in use. Do not shift any real observations.
                scores["switch"].append(scores["raw"][-1])
                scores["inject"].append(scores["aligned"][-1])
        out[hist] = summarize_seed_rows(scores, z["early"], domain == "new")
        print("frozen evaluation", task, domain, hist, out[hist]["paired"]["1"]["means"])
    return out


def main():
    setup()
    meta = manifest()
    run = validate_run(meta)
    r = dict(training=digest(DATA/"training.json"), source={n: digest(ROOT/"src"/n) for n in
             ("paired04.py", "evaluate04.py")}, sets={})
    for task in CFG["tasks"]:
        scales = scaler(cache(task, "new_fit", meta))
        for domain in CFG["evaluation"]:
            z = cache(task, domain+"_check", meta)
            r["sets"][task+"_"+domain] = evaluate(task, domain, z, scales, run)
            del z
    check(not torch.cuda.is_initialized(), "unexpected GPU")
    save(DATA/"results.json", r)
    print("OK all frozen evaluations")


if __name__ == "__main__":
    main()
