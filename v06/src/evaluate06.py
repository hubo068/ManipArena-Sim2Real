"""Score predeclared rules at the same starts with all terminal seeds."""
from collections import defaultdict
from itertools import product
import numpy as np
import torch
from base06 import (CFG, ROOT, DATA, WEIGHTS, check, digest, save, read, conditions,
                    inputs, key, obs, scales, stamp)
from base05 import cache
from train05 import setup, model, fingerprint
from features05 import velocity
from metrics05 import episode_mean, errors
from mix06 import combine, pair, xyz10
from stress06 import perturb, jaw_events
from bridge06 import dense
from shift06 import analyze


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


def sources():
    return {p: digest(ROOT/"src"/p) for p in
            ("bridge06.py", "evaluate06.py", "mix06.py", "shift06.py", "stress06.py")}


def summarize_dense(out, runs):
    for c in ("n", "windows", "skipped"):
        check(len({z[c] for z in runs}) == 1, "dense subset")
    d = {c: runs[0][c] for c in ("n", "windows", "skipped")}
    profiles = {}
    d["scores"], d["pairs"] = {}, {}
    for name in ("model", "cv", "hard", "blend"):
        entries = [r["methods"][name] for r in runs]
        e = np.stack([z["curve"] for z in entries])
        k = np.stack([z["kink"] for z in entries])
        d["scores"][name] = dict(curve=e.mean((0, 1)), kink=k.mean((0, 1)),
                                 near=e[:, :, :5].mean(), mean=e.mean(), far=e[:, :, 5:].mean())
        profiles[name] = [e.mean(2), e[:, :, :5].mean(2), k[:, :, 0], k[:, :, 1]]
    for a, b in (("hard", "model"), ("hard", "cv"), ("blend", "model"), ("blend", "hard")):
        d["pairs"][a+"-"+b] = {metric: pair(x, y) for metric, x, y in
                                zip(("mean", "near", "k1", "k5"), profiles[a], profiles[b])}
    out["dense"] = d


def events(runs):
    a = runs[0]
    check(all(x["active"] == a["active"] and x["events_episodes"] == a["events_episodes"]
              for x in runs), "jaw labels")
    row = dict(active=a["active"], episodes=a["events_episodes"])
    for k in ("precision", "recall", "f1", "wrong_direction", "tp", "fp", "fn"):
        vals = [r[k] for r in runs]
        row[k] = None if None in vals else np.mean(vals)
    return row


def evaluate(task, subset, fit, z, run):
    sizes, y, s = z["sizes"], z["y"], scales(fit)
    chosen = CFG["tasks"][task]
    n = len(sizes)
    active = np.abs(y[:, [34, 41]]).max(1) >= CFG["jaw_threshold"]
    counts = np.add.reduceat(active, np.cumsum(sizes)-sizes, dtype=np.int64)
    nz = counts[counts > 0]
    out = dict(n=n, windows=len(y), event_windows=int(counts.sum()), event_episodes=len(nz),
               scores={}, pairs={}, stress={})
    trials = defaultdict(list)
    moves = defaultdict(list)
    jaws = defaultdict(list)
    fruit = defaultdict(list)
    pressure = defaultdict(list)
    dense_rows = []
    cv = velocity(z["x"])

    def score(name, pred):
        val = errors(pred, y)
        trials[name].append(episode_mean(val, sizes))
        if len(nz):
            moves[name].append(episode_mean(val[active, 2, 2], nz))
        jaws[name].append(jaw_events(pred, z, CFG["jaw_threshold"]))
        if task == "fruit" and name in ("raw", "aligned", "q", "dq"):
            fruit["ee" if name == "raw" else name].append(val[:, 2, 0])

    score("cv", cv)
    for name in conditions(task):
        x = obs(z, s, task, name)
        for seed in CFG["seeds"]:
            m = load(task, seed, name, run)
            p = predict(m, x, s)
            score(name, p)
            if name == chosen:
                for rule in CFG["velocity_weight"]:
                    score(rule, combine(p, cv, rule))
                dense_rows.append(dense(z, p, cv))
            if name == "aligned" and task == "fruit":
                for ablation, cols in (("zero_q", slice(14, 26)), ("zero_dq", slice(40, 52))):
                    u = x.copy()
                    u[:, cols] = 0.
                    pressure[ablation].append(episode_mean(xyz10(predict(m, u, s), y), sizes))
                    del u
            if name in ("raw", "relative", "mask") and task == "buttons":
                for kind, level in product(("bias", "reference"), CFG["stress"]):
                    u = obs(perturb(z, kind, level), s, task, name)
                    e = xyz10(predict(m, u, s), y)
                    pressure[f"{name}_{kind}_{level}"].append(episode_mean(e, sizes))
                    del u
        del x
    summarize_dense(out, dense_rows)
    rows = {k: np.stack(r) for k, r in trials.items()}
    for k, v in rows.items():
        out["scores"][k] = dict(mean=v.mean((0, 1)), xyz=v[:, :, :, 0].mean(1),
                                events=events(jaws[k]), active=np.mean(moves[k]) if len(nz) else None)
    for k, r in pressure.items():
        ref = "aligned" if k.startswith("zero") else k.split("_")[0]
        out["stress"][k] = dict(mean=np.mean(r), pair=pair(r, rows[ref][:, :, 2, 0]))
    for k in ("relative", "mask", "aligned", *(
            CFG["fruit_only"] if task == "fruit" else [])):
        ref = chosen if k == "aligned" else "raw"
        out["pairs"][k+"-"+ref] = pair(rows[k][:, :, 2, 0], rows[ref][:, :, 2, 0])
    if len(nz):
        for k in ("relative", "mask"):
            out["pairs"][k+"-raw_active"] = pair(moves[k], moves["raw"])
    if task == "fruit":
        out["shift"] = analyze(fit, z, {k: np.mean(v, 0) for k, v in fruit.items()})
    print(task, subset, n, len(y), "dense", out["dense"]["windows"], flush=True)
    return out


def main():
    setup()
    meta = inputs()
    run = read(DATA/"training.json")
    check(run["stamp"] == stamp(), "training inputs")
    result = dict(training=digest(DATA/"training.json"), sources=sources(), sets={})
    for t in CFG["tasks"]:
        fit = cache(t, "new_fit", meta)
        for subset in CFG["subsets"]:
            result["sets"][t+"_"+subset] = evaluate(t, subset, fit, cache(t, subset, meta), run)
        del fit
    check(not torch.cuda.is_initialized(), "GPU")
    save(DATA/"results.json", result)


if __name__ == "__main__":
    main()
