"""Paired endpoint residuals. Fit on simulation only, then seal and read back both heads."""
import json
from pathlib import Path
import sys
import time
import hashlib
import numpy as np
import torch
from torch import nn
from base11 import CFG, HERE, TASKS, SEEDS, SUBSETS, check, digest, rows, observed, save_npz
from base10 import upstream, prev, cache, scaler
from head10 import XYZ, TWENTY
from train05 import setup, fingerprint, plan
from evaluate08 import predict


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def centered(image):
    check(image.ndim == 2 and image.shape[1] == 192 and np.isfinite(image).all(), "frame grid")
    a = image.astype("f").reshape(-1, 48, 4)
    return (a-a.mean(1, keepdims=True)).reshape(-1, 192)


def image_scale(fit):
    a = centered(fit)
    return a.mean(0, dtype=float).astype("f"), np.maximum(a.std(0, dtype=float), 1.e-4).astype("f")


def design(x, d, image, stats, enabled):
    m, s = stats
    visual = np.clip((centered(image)-m)/s, -3., 3.) if enabled else np.zeros_like(image, dtype="f")
    a = np.column_stack([x, d/CFG["scale_m"], visual]).astype("f")
    check(a.shape == (len(x), 250) and np.isfinite(a).all(), "causal features")
    return a


def estimate(anchor, residual):
    correction = residual.astype(float).reshape(-1, 2, 3)*CFG["scale_m"]
    correction /= np.maximum(1., np.linalg.norm(correction, axis=-1, keepdims=True)/CFG["cap_m"])
    return anchor+correction.reshape(-1, 6)


def model(seed):
    torch.manual_seed(seed)
    w = CFG["hidden"]
    return nn.Sequential(nn.Linear(250, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 6))


def data(work, tag, task, meta, fit, teacher):
    z = fit if tag == "new_fit" else cache(task, tag, meta)
    frames = work/f"frames_{task}_{tag}.npz"
    with np.load(frames, allow_pickle=False) as f:
        ix, img = f["rows"], f["x"]
        check(np.array_equal(ix, rows(z["sizes"], tag)), "video sample schedule")
    check(len(ix) == len(img), "image coverage")
    if tag == "real_check":
        obs = observed(task)
        check(np.array_equal(ix, [r["main"]["row"] for r in obs]) and
              np.array_equal(z["x"][ix], [r["main"]["x"] for r in obs]), "V1.0 origins")
    scales = scaler(fit)
    x = prev.feature(dict(x=z["x"][ix], start=z["start"][ix]), scales, task, "dq")
    delta = predict(teacher, x, scales)[:, TWENTY]
    anchor = z["x"][ix][:, XYZ].astype(float)+delta
    # No future label is returned on either evaluation fold.
    y = (z["y"][ix][:, TWENTY]-delta)/CFG["scale_m"] if tag == "new_fit" else None
    return dict(x=x, d=delta, image=img, ix=ix, anchor=anchor, y=y)


def matrix(dataset, stats, which):
    return design(dataset["x"], dataset["d"], dataset["image"], stats, which == "vision")


def optimize(a, b, order, seed):
    m = model(seed)
    info = dict(initial=fingerprint(m), parameters=sum(w.numel() for w in m.parameters()),
                loss=[], steps=len(order), samples=order.size, features=sha(a), labels=sha(b))
    optimizer = torch.optim.AdamW(m.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"], foreach=False)
    criterion = nn.SmoothL1Loss()
    inputs = torch.from_numpy(a)
    labels = torch.from_numpy(b)
    loss_sum = 0.
    for j, ids in enumerate(torch.from_numpy(order), 1):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(m(inputs.index_select(0, ids)), labels.index_select(0, ids))
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()
        if j % 400 == 0:
            info["loss"].append(loss_sum/400)
            loss_sum = 0.
    info["terminal"] = fingerprint(m)
    check(len(info["loss"]) == 6 and np.isfinite(info["loss"]).all()
          and info["terminal"] != info["initial"], "training endpoint")
    return m.eval(), info


@torch.inference_mode()
def endpoint(m, z, stats, which, benchmark=False):
    inputs = torch.from_numpy(matrix(z, stats, which))
    delta = m(inputs).numpy()
    result = estimate(z["anchor"], delta)
    check(np.isfinite(result).all(), "goal values")
    if not benchmark:
        return result
    times = []
    for i, x in enumerate(inputs.split(1)):
        start = time.perf_counter_ns()
        estimate(z["anchor"][i:i+1], m(x).numpy())
        times.append((time.perf_counter_ns()-start)/1.e6)
    return result, times


def train(work, task, seed):
    setup()
    meta, old = upstream()
    fit = cache(task, "new_fit", meta)
    teacher = prev.load(task, seed, "dq", old)
    z = data(work, "new_fit", task, meta, fit, teacher)
    stats = image_scale(z["image"])
    n = len(z["x"])
    check(n == 6144 and seed in SEEDS and task in TASKS, "predeclared budget")
    order = plan(seed, n)
    check(order.shape == (CFG["steps"], CFG["batch"]), "shape and training budget")
    rec = dict(task=task, seed=seed, teacher=fingerprint(teacher), order=sha(order), n=n, models={})
    stem = f"{task}_{seed}"
    pair = {}
    for key in ("state", "vision"):
        m, info = optimize(matrix(z, stats, key), z["y"], order, seed)
        file = work/f"{stem}_{key}.pt"
        with file.open("xb") as f:
            torch.save(m.state_dict(), f)
        info["file"] = digest(file)
        rec["models"][key] = info
        pair[key] = m
    check(len({v["initial"] for v in rec["models"].values()}) == 1, "initialization")
    out = dict(center=stats[0], scale=stats[1])
    for tag, domain in (("real_check", "real"), ("new_check", "sim")):
        eval_z = data(work, tag, task, meta, fit, teacher)
        out[domain+"_rows"] = eval_z["ix"]
        out[domain+"_d"] = eval_z["anchor"]
        for key, m in pair.items():
            value = endpoint(m, eval_z, stats, key, benchmark=domain == "real" and key == "vision")
            if isinstance(value, tuple):
                value, rec["vision_ms"] = value
            out[domain+"_"+key] = value
    check(not torch.cuda.is_initialized(), "unexpected GPU")
    save_npz(work/f"goals_{stem}.npz", **out)
    with (work/f"train_{stem}.json").open("x") as f:
        json.dump(rec, f, allow_nan=False)
    print(stem, "two frozen heads", CFG["steps"], n)


def audit(work):
    setup()
    meta, old = upstream()
    from science10 import population, check_scales
    _, norm = population(HERE.parents[1], meta)
    records = {}
    for task in TASKS:
        fit = cache(task, "new_fit", meta)
        check_scales(fit, norm if task == "blocks" else None)
        elapsed = []
        for seed in SEEDS:
            stem = f"{task}_{seed}"
            teacher = prev.load(task, seed, "dq", old)
            rec = json.loads((work/f"train_{stem}.json").read_bytes())
            check(rec["task"] == task and rec["seed"] == seed and rec["teacher"] == fingerprint(teacher)
                  and rec["n"] == 6144 and rec["order"] == sha(plan(seed, 6144)), "frozen batches")
            folds = {s:data(work, s, task, meta, fit, teacher) for s in SUBSETS}
            z = folds["new_fit"]
            stats = image_scale(z["image"])
            with np.load(work/f"goals_{stem}.npz", allow_pickle=False) as f:
                for value, key in zip(stats, ["center","scale"]):
                    check(np.array_equal(f[key], value), "fit-only image statistics")
                for key in ("state", "vision"):
                    m = model(seed)
                    info = rec["models"][key]
                    file = work/f"{stem}_{key}.pt"
                    check(fingerprint(m) == info["initial"] != info["terminal"]
                          and info["parameters"] == 20614 and info["steps"] == 2400
                          and info["samples"] == 614400 and len(info["loss"]) == 6
                          and np.isfinite(info["loss"]).all() and info["file"] == digest(file)
                          and info["features"] == sha(matrix(z, stats, key))
                          and info["labels"] == sha(z["y"]), "head training")
                    m.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
                    m.eval()
                    check(fingerprint(m) == info["terminal"], "weight identity")
                    for tag, dom in (("new_check","sim"), ("real_check","real")):
                        batch = folds[tag]
                        again = endpoint(m, batch, stats, key)
                        check(np.array_equal(f[dom+"_"+key], again) and
                              np.array_equal(f[dom+"_d"], batch["anchor"]) and
                              np.array_equal(f[dom+"_rows"], batch["ix"]), "replayed endpoint")
            elapsed.extend(rec["vision_ms"])
        check(len(elapsed) == 7*CFG["tasks"][task][2] and np.isfinite(elapsed).all(), "callback timing")
        records[task] = dict(fit_windows=len(z["x"]), goal_head_p95_ms=float(np.percentile(elapsed, 95)),
                             sim_check=len(folds["new_check"]["x"]), real_check=len(folds["real_check"]["x"]))
    (work/"training.json").write_text(json.dumps(dict(tasks=records, heads=42, steps=100800),
                                                allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    train(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]))
