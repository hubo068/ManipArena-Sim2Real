"""Five paired fits per task and seed. Reopen checkpoints and replay the feature path."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from base12 import (CFG, ROOT, SEEDS, SOURCES, SUBSETS, TASKS, check, digest, masks,
                    save_npz)
from base10 import upstream, prev, scaler, cache
from train11 import centered, data, estimate, model, sha
from train05 import setup, fingerprint, plan
from head10 import make
from train10 import fit as train_controller
from control12 import examples

GROUPS = SOURCES+("unmatched", "matched")


def visual(z, key):
    x = z["image"][:, SOURCES.index(key)]
    return x if key == "object" else centered(x)


def scale(z, mask, key):
    v = visual(z, key)[mask]
    check(len(v) == 4096 and np.isfinite(v).all(), "visual reference")
    return np.stack([v.mean(0, dtype=float), np.maximum(v.std(0, dtype=float),1.e-4)]).astype("f")


def design(z, stats, key, diagnostics=None):
    v = visual(z, key)
    a = (v-stats[0])/stats[1]
    if diagnostics is not None:
        diagnostics["clip_pct"] = float(100*np.mean(np.abs(a)>3))
        if key == "object":
            diagnostics["active"] = float(v[:,::16].sum(1).mean())
    x = np.column_stack([z["x"], z["d"]/CFG["scale_m"], np.clip(a,-3.,3.)]).astype("f")
    check(x.shape == (len(a),250) and np.isfinite(x).all(), "visual design")
    return x


@torch.inference_mode()
def predict(m, x, anchor):
    value = estimate(anchor, m(torch.from_numpy(x)).numpy())
    check(value.shape == anchor.shape and np.isfinite(value).all(), "endpoint values")
    return value


def optimize(x, y, order, seed):
    m = model(seed)
    initial = fingerprint(m)
    opt = torch.optim.AdamW(m.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"], foreach=False)
    loss = torch.nn.SmoothL1Loss()
    a, b = torch.from_numpy(x), torch.from_numpy(y)
    curve = []
    for ids in torch.from_numpy(order):
        opt.zero_grad(set_to_none=True)
        cost = loss(m(a.index_select(0, ids)), b.index_select(0, ids))
        cost.backward()
        opt.step()
        curve.append(cost.item())
    return m, dict(initial=initial, terminal=fingerprint(m), steps=len(order),
                   parameters=sum(p.numel() for p in m.parameters()),
                   loss=np.mean(np.array(curve).reshape(-1,400), 1).tolist())


def fit_or_reload(work, stem, key, seed, x, y, order, records, audit):
    goal = key in SOURCES
    path = work/f"{stem}_{key}.pt"
    n, steps = (4096, 800) if goal else (18432, 1200)
    check(x.shape == (n,250 if goal else 67) and y.shape == (n,6) and
          x.dtype == y.dtype == np.float32 and np.isfinite(y).all()
          and np.isfinite(x).all() and order.shape == (steps,256), "fixed budget or tensors")
    signature = dict(features=sha(x), labels=sha(y), order=sha(order), samples=order.size)
    ref = model(seed) if goal else make(seed)
    start = fingerprint(ref)
    if not audit:
        if goal:
            m, rec = optimize(x, y, order, seed)
        else:
            m, rec = train_controller(x, y, order, seed, True, steps)
        check(fingerprint(m) == rec["terminal"], "training record")
        with path.open("xb") as f:
            torch.save(m.state_dict(), f)
        records[key] = dict(**rec, **signature, file=digest(path))
    info = records[key]
    check(info["initial"] == start != info["terminal"] and info["steps"] == steps
          and info["parameters"] == (20614 if goal else 8902) and len(info["loss"]) == steps//400
          and np.isfinite(info["loss"]).all() and info["file"] == digest(path)
          and all(info[k] == v for k,v in signature.items()), "checkpoint or batch mismatch")
    ref.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    check(fingerprint(ref) == info["terminal"], "checkpoint parameters")
    return ref.eval()


def partition(work, task):
    with np.load(work/f"frames_{task}_new_fit.npz", allow_pickle=False) as f:
        return masks(f["episode"])


def unit(work, task, seed, meta, old, training, audit):
    stem = f"{task}_{seed}"
    path = work/f"train_{stem}.json"
    teacher = prev.load(task, seed, "dq", old)
    folds = {s:data(work, s, task, meta, training, teacher) for s in SUBSETS}
    hi, low = partition(work, task)
    z = folds["new_fit"]
    check(z["y"].shape == (6144,6) and all(folds[s]["y"] is None for s in SUBSETS[1:]),
          "no evaluation labels")
    header = dict(task=task, seed=seed, teacher=fingerprint(teacher),
                  estimator_rows=sha(z["ix"][hi]), controller_rows=sha(z["ix"][low]))
    rec = json.loads(path.read_bytes()) if audit else dict(**header, models={})
    check(all(rec[k] == v for k,v in header.items()), "model identity")
    records = rec["models"]
    stacked = [z["anchor"][low]]
    out = {}
    diagnostics = {}
    order = plan(seed, int(hi.sum()))[:CFG["goal_steps"]]
    for key in SOURCES:
        stats = scale(z, hi, key)
        out[key+"_scale"] = stats
        x = design(z, stats, key)
        m = fit_or_reload(work, stem, key, seed, x[hi], z["y"][hi], order, records, audit)
        stacked.append(predict(m, x[low], z["anchor"][low]))
        diagnostics[key] = {}
        for dom, tag in (("sim","new_check"),("real","real_check")):
            batch = folds[tag]
            out[dom+"_rows"], out[dom+"_d"] = batch["ix"], batch["anchor"]
            a = design(batch, stats, key, diagnostics[key].setdefault(dom, {}))
            out[dom+"_"+key] = predict(m, a, batch["anchor"])
    estimates = np.stack(stacked, axis=1)
    a, b, labels = examples(training, seed, task, scaler(training), teacher, z["ix"][low], estimates)
    check(np.array_equal(a[:,:58], b[:,:58]) and np.array_equal(a[:,64:], b[:,64:])
          and not np.array_equal(a[:,58:64], b[:,58:64]), "controller intervention")
    order = plan(seed, len(labels))[:CFG["control_steps"]]
    for key, x in (("unmatched",a), ("matched",b)):
        fit_or_reload(work, stem, key, seed, x, labels, order, records, audit)
    check(set(records) == set(GROUPS), "model grid")
    for group in (SOURCES,GROUPS[3:]):
        for k in ("initial","labels","order","samples","steps"):
            check(len({records[name][k] for name in group}) == 1, "unpaired "+k)
    pred = work/f"goals_{stem}.npz"
    if audit:
        check(sha(estimates) == rec["controller_goals"], "distribution match")
        with np.load(pred, allow_pickle=False) as f:
            check(set(f.files) == set(out) and all(np.array_equal(f[k],v) for k,v in out.items()),
                  "replayed predictions or scales")
    else:
        save_npz(pred, **out)
        rec["controller_goals"] = sha(estimates)
        with path.open("x", encoding="utf8") as f:
            json.dump(rec, f, allow_nan=False)
    check(not torch.cuda.is_initialized(), "GPU")
    return diagnostics


def audit(work):
    from science10 import population, check_scales
    setup()
    meta, old = upstream()
    _, norm = population(ROOT, meta)
    tasks = {}
    for task in TASKS:
        training = cache(task,"new_fit",meta)
        check_scales(training, norm if task == "blocks" else None)
        scores = [unit(work, task, seed, meta, old, training, True) for seed in SEEDS]
        check(all(x == scores[0] for x in scores), "preprocessing drift")
        tasks[task] = dict(diagnostics=scores[0], estimator=4096, controller=2048)
        print("reloaded and replayed", task, 35)
    (work/"training.json").write_text(json.dumps(dict(heads=105, steps=100800, tasks=tasks),
                                                 allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    setup()
    work, task, seed = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
    check(task in TASKS and seed in SEEDS, "unregistered training")
    meta, old = upstream()
    unit(work, task, seed, meta, old, cache(task,"new_fit",meta), False)
    print(task, seed, "3 x 800 + 2 x 1200 endpoint and feedback updates")
