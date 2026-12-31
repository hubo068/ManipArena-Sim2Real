"""Single-factor retraining with V2.2 weights used only for identity checks.

History is the five-row demonstration proxy. Neither the cache nor a zeroed
history stands for commands actually issued by a robot.
"""
import numpy as np
import torch

import bridge21
import fit22 as ref
from data22 import CFG, TASKS, SEEDS, S, WINDOWS, load, read, save, sha, subset, write
from ports211 import require

VARIANTS = ("wrist", "relation", "history")


def observe(x, variant):
    require(variant in VARIANTS and x.ndim == 2 and x.shape[1] == 344, "observation")
    view = "full" if variant == "relation" else "no_" + variant
    return ref.intervention(x, view)


def objective(pred, truth, variant):
    require(variant in VARIANTS, "ablation")
    if variant == "relation":
        # Zero just the two explicit pair penalties. The denominator still
        # counts every valid scalar in V2.2, including the original pair mask.
        # Do not detach the path from the goal head back into the track head.
        require(pred["rel"].shape == truth["rel"].shape == truth["mask"].shape
                and pred["rel"].shape[1:] == (3, 10), "pair channels")
        target = torch.cat([truth["rel"][..., :8], pred["rel"][..., 8:].detach()], -1)
        truth = dict(truth, rel=target)
    return ref.losses(pred, truth)


def pilot(old):
    """Synthetic, zero optimizer updates, with the actual V2.2 model."""
    high, _ = ref.setup()
    seed = SEEDS[0]
    prior = read(old/f"fruit_{seed}.json")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = ref.Heads(high)
        initial = bridge21.signature(model)
        require(initial == prior["models"]["A"]["initial"], "pilot initialization")
        x = torch.linspace(.1, 1., 4*344).reshape(4, 344)
        cuts = {}
        for name, lo, hi in (("wrist", 168, 312), ("history", 26, 96)):
            changed = x.clone()
            changed[:, lo:hi] += 1.
            observed = observe(x, name)
            require(torch.equal(observed, observe(changed, name))
                    and not observed[:, lo:hi].any()
                    and torch.equal(observed[:, :lo], x[:, :lo])
                    and torch.equal(observed[:, hi:], x[:, hi:]), "ablation leak")
            cuts[name] = hi-lo
        require(torch.equal(observe(x, "relation"), x), "relation changed inputs")
        p = model(x)
        truth = {k: torch.zeros_like(p[k]) for k in ("sg", "packet", "visual", "rel")}
        truth["mask"] = torch.ones_like(p["rel"])
        truth["mask"][0, 0, 4:6] = 0.
        truth["rel"] = p["rel"].detach() + .5
        # Hold the goal and packet outputs fixed to isolate the auxiliary loss.
        isolated = {k: v.detach() if k != "rel" else v for k, v in p.items()}
        full = ref.losses(isolated, truth)
        removed = objective(isolated, truth, "relation")
        grad = lambda loss: torch.autograd.grad(loss, p["rel"], retain_graph=True)[0]
        before, after = grad(full), grad(removed)
        require(torch.equal(before[..., :8], after[..., :8]) and after[..., :8].abs().sum() > 0
                and not after[..., 8:].any() and before[..., 8:].abs().sum() > 0, "pair gradient")
        alternate = truth["rel"].clone()
        alternate[..., 8:] += 3
        require(torch.equal(removed, objective(isolated, dict(truth, rel=alternate), "relation")),
                "pair target leakage")
        indirect = float(grad(objective(p, truth, "relation"))[..., 8:].norm())
        require(0 < indirect < float("inf") and bridge21.signature(model) == initial,
                "missing indirect gradient or parameter change")
    return dict(updates=0, initial=initial, masked=cuts, indirect_pair_gradient=indirect,
                direct_pair_gradient=float(after[..., 8:].norm()),
                movement_gradient=float(after[..., :8].norm()))


def plans(seed):
    real = ref.schedule(seed, 0, 400)
    sim = ref.schedule(seed, 1, 200)
    return {"A": ((0, real[:200]), (0, real[200:])),
            "E": ((1, sim), (0, real[:200]))}


def describe(model, initial, stages):
    real = np.concatenate([ix for domain, ix in stages if not domain])
    sim = [ix for domain, ix in stages if domain]
    return dict(initial=initial, parameters=sum(p.numel() for p in model.parameters()),
                steps=sum(len(ix) for _, ix in stages), real=int(real.size),
                sim=sum(int(ix.size) for ix in sim), real_stream=ref.fingerprint(real),
                sim_stream=ref.fingerprint(sim[0]) if sim else None,
                prefix=ref.fingerprint(real[:200]), unique_real=len(np.unique(real//WINDOWS)),
                unique_sim=len(np.unique(sim[0]//WINDOWS)) if sim else 0)


def paired(desc, baseline):
    expected = {k: v for k, v in baseline.items() if k not in ("terminal", "sha")}
    require(desc == expected, "unpaired V2.2 initialization, budget or input stream")


@torch.no_grad()
def predict(model, test, variant):
    pred = model(observe(test, variant))
    return {k: pred[k].numpy() * (.1 if k == "rel" else S) for k in ("sg", "packet", "rel")}


def run(w, old, task, seed, variant, replay=False):
    require(task in TASKS and seed in SEEDS and variant in VARIANTS and w.resolve() != old.resolve(),
            "invalid ablation or output directory")
    high, _ = ref.setup()
    tag = f"{task}_{seed}_{variant}"
    meta = w/(tag+".json")
    dest = w/(tag+".npz")
    weights = {key: w/f"{tag}_{key}.pt" for key in "RAE"}
    files = [meta, dest, *weights.values()]
    require(all(p.is_file() for p in files) if replay else all(not p.exists() for p in files),
            "incomplete replay or previous attempt")
    previous = read(old/f"{task}_{seed}.json")
    require(previous["task"] == task and previous["seed"] == seed and previous["updates"] == 800,
            "V2.2 unit")
    data = load(old/(task+".npz"))
    test = ref.features(subset(data, "real_check"))["obs"]
    versions, outputs = {}, {}
    for arm, stages in plans(seed).items():
        torch.manual_seed(seed)
        model = ref.Heads(high)
        initial = bridge21.signature(model)
        # Validate the entire arm before the first optimizer update.
        keys = ("R", "A") if arm == "A" else (None, "E")
        descriptions = {}
        for j, key in enumerate(keys):
            if key:
                descriptions[key] = describe(model, initial, stages[:j+1])
                paired(descriptions[key], previous["models"][key])
        if not replay:
            optim = torch.optim.AdamW(model.parameters(), lr=CFG["lr"],
                                      weight_decay=CFG["wd"], foreach=False)
        for key, (domain, indices) in zip(keys, stages, strict=True):
            if not replay:
                fit = ref.features(subset(data, "new_fit" if domain else "real_fit"))
                fit["obs"] = observe(fit["obs"], variant)
                losses = []
                for row in torch.from_numpy(indices):
                    y = {k: t.index_select(0, row) for k, t in fit.items()}
                    optim.zero_grad(set_to_none=True)
                    loss = objective(model(y["obs"]), y, variant)
                    loss.backward()
                    optim.step()
                    losses.append(loss.item())
                require(len(losses) == 200 and np.isfinite(losses).all(), "training divergence")
            if key is None:
                continue
            path = weights[key]
            if replay:
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            else:
                with path.open("xb") as f:
                    torch.save(model.state_dict(), f)
            versions[key] = dict(descriptions[key], terminal=bridge21.signature(model), sha=sha(path))
            for name, arr in predict(model, test, variant).items():
                require(np.isfinite(arr).all(), "nonfinite prediction")
                outputs[f"{key}_full_{name}"] = arr
    require(len({v["terminal"] for v in versions.values()}) == 3
            and versions["R"]["real_stream"] == versions["E"]["real_stream"]
            and not torch.cuda.is_initialized(), "checkpoint separation or resource drift")
    record = dict(task=task, seed=seed, variant=variant, updates=800, models=versions)
    if replay:
        stored = load(dest)
        require(record == read(meta) and stored.keys() == outputs.keys()
                and all(stored[k].dtype == v.dtype and np.array_equal(stored[k], v)
                        for k, v in outputs.items()), "prediction replay")
    else:
        save(dest, outputs)
        write(meta, record)
        print(tag, "800 updates, three matched checkpoints")
    return record
