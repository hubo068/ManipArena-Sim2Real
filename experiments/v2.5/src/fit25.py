"""Fixed three-view H-JEPA subnetwork, split motion labels and encoder projection.

The extra heads read a predicted latent only. Neither labels nor head outputs
feed the goal or the action path. This module cannot send commands.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import bridge21
import fit22 as ref
from fit23 import plans, describe, paired
from fit24 import conflict, SCALE
from data22 import CFG, TASKS, SEEDS, S, load, read, save, sha, subset, write
from ports211 import require

VARIANTS = ("motion", "coord", "joint")
N_PARAMS = 241906


class MotionHeads(nn.Module):
    def __init__(self, high):
        super().__init__()
        self.base = ref.Heads(high)  # preserve V2.2 parameter initialization
        self.motion = nn.Linear(96, 3)
        self.delta = nn.Linear(96, 6)

    def forward(self, x, variant):
        require(variant in VARIANTS and x.ndim == 2 and x.shape[1] == 344, "fixed input")
        pred = self.base(x)
        h = pred["hidden"]
        return dict(pred, logits=self.motion(h), delta=self.delta(h))


def labels(rows, tag):
    require(tag in ("real_fit", "new_fit"), "held-out relation targets")
    target, mask = rows[tag+"_y"], rows[tag+"_mask"]
    require(target.shape == mask.shape == (192, 3, 6) and np.isfinite(target).all()
            and np.isin(mask, (0, 1)).all()
            and np.array_equal(mask[..., ::2], mask[..., 1::2]), "relation mask")
    value = np.where(mask, target, 0.).astype(np.float32)
    px = value.reshape(192, 3, 3, 2) * np.array([320, 180], dtype=np.float32)
    moving = np.linalg.norm(px, axis=-1) >= 8
    return dict(valid=torch.tensor(mask[..., ::2], dtype=torch.float32),
                moving=torch.tensor(moving, dtype=torch.float32),
                delta=torch.from_numpy(value / SCALE))


def objective(p, y, variant):
    require(variant in VARIANTS, "variant")
    total = ref.losses(p, y)
    if variant == "coord":
        return total
    valid, moving = y["valid"], y["moving"]
    cls = F.binary_cross_entropy_with_logits(p["logits"], moving, reduction="none")
    reg = F.smooth_l1_loss(p["delta"], y["delta"], reduction="none")
    active = (valid * moving).repeat_interleave(2, dim=-1)
    return (total + .2 * (cls*valid).sum()/valid.sum().clamp_min(1.)
            + .2 * (reg*active).sum()/active.sum().clamp_min(1.))


def project(packet, goals, enabled):
    """Return the additive correction and dot products, before the optimizer."""
    a = packet.double()
    g = goals.double()
    dot = g @ a
    norm = a @ a
    if enabled and norm.item() > 0:
        # Each row is already weighted 1/3 in the total loss.
        change = (-dot.clamp_max(0) / norm)[:, None] * a
        return change.sum(0), dot, (g + change) @ a
    return torch.zeros_like(a), dot, dot


def backward(model, pred, y, variant):
    """Only modify the base encoder. Other losses and parameters keep their gradients."""
    params = tuple(model.base.encoder.parameters())

    def grad(loss):
        parts = torch.autograd.grad(loss, params, retain_graph=True)
        return torch.cat([v.detach().flatten() for v in parts])

    act = grad(F.smooth_l1_loss(pred["packet"], y["packet"]))
    goals = torch.stack([grad(F.smooth_l1_loss(pred["sg"][:, j], y["sg"][:, j])/3)
                         for j in range(3)])
    adjust, before, after = project(act, goals, variant != "motion")
    loss = objective(pred, y, variant)
    loss.backward()
    if variant != "motion":
        for p, v in zip(params, adjust.split([p.numel() for p in params]), strict=True):
            p.grad.add_(v.view_as(p).to(p.dtype))
    return loss.item(), before.numpy(), after.numpy()


def audit_steps(rows, variant):
    require(variant in VARIANTS and set(rows) == {"dot", "after"}, "gradient fields")
    require(all(x.shape == (4, 200, 3) and x.dtype == np.float64 and np.isfinite(x).all()
                for x in rows.values()), "gradient ledger")
    dot, after = rows["dot"], rows["after"]
    desired = dot if variant == "motion" else np.maximum(dot, 0.)
    require(np.allclose(after, desired, rtol=1.e-10, atol=1.e-12), "gradient mismatch")
    counts = (dot < 0).sum(1)
    return dict(conflicts=counts.tolist(),
                corrections=(counts if variant != "motion" else np.zeros_like(counts)).tolist())


@torch.no_grad()
def predict(model, test, variant):
    pred = model(test, variant)
    result = {"full_"+k: pred[k].numpy() * (.1 if k == "rel" else S)
              for k in ("sg", "packet", "rel")}
    # For coord these two untrained fields must be excluded from relation scoring.
    result.update(prob=pred["logits"].sigmoid().numpy(), delta=pred["delta"].numpy()*SCALE)
    require(all(np.isfinite(arr).all() for arr in result.values()), "nonfinite predictions")
    return result


def pilot(old):
    high, _ = ref.setup()
    seed = SEEDS[0]
    previous = read(old/f"fruit_{seed}.json")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = MotionHeads(high).eval()
        before = bridge21.signature(model)
        count = sum(p.numel() for p in model.parameters())
        require(bridge21.signature(model.base) == previous["models"]["A"]["initial"]
                and count == N_PARAMS, "pilot drift")
        x = torch.randn(5, 344)
        p = model(x, "joint")
        y = {k: torch.zeros_like(p[k]) for k in ("packet", "sg", "visual", "rel")}
        y.update(mask=torch.ones_like(p["rel"]), delta=p["delta"].detach()+.25,
                 valid=torch.ones_like(p["logits"]), moving=torch.ones_like(p["logits"]), obs=x)
        loss, dot, after = backward(model, p, y, "joint")
        norms = [float(m.weight.grad.norm()) for m in (model.motion, model.delta)]
        require(min(norms) > 0 and np.isfinite([*norms, loss]).all()
                and np.allclose(after, np.maximum(dot, 0.), atol=1.e-12, rtol=1.e-10),
                "pilot gradient")
        changed = dict(y, delta=-y["delta"])
        require(torch.equal(objective(p, y, "coord"), objective(p, changed, "coord"))
                and torch.equal(model(x, "coord")["packet"], p["packet"]), "label leakage")
        cosine = conflict(model, y, "joint")
        require(before == bridge21.signature(model), "pilot update")
    return dict(updates=0, gradients=norms, cosine=cosine, parameters=count)

def run(w, old, task, seed, variant, replay=False):
    require(task in TASKS and seed in SEEDS and variant in VARIANTS and w.resolve() != old.resolve(),
            "invalid unit")
    high, _ = ref.setup()
    tag = f"{task}_{seed}_{variant}"
    meta = w/(tag+".json")
    dest = w/(tag+".npz")
    weights = {key: w/f"{tag}_{key}.pt" for key in "RAE"}
    journal = w/(tag+"_steps.npz")
    files = [meta, dest, journal, *weights.values()]
    steps = dict(dot=[], after=[])
    require(all(p.is_file() for p in files) if replay else all(not p.exists() for p in files),
            "incomplete replay or previous attempt")
    previous = read(old/f"{task}_{seed}.json")
    require(previous["task"] == task and previous["seed"] == seed and previous["updates"] == 800,
            "V2.2 unit")
    data = load(old/(task+".npz"))
    test = torch.tensor(data["real_check_obs"], dtype=torch.float32)
    real = ref.features(subset(data, "real_fit"))
    versions, outputs, cosine = {}, {}, {}
    for arm, stages in plans(seed).items():
        torch.manual_seed(seed)
        model = MotionHeads(high)
        initial = bridge21.signature(model.base)
        initial_all = bridge21.signature(model)
        count = sum(p.numel() for p in model.parameters())
        keys = ("R", "A") if arm == "A" else (None, "E")
        descriptions = {}
        for j, key in enumerate(keys):
            if key:
                desc = describe(model.base, initial, stages[:j+1])
                paired(desc, previous["models"][key])
                require(desc["parameters"] == 241033 and count == N_PARAMS, "structure")
                descriptions[key] = dict(desc, initial_all=initial_all, parameters_all=count)
        if not replay:
            optim = torch.optim.AdamW(model.parameters(), lr=CFG["lr"],
                                      weight_decay=CFG["wd"], foreach=False)
        for key, (domain, indices) in zip(keys, stages, strict=True):
            if not replay:
                fold = "new_fit" if domain else "real_fit"
                fit = ref.features(subset(data, fold))
                if variant != "coord":
                    with np.load(w/f"sem_{task}.npz", allow_pickle=False) as f:
                        fit.update(labels(f, fold))
                model.train()
                losses, dots, afters = [], [], []
                for row in torch.from_numpy(indices):
                    y = {k: t.index_select(0, row) for k, t in fit.items()}
                    optim.zero_grad(set_to_none=True)
                    loss, dot, after = backward(model, model(y["obs"], variant), y, variant)
                    dots.append(dot)
                    afters.append(after)
                    optim.step()
                    losses.append(loss)
                steps["dot"].append(dots)
                steps["after"].append(afters)
                require(len(losses) == 200 and np.isfinite(losses).all(), "training divergence")
            if key is None:
                continue
            path = weights[key]
            if replay:
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            else:
                with path.open("xb") as f:
                    torch.save(model.state_dict(), f)
            model.eval()
            terminal = bridge21.signature(model)
            versions[key] = dict(descriptions[key], terminal=terminal, sha=sha(path))
            cosine[key] = conflict(model, real, variant)
            for name, arr in predict(model, test, variant).items():
                outputs[f"{key}_{name}"] = arr
            require(bridge21.signature(model) == terminal, "diagnostic changed weights")
    require(len({v["terminal"] for v in versions.values()}) == 3
            and len({v["initial_all"] for v in versions.values()}) == 1
            and versions["R"]["real_stream"] == versions["E"]["real_stream"]
            and not torch.cuda.is_initialized(), "unpaired arms")
    if replay:
        rows = load(journal)
    else:
        rows = {k: np.asarray(v) for k, v in steps.items()}
        save(journal, rows)
    record = dict(task=task, seed=seed, variant=variant, updates=800, models=versions,
                  cosine=cosine, steps_sha=sha(journal), **audit_steps(rows, variant))
    if replay:
        stored = load(dest)
        require(record == read(meta) and stored.keys() == outputs.keys()
                and all(stored[k].dtype == v.dtype and np.array_equal(stored[k], v)
                        for k, v in outputs.items()), "prediction replay")
    else:
        save(dest, outputs)
        write(meta, record)
        print(tag, "800 updates, three matched checkpoints", cosine)
    return record
