"""V2.4 fixed-budget view selection and sparse supervision, offline CPU only."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import bridge21
import fit22 as ref
from fit23 import plans, describe, paired
from data22 import CFG, TASKS, SEEDS, S, load, read, save, sha, subset, write
from ports211 import require

VARIANTS = ("dual", "gate", "semantic")
SCALE = .1


class MultiView(nn.Module):
    def __init__(self, high):
        super().__init__()
        # The V2.2 RNG stream must finish drawing all base parameters first.
        self.base = ref.Heads(high)
        self.logits = nn.Linear(216, 3)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)
        self.semantic = nn.Linear(96, 6)

    def inputs(self, x, variant):
        require(x.ndim == 2 and x.shape[1] == 344 and variant in VARIANTS, "camera input")
        grids = x[:, 96:312]
        if variant == "dual":
            gate = x.new_tensor([[0., 1., 1.]]).expand(len(x), -1)
        else:
            # Per-window RGB summaries and differences. No identities or labels.
            gate = 3 * self.logits(grids).softmax(dim=1)
        visual = grids.reshape(-1, 3, 72) * gate.unsqueeze(-1)
        candidates = x[:, 312:] * gate[:, :1]
        return torch.cat((x[:, :96], visual.flatten(1), candidates), dim=1), gate

    def forward(self, x, variant):
        z, gate = self.inputs(x, variant)
        pred = self.base(z)
        return dict(pred, gate=gate, semantic=self.semantic(pred["hidden"][:, 2]))


def labels(rows, tag):
    require(tag in ("real_fit", "new_fit"), "no held-out targets in fitting")
    target = rows[tag+"_y"]
    mask = rows[tag+"_mask"]
    require(target.shape == mask.shape == (192, 6) and np.isfinite(target).all()
            and mask.any() and np.isin(mask, (0, 1)).all() and np.array_equal(mask[:, ::2], mask[:, 1::2]),
            "semantic supervision shape or validity")
    return dict(sem=torch.tensor(np.where(mask, target, 0.) / SCALE, dtype=torch.float32),
                valid=torch.tensor(mask, dtype=torch.float32))


def objective(p, y, variant):
    require(variant in VARIANTS, "variant")
    total = ref.losses(p, y)
    if variant != "semantic":
        return total
    value = F.smooth_l1_loss(p["semantic"], y["sem"], reduction="none")
    return total + .2 * (value * y["valid"]).sum() / y["valid"].sum().clamp_min(1.)


def angle(a, b):
    x, y = (torch.cat([g.detach().flatten() for g in gradients]).double()
            for gradients in (a, b))
    denom = x.norm() * y.norm()
    require(0 < float(denom) < float("inf"), "undefined gradient cosine")
    return float(((x @ y) / denom).clamp(-1., 1.))


def conflict(model, train, variant):
    """Compare two batch-mean SmoothL1 gradients at a fixed checkpoint."""
    params = tuple(model.base.encoder.parameters())
    pred = model(train["obs"], variant)
    act = F.smooth_l1_loss(pred["packet"], train["packet"])
    goal = F.smooth_l1_loss(pred["sg"][:, 2], train["sg"][:, 2])
    return angle(torch.autograd.grad(act, params, retain_graph=True),
                 torch.autograd.grad(goal, params))


@torch.no_grad()
def predict(model, test, variant):
    pred = model(test, variant)
    gate = pred["gate"]
    total = 2. if variant == "dual" else 3.
    require((gate >= 0).all() and (gate.sum(dim=1)-total).abs().max() < 1.e-5,
            "camera normalization")
    result = {"full_"+k: pred[k].numpy() * (.1 if k == "rel" else S)
              for k in ("sg", "packet", "rel")}
    result.update(gate=gate.numpy(), semantic=pred["semantic"].numpy()*SCALE)
    require(all(np.isfinite(arr).all() for arr in result.values()), "nonfinite output")
    return result


def pilot(old):
    high, _ = ref.setup()
    seed = SEEDS[0]
    previous = read(old/f"fruit_{seed}.json")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = MultiView(high).eval()
        before = bridge21.signature(model)
        require(bridge21.signature(model.base) == previous["models"]["A"]["initial"],
                "pilot base drift")
        x = torch.randn(5, 344)
        require(torch.equal(model.inputs(x, "gate")[0], x), "identity initialization")
        changed = x.clone()
        changed[:, 96:168] += 1.
        changed[:, 312:] -= 1.
        require(torch.equal(model(x, "dual")["packet"], model(changed, "dual")["packet"]),
                "front view reached dual")
        p = model(x, "semantic")
        y = {k: torch.zeros_like(p[k]) for k in ("packet", "sg", "visual", "rel")}
        y.update(mask=torch.ones_like(p["rel"]), sem=p["semantic"].detach()+.25,
                 valid=torch.ones_like(p["semantic"]), obs=x)
        loss = objective(p, y, "semantic")
        gradients = torch.autograd.grad(loss, (model.logits.weight, model.semantic.weight))
        norms = [float(g.norm()) for g in gradients]
        require(min(norms) > 0 and np.isfinite(norms).all(), "inactive auxiliary or gate")
        altered = dict(y, sem=-y["sem"])
        require(torch.equal(objective(p, y, "gate"), objective(p, altered, "gate"))
                and torch.equal(model(x, "gate")["packet"], p["packet"]), "label path")
        cosine = conflict(model, y, "gate")
        require(before == bridge21.signature(model), "pilot update")
    return dict(updates=0, gate_gradient=norms[0], semantic_gradient=norms[1],
                cosine=cosine, parameters=sum(p.numel() for p in model.parameters()))


def run(w, old, task, seed, variant, replay=False):
    require(task in TASKS and seed in SEEDS and variant in VARIANTS and w.resolve() != old.resolve(),
            "invalid unit")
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
    test = torch.tensor(data["real_check_obs"], dtype=torch.float32)
    real = ref.features(subset(data, "real_fit"))
    versions, outputs, cosine = {}, {}, {}
    for arm, stages in plans(seed).items():
        torch.manual_seed(seed)
        model = MultiView(high)
        initial = bridge21.signature(model.base)
        initial_all = bridge21.signature(model)
        count = sum(p.numel() for p in model.parameters())
        keys = ("R", "A") if arm == "A" else (None, "E")
        descriptions = {}
        for j, key in enumerate(keys):
            if key:
                desc = describe(model.base, initial, stages[:j+1])
                paired(desc, previous["models"][key])
                require(desc["parameters"] == 241033 and count == 242266, "structure")
                descriptions[key] = dict(desc, initial_all=initial_all, parameters_all=count)
        if not replay:
            optim = torch.optim.AdamW(model.parameters(), lr=CFG["lr"],
                                      weight_decay=CFG["wd"], foreach=False)
        for key, (domain, indices) in zip(keys, stages, strict=True):
            if not replay:
                fold = "new_fit" if domain else "real_fit"
                fit = ref.features(subset(data, fold))
                if variant == "semantic":
                    with np.load(w/f"sem_{task}.npz", allow_pickle=False) as f:
                        fit.update(labels(f, fold))
                model.train()
                losses = []
                for row in torch.from_numpy(indices):
                    y = {k: t.index_select(0, row) for k, t in fit.items()}
                    optim.zero_grad(set_to_none=True)
                    loss = objective(model(y["obs"], variant), y, variant)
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
    record = dict(task=task, seed=seed, variant=variant, updates=800, models=versions, cosine=cosine)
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
