"""Supervision ablations and one offline INTACT actor packet, without execution."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import bridge21
import fit22 as ref
from fit23 import plans, describe, paired
from fit24 import conflict
from fit25 import MotionHeads, labels, predict, N_PARAMS
from data22 import CFG, TASKS, SEEDS, load, read, save, sha, subset, write
from ports211 import require

VARIANTS = ("cls", "reg", "actor")


def decode(model, x, rep, sg):
    """Use a fixed current representation and normalized goals to decode one packet.

    V2.2 observations hold five chronological demonstration proxies at columns
    26:96, expressed about the measured endpoint. There is no issued-action log.
    For the upstream actor the 70 coordinates follow the direct90 first step.
    """
    n = len(x)
    require(x.shape == (n, 344) and rep.shape == (n, 96) and sg.shape == (n, 3, 2, 7),
            "goal/action contract")
    if getattr(model, "variant", None) == "actor":
        start = model.start(rep)
        goal = model.goal(sg.flatten(1))
        prev = model.action_encoder(x[:, None, 26:96].contiguous())[:, 0]
        packet = model.intent_actor.action_mean(start, goal-start, prev)
    else:
        base = getattr(model, "base", model)
        packet = base.motor(torch.cat([rep, sg.flatten(1)], 1))
    require(packet.shape == (n, 70), "one packet required")
    return packet.reshape(n, 5, 2, 7)


class Model(MotionHeads):
    def __init__(self, high, low, variant, *, core=None):
        require(variant in VARIANTS, "variant")
        super().__init__(high)
        self.variant = variant
        if variant == "actor":
            # Build after every shared parameter has received its V2.5 draw.
            # Only the two upstream components on this path are retained.
            core = low.build90(70, False) if core is None else core
            self.action_encoder = core.action_encoder
            self.intent_actor = core.intent_actor
            self.start = nn.Linear(96, 192)
            self.goal = nn.Linear(42, 192)
            self.base.motor.requires_grad_(False)
        else:
            (self.motion if variant == "reg" else self.delta).requires_grad_(False)

    def forward(self, x, variant):
        require(variant == self.variant and x.ndim == 2 and x.shape[1] == 344, "fixed input")
        # Mirror Heads.forward up to sg, exposing rep without running a second
        # motor or encoder. Pilot checks equality against the shared reference.
        base = self.base
        z = base.visual(x[:, 96:])
        rep = base.encoder(torch.cat([base.context(x[:, :96]), z, x[:, 26:96]], 1))
        ys = []
        for transition in base.transitions:
            z = z + transition(torch.cat([z, rep], 1))
            ys.append(z)
        h = torch.stack(ys, 1)
        rel = base.tracks(h)
        sg = base.goal(torch.cat([h, rel], -1)).view(-1, 3, 2, 7)
        return dict(hidden=h, visual=base.appearance(h), rel=rel, rep=rep, sg=sg,
                    packet=decode(self, x, rep, sg), logits=self.motion(h), delta=self.delta(h))

    def actor_signature(self):
        if self.variant != "actor":
            return {}
        return {k: bridge21.signature(getattr(self, k)) for k in ("intent_actor", "action_encoder")}

    def shared(self):
        return nn.ModuleList([self.base, self.motion, self.delta])


def objective(p, y, variant):
    require(variant in VARIANTS, "variant")
    loss = ref.losses(p, y)
    valid, moving = y["valid"], y["moving"]
    if variant != "reg":
        cls = F.binary_cross_entropy_with_logits(p["logits"], moving, reduction="none")
        loss = loss + .2 * (cls*valid).sum()/valid.sum().clamp_min(1.)
    if variant != "cls":
        active = (valid*moving).repeat_interleave(2, dim=-1)
        reg = F.smooth_l1_loss(p["delta"], y["delta"], reduction="none")
        loss = loss + .2 * (reg*active).sum()/active.sum().clamp_min(1.)
    return loss


def pilot(old):
    high, low = ref.setup()
    seed = SEEDS[0]
    previous = read(old/f"fruit_{seed}.json")
    with torch.random.fork_rng(devices=[]):
        # Share these exact instances with the reference roll-forward for a
        # first-packet equality check. No additional packets enter training.
        torch.manual_seed(seed)
        MotionHeads(high)  # consume the same draws as in the registered unit
        core = low.build90(70, False).eval()
        torch.manual_seed(seed)
        model = Model(high, low, "actor", core=core).eval()
        before = bridge21.signature(model)
        require(bridge21.signature(model.base) == previous["models"]["A"]["initial"]
                and sum(q.numel() for q in model.shared().parameters()) == N_PARAMS,
                "pilot initialization")
        x = torch.randn(4, 344)
        p = model(x, "actor")
        with torch.no_grad():
            baseline = model.base(x)
            require(all(torch.equal(baseline[k], p[k]) for k in ("hidden", "visual", "sg", "rel")),
                    "planner drift")
            z, goal = model.start(p["rep"]), model.goal(p["sg"].flatten(1))
            first = low.direct90(core, z, goal, x[:, 26:96].contiguous())[0][:, 0]
            difference = float((first-p["packet"].flatten(1)).abs().max())
            require(difference < 1.e-6, "upstream actor mismatch")
            shifts = []
            for j in range(3):
                changed = p["sg"].clone()
                changed[:, j] += .1
                shifts.append(float((decode(model, x, p["rep"], changed)-p["packet"]).norm()))
        # Isolate the packet loss, so other supervised terms cannot explain
        # gradients in the planner. No teacher targets enter the forward call.
        loss = F.smooth_l1_loss(p["packet"], torch.zeros_like(p["packet"]))
        p["sg"].retain_grad()
        loss.backward()
        def grad_norm(m):
            return sum(float(v.grad.norm()) for v in m.parameters() if v.grad is not None)
        norms = {k: grad_norm(m) for k, m in (
            ("actor", model.intent_actor), ("history", model.action_encoder),
            ("start", model.start), ("goal", model.goal),
            ("planner", model.base.goal), ("encoder", model.base.encoder))}
        horizons = [float(p["sg"].grad[:, j].norm()) for j in range(3)]
        evidence = [*shifts, *norms.values(), *horizons]
        require(np.isfinite(evidence).all() and min(evidence)>0 and not grad_norm(model.base.motor),
                "missing or unintended action gradient")
        require(bridge21.signature(model) == before, "pilot update")
    return dict(updates=0, direct90_max=difference, gradients=norms, by_horizon=horizons,
                shifts=shifts, parameters=sum(p.numel() for p in model.parameters()))


def run(w, old, task, seed, variant, replay=False):
    require(task in TASKS and seed in SEEDS and variant in VARIANTS and w.resolve() != old.resolve(),
            "invalid unit")
    high, low = ref.setup()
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
        model = Model(high, low, variant)
        initial = bridge21.signature(model.base)
        initial_all = bridge21.signature(model)
        initial_shared = bridge21.signature(model.shared())
        initial_actor = model.actor_signature()
        count = sum(p.numel() for p in model.parameters())
        keys = ("R", "A") if arm == "A" else (None, "E")
        descriptions = {}
        for j, key in enumerate(keys):
            if key:
                desc = describe(model.base, initial, stages[:j+1])
                paired(desc, previous["models"][key])
                require(desc["parameters"] == 241033 and
                        sum(p.numel() for p in model.shared().parameters()) == N_PARAMS and
                        ((count > N_PARAMS) == (variant == "actor")), "structure")
                descriptions[key] = dict(desc, initial_all=initial_all, parameters_all=count,
                                         initial_shared=initial_shared, initial_actor=initial_actor)
        if not replay:
            optim = torch.optim.AdamW(model.parameters(), lr=CFG["lr"],
                                      weight_decay=CFG["wd"], foreach=False)
        for key, (domain, indices) in zip(keys, stages, strict=True):
            if not replay:
                fold = "new_fit" if domain else "real_fit"
                fit = ref.features(subset(data, fold))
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
            terminal_actor = model.actor_signature()
            require(all(terminal_actor[k] != v for k,v in initial_actor.items()), "actor not updated")
            versions[key] = dict(descriptions[key], terminal=terminal, sha=sha(path),
                                 terminal_actor=terminal_actor)
            cosine[key] = conflict(model, real, variant)
            # cls has no learned delta and reg has no learned probability.
            # Preserve the fixed archive layout but never score an inactive head.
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
        print(tag, "800 updates, three matched checkpoints", count, cosine)
    return record
