"""Execution-aligned pose supervision and paired INTACT action-path ablations.

The input window, auxiliary labels and encoder match V2.6. Only the middle
pose target changes from row t+10 to t+5. No packet generated here is sent
to a controller.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import bridge21
import fit22 as ref
import fit26
from fit23 import plans, describe, paired
from fit24 import conflict
from fit25 import MotionHeads, labels, predict, N_PARAMS
from data22 import CFG, TASKS, SEEDS, load, read, save, sha, subset, write
from ports211 import require


VARIANTS = ("aligned", "matched", "nohist", "nogoal", "nostate")
CUT = {"nohist": "action_encoder", "nogoal": "goal", "nostate": "start"}


def aligned_features(data):
    """The last normalized packet row is already relative to the same origin."""
    fit = ref.features(data)
    packet, sg = fit["packet"], fit["sg"]
    require(packet.shape == (len(sg), 5, 2, 7) and sg.shape[1:] == (3, 2, 7)
            and torch.allclose(packet[:, 1], sg[:, 0]), "unaligned input")
    fit["sg"] = torch.stack((sg[:, 0], packet[:, 4], sg[:, 2]), 1)
    return fit


class Matched(nn.Module):
    """No explicit state-intent product. Same 3 layers, norm, activation and split."""

    def __init__(self):
        super().__init__()
        layers = []
        for width in (576, 1064, 1064):
            layers.extend((nn.Linear(width, 1064), nn.LayerNorm(1064), nn.GELU()))
        self.net = nn.Sequential(*layers, nn.Linear(1064, 140))

    def action_mean(self, start, intent, prev):
        return self.net(torch.cat([start, intent, prev], 1)).chunk(2, dim=1)[0]


def decode(model, x, rep, sg):
    n = len(x)
    require(x.shape == (n, 344) and rep.shape == (n, 96) and sg.shape == (n, 3, 2, 7)
            and model.variant in VARIANTS, "decoder input")
    # Cut only one embedding, including its bias. In particular no start signal
    # can leak into the difference in nostate. The upstream planner is unchanged.
    zero = rep.new_zeros((n, 192))
    start = zero if model.variant == "nostate" else model.start(rep)
    goal = zero if model.variant == "nogoal" else model.goal(sg.flatten(1))
    prev = zero if model.variant == "nohist" else model.action_encoder(x[:, None, 26:96].contiguous())[:, 0]
    packet = model.intent_actor.action_mean(start, goal-start, prev)
    require(packet.shape == (n, 70), "one packet required")
    return packet.reshape(n, 5, 2, 7)


class Model(fit26.Model):
    def __init__(self, high, low, variant, *, core=None):
        require(variant in VARIANTS, "variant")
        super().__init__(high, low, "actor", core=core)
        self.variant = variant
        if variant == "matched":
            # Replace after consuming exactly the same draws for shared layers.
            self.intent_actor = Matched()
        if variant in CUT:
            getattr(self, CUT[variant]).requires_grad_(False)

    def actor_signature(self):
        return {k: bridge21.signature(getattr(self, k))
                for k in ("intent_actor", "action_encoder", "start", "goal")}

    def forward(self, x, variant):
        require(variant == self.variant and x.ndim == 2 and x.shape[1] == 344, "fixed input")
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


def capacity(model):
    """Nominal parameters and mean-path actor budget, before branch-specific masks."""
    actor = sum(p.numel() for p in model.intent_actor.parameters())
    head = model.intent_actor.net[-1]
    require(head.out_features == 140, "unexpected variance output")
    return dict(parameters=sum(p.numel() for p in model.parameters()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                actor=actor, actor_mean=actor-70*(head.in_features+1))


def pilot(old):
    high, low = ref.setup()
    seed = SEEDS[0]
    previous = read(old/f"fruit_{seed}.json")
    evidence = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.randn(4, 344)
        for v in VARIANTS:
            torch.manual_seed(seed)
            MotionHeads(high)
            core = low.build90(70, False).eval()
            torch.manual_seed(seed)
            model = Model(high, low, v, core=core).eval()
            before = bridge21.signature(model)
            require(bridge21.signature(model.base) == previous["models"]["A"]["initial"]
                    and sum(q.numel() for q in model.shared().parameters()) == N_PARAMS,
                    "pilot initialization")
            p = model(x, v)
            with torch.no_grad():
                if v == "aligned":
                    baseline = model.base(x)
                    rep, sg = p["rep"], p["sg"]
                    z, goal = model.start(rep), model.goal(sg.flatten(1))
                    first = low.direct90(core, z, goal, x[:, 26:96].contiguous())[0][:, 0]
                    difference = float((first-p["packet"].flatten(1)).abs().max())
                    require(difference < 1.e-6, "upstream action mean")
                require(all(torch.equal(baseline[k], p[k]) for k in ("hidden", "visual", "sg", "rel"))
                        and torch.equal(rep, p["rep"]), "planner drift")
                changed_x = x.clone()
                changed_x[:, 26:96] += .1
                def shift(obs, state, targets):
                    return float((decode(model, obs, state, targets)-p["packet"]).norm())
                shifts = [shift(changed_x, rep, sg), shift(x, rep+.1, sg)]
                for j in range(3):
                    changed = sg.clone()
                    changed[:, j] += .1
                    shifts.append(shift(x, rep, changed))
            p["sg"].retain_grad()
            F.smooth_l1_loss(p["packet"], torch.zeros_like(p["packet"])).backward()
            modules = dict(actor=model.intent_actor, history=model.action_encoder, start=model.start,
                           goal=model.goal, planner=model.base.goal, encoder=model.base.encoder)
            gradients = {k: sum(float(t.grad.norm()) for t in m.parameters() if t.grad is not None)
                         for k, m in modules.items()}
            by_horizon = ([0.]*3 if p["sg"].grad is None else
                          [float(p["sg"].grad[:, j].norm()) for j in range(3)])
            blocked = {"nohist": {"history"}, "nostate": {"start"}, "nogoal": {"goal", "planner"}}.get(v, set())
            require({k for k, g in gradients.items() if g == 0} == blocked
                    and all(t.grad is None for t in model.base.motor.parameters()), "packet gradient")
            channels = ["history", "start"] + ["goal"]*6
            require(all((a == 0) == (name in blocked)
                        for name, a in zip(channels, shifts+by_horizon, strict=True))
                    and np.isfinite([*shifts, *by_horizon, *gradients.values()]).all(),
                    "unexpected decoder intervention")
            require(bridge21.signature(model) == before, "pilot update")
            evidence[v] = dict(**capacity(model), gradients=gradients, by_horizon=by_horizon, shifts=shifts)
    for key in ("parameters", "trainable", "actor", "actor_mean"):
        require(abs(evidence["matched"][key]/evidence["aligned"][key]-1.) < .01, "capacity mismatch")
    return dict(updates=0, direct90_max=difference, branches=evidence)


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
    real = aligned_features(subset(data, "real_fit"))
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
                        count > N_PARAMS, "structure")
                descriptions[key] = dict(desc, initial_all=initial_all, parameters_all=count,
                                         initial_shared=initial_shared, initial_actor=initial_actor)
        if not replay:
            optim = torch.optim.AdamW(model.parameters(), lr=CFG["lr"],
                                      weight_decay=CFG["wd"], foreach=False)
        for key, (domain, indices) in zip(keys, stages, strict=True):
            if not replay:
                fold = "new_fit" if domain else "real_fit"
                fit = aligned_features(subset(data, fold))
                with np.load(w/f"sem_{task}.npz", allow_pickle=False) as f:
                    fit.update(labels(f, fold))
                model.train()
                losses = []
                for row in torch.from_numpy(indices):
                    y = {k: t.index_select(0, row) for k, t in fit.items()}
                    optim.zero_grad(set_to_none=True)
                    loss = fit26.objective(model(y["obs"], variant), y, "actor")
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
            frozen = {k for k, v in initial_actor.items() if terminal_actor[k] == v}
            require(frozen == ({CUT[variant]} if variant in CUT else set()), "actor update mismatch")
            versions[key] = dict(descriptions[key], terminal=terminal, sha=sha(path),
                                 terminal_actor=terminal_actor)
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
        print(tag, "800 updates, three matched checkpoints", count, cosine)
    return record
