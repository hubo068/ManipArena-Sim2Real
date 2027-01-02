"""Offline interventions between predicted 14-channel subgoals and the action decoder.

A swap takes one horizon from another causal prediction at the same observation.
Zeroing is an input stress test (including both jaw channels), not a hold command.
Targets from the demonstration enter only the final error calculation.
"""
import numpy as np

DONOR = {"full": "motion", "motion": "full", "actor": "motion"}
HORIZONS = (100, 500, 1000)
CUT = 8*16


def _eval_rows(x, tail):
    if x.shape != (24*16, *tail) or not np.isfinite(x[CUT:]).all():
        raise ValueError("invalid evaluation array")
    return x[CUT:]


def distance(a, b):
    """mm per window, mean over steps after choosing the worse arm at each step."""
    if a.shape != b.shape or a.shape not in ((256, 5, 2, 7), (256, 1, 2, 7)):
        raise ValueError("expected paired packet or single goal")
    x = np.subtract(a[..., :3], b[..., :3], dtype=np.float64)
    out = np.linalg.norm(x, axis=-1).max(axis=-1).mean(axis=-1)*1000.
    if not np.isfinite(out).all():
        raise ValueError("invalid position error")
    alt = np.zeros(len(a))
    for k in range(a.shape[1]):
        norms = []
        for arm in (0, 1):
            d = a[:, k, arm, :3].astype(float)-b[:, k, arm, :3].astype(float)
            norms.append(np.hypot(np.hypot(d[:, 0], d[:, 1]), d[:, 2]))
        alt += np.maximum(*norms)*1000./a.shape[1]
    np.testing.assert_allclose(out, alt, atol=1.e-8, rtol=0)
    return out.reshape(16, 16)


def interventions(goals, donor):
    """Only one horizon may change. No cross-window permutation."""
    if goals.shape != donor.shape or tuple(goals.shape[1:]) != (3, 2, 7):
        raise ValueError("expected aligned three-horizon goals")
    for j, ms in enumerate(HORIZONS):
        altered = goals.clone()
        altered[:, j] = 0.
        yield f"zero{ms}", j, altered
        if ms != 500:
            altered = goals.clone()
            altered[:, j] = donor[:, j]
            yield f"swap{ms}", j, altered


def summarize(raw, true_packet, true_goals):
    """All inputs use physical units. Errors compare against labels only here."""
    result = {}
    for view in DONOR:
        packet, goals, changed = raw[view]
        row = dict(base=distance(packet, true_packet))
        for name, (j, y, g) in changed.items():
            row[name+"_move"] = distance(y, packet)
            row[name+"_change"] = distance(y, true_packet)-row["base"]
            if name.startswith("swap"):
                target = true_goals[:, j:j+1]
                current = goals[:, j:j+1]
                row[name+"_goal_move"] = distance(g, current)
                row[name+"_goal_change"] = distance(g, target)-distance(current, target)
        if len(row) != 15:
            raise ValueError("incomplete interventions")
        result[view] = row
    return result


def _capture(model, x, view):
    """Capture the original representation, bypassing no upstream preprocessing."""
    from fit26 import decode
    import torch
    reps = []
    encoder = (model if view == "full" else model.base).encoder
    hook = encoder.register_forward_hook(lambda m, inp, out: reps.append(out))
    try:
        pred = model(x) if view == "full" else model(x, view)
    finally:
        hook.remove()
    if len(reps) != 1 or reps[0].shape != (len(x), 96):
        raise ValueError("ambiguous state representation")
    sg, packet = pred["sg"], pred["packet"]
    if not torch.equal(packet, decode(model, x, reps[0], sg)):
        raise ValueError("direct goal-to-packet path mismatch")
    return reps[0], sg, packet


def probe(w, t, s, arm):
    """Read-only paired probe, preserving the training process RNG state."""
    import torch
    import fit22
    import fit25
    import fit26
    from scope26 import OLD22, OLD25, VERSIONS
    from data22 import read, require, S, sha

    require(t in VERSIONS and s in VERSIONS[t] and arm in ("R", "A", "E"), "unplanned probe")
    name = f"{t}_{s}"
    cache = OLD22/f"{t}.npz"
    with np.load(cache, allow_pickle=False) as z:
        # Match the archive's GEMM batch dimensions without using calibration observations.
        x = torch.zeros((384, 344), dtype=torch.float32)
        x[CUT:] = torch.from_numpy(_eval_rows(z["real_check_obs"], (344,)))
    paths = dict(full=(OLD22, name), motion=(OLD25, name+"_motion"), actor=(w, name+"_actor"))

    def physical(tensor):
        return tensor[CUT:].numpy()*S

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        high, low = fit22.setup()
        models = dict(full=fit22.Heads(high), motion=fit25.MotionHeads(high),
                      actor=fit26.Model(high, low, "actor"))
        captured, raw = {}, {}
        for view, (root, tag) in paths.items():
            net = models[view].eval()
            path = root/f"{tag}_{arm}.pt"
            require(sha(path) == read(root/f"{tag}.json")["models"][arm]["sha"], "weight drift")
            net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
            rep, sg, packet = _capture(net, x, view)
            with np.load(root/f"{tag}.npz", allow_pickle=False) as p:
                for k, pred, steps in (("packet", packet, 5), ("sg", sg, 3)):
                    original = _eval_rows(p[f"{arm}_full_{k}"], (steps, 2, 7))
                    np.testing.assert_array_equal(physical(pred), original)
            captured[view] = (rep, sg, packet)

        for view, donor in DONOR.items():
            rep, goals, packet = captured[view]
            changed = {}
            for key, j, altered in interventions(goals, captured[donor][1]):
                y = fit26.decode(models[view], x, rep, altered)
                changed[key] = (j, physical(y), physical(altered[:, j:j+1]))
            raw[view] = (physical(packet), physical(goals), changed)

    with np.load(cache, allow_pickle=False) as z:
        return summarize(raw, _eval_rows(z["real_check_packet"], (5, 2, 7)),
                         _eval_rows(z["real_check_sg"], (3, 2, 7)))
