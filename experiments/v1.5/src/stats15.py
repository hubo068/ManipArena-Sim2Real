"""Reconcile D, visual alignment, domain contrasts and projected recovery.

All scoring distances are millimetres. Disturbances are averaged within
episode and seed before estimating uncertainty on the two sampling axes.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"experiments/v1.4/src"))
from stats14 import archive
from stats12 import (REAL, SIM, SEEDS, OLD, V10, LOOP, selection, signs, check, close,
                     read, pinned, save, dump, sha, reference, raw, distance, independent)

RUN = "sim15_direction_01"
PREV = ROOT/".sim-work/runs/sim14_gain_01"
SOURCES = ("d", "visual", "fixed", "fused", "gain", "hold", "velocity", "blank",
           "shuffle", "quarter", "direction")
CONTROLS = ("linear_goal", "pair", "project")
CASES = ("clean", "y20", "wave", "warm", "warm_y20", "warm_wave")
PULSES = (1, 2, 4, 5)
PRIMARY = ("d_velocity", "b_shuffle", "domain", "direction_d", "direction_quarter",
           "tracking", "recovery", "projection")
REPEATS, BS_SEED = 4000, 261285


def ids(task, seed):
    for domain, counts in (("real", REAL), ("sim", SIM)):
        for i in range(counts[task]):
            for src in SOURCES:
                yield f"{task}_{seed}_goal_{domain}_{i:03d}_{src}"
    for i in selection(task):
        for ctrl in CONTROLS:
            for case in CASES:
                yield f"{task}_{seed}_loop_{i:03d}_{ctrl}_{case}"


def expected_ids():
    return [key for task in REAL for seed in SEEDS for key in ids(task, seed)]


def contract(work):
    exp = read(work/"cohort.json")["experiment"]
    expected = expected_ids()
    check(exp["run_id"] == RUN and exp["input_sha256"] == sha(work/"input.jsonl")
          and exp["expected_ids"] == expected and len(set(expected)) == len(expected) == 66213,
          "unmatched pilot inputs or branch grid")
    return exp


def verify(work):
    """First score: dense array projection in the frozen order."""
    work = Path(work).resolve()
    exp = contract(work)
    manifest = {}
    with (work/"scored.jsonl").open("x", encoding="utf8", newline="\n") as total:
        for task in REAL:
            refs = {d: reference(task, d, False) for d in ("real", "sim")}
            truth = refs["real"][selection(task)]
            for seed in SEEDS:
                goals, loop = raw(work, task, seed)
                cols = []
                for dom, t in refs.items():
                    x = np.stack([goals[dom+"_"+s] for s in SOURCES], axis=1)
                    check(x.shape == (len(t), len(SOURCES), 6), "goal coverage")
                    cols.append(distance(x.reshape(len(t), len(SOURCES), 2, 3)-t[:, None, -1]))
                check(loop["pos"].shape == (len(truth), 3, 6, 30, 2, 3), "rollout grid")
                cols.append(distance(loop["pos"]-truth[:, None, None]).mean(-1))
                scores = np.concatenate([c.ravel() for c in cols])
                path = work/f"rows_{task}_{seed}.jsonl"
                with path.open("x", encoding="utf8", newline="\n") as output:
                    for key, score in zip(ids(task, seed), scores, strict=True):
                        check(exp["min_score"] <= score <= exp["max_score"], "score outside range")
                        line = dump(dict(id=key, score=float(score), status="ok", run_id=RUN,
                                         input_sha256=exp["input_sha256"]))
                        output.write(line)
                        total.write(line)
                manifest[path.name] = sha(path)
    save(work/"shards.json", dict(shards=manifest))


def starts(task, origins):
    """Read only the frozen check cache at each authorized observation row."""
    meta = read(pinned(ROOT/"v05/data/inputs.json",
                       "4ac99fc5161de5d0d9ce18dbc0f3fb30d4bbbb40e1ff744c9bc59340f3f64dca"))
    out = {}
    for dom, ix in origins.items():
        tag = task+("_real_check" if dom == "real" else "_new_check")
        with np.load(pinned(ROOT/"v05/cache"/(tag+".npz"), meta["sets"][tag]["sha256"]),
                     allow_pickle=False) as f:
            out[dom] = f["x"][ix].astype(float)
    return out


def check_origins(task, goals, loop, origins, states):
    """Recreate both kinematic controls and the threshold decisions before scoring."""
    take = selection(task)
    for dom, ix in origins.items():
        check(np.array_equal(goals[dom+"_rows"], ix), "endpoint order")
        p = goals[dom+"_prob"]
        check(p.shape == ix.shape and np.all((p >= 0) & (p <= 1)), "probability")
        endpoints = {s: goals[dom+"_"+s] for s in SOURCES}
        check(all(v.shape == (len(ix),6) and np.isfinite(v).all() for v in endpoints.values()),
              "goal coverage")
        x = states[dom]
        hold = x[:, [0, 1, 2, 7, 8, 9]]
        close(endpoints["hold"], hold, "current position")
        close(endpoints["velocity"], hold+20*x[:, [26, 27, 28, 33, 34, 35]], "20 Hz velocity")
        d, v = endpoints["d"], endpoints["visual"]
        for key in ("visual", "blank", "shuffle"):
            check(independent((endpoints[key]-d).reshape(-1, 2, 3)).max() <= 50.+1e-7, "goal cap")
        alpha = .25*((p >= .6).astype(int)-(p <= .4).astype(int))
        close(goals[dom+"_alpha"], alpha, "direction decision", 0)
        close(endpoints["quarter"], d+.25*(v-d), "quarter weight")
        close(endpoints["direction"], d+alpha[:,None]*(v-d), "signed direction")
    check(np.array_equal(loop["real_rows"], origins["real"][take])
          and np.array_equal(loop["sign"], signs(task)), "rollout origin or sign")
    close(goals["real_d"][take], loop["d_goal"], "single vs batch D", 1e-5)
    grid = (len(take), 3, 6)
    qvel = np.zeros((*grid, 12))
    qvel[:, :, 3:] = 20*states["real"][take, None, None, 40:52]
    close(loop["qvel"], qvel, "initial joint velocity", 0)
    check(loop["pos"].shape == loop["cmd"].shape == (*grid, 30, 2, 3)
          and loop["ik"].shape == loop["caps"].shape == grid
          and loop["timer_ms"].shape == (*grid, 4), "physical population")


def prior_goals(task, seed, goals):
    path = PREV/f"goals_{task}_{seed}.npz"
    check(path.resolve() == path, "indirect V1.4 input")
    with np.load(path, allow_pickle=False) as prev:
        for dom in ("real", "sim"):
            for field in ("rows", "d", "visual", "fixed", "fused", "gain"):
                key = dom+"_"+field
                close(prev[key], goals[key], "V1.4 baseline "+key, 0)


def outcomes(task, loop, truth):
    p, c = loop["pos"], loop["cmd"]
    check(np.isfinite(p).all() and np.isfinite(c).all(), "nonfinite trace")
    check(np.all(c[..., :8, :, :] == c[:, :1, :1, :8]), "command before feedback")
    check(np.all(p[..., :8, :, :] == p[:, :1, :, :8]), "different initial packets")
    direction = signs(task)[:, None, None]*np.array([1, -1])
    signal = np.zeros((3, 30))
    signal[1, 4:8] = .020
    signal[2, 4:20] = .020*np.sin(np.arange(1,17)*np.pi/8)
    offset = np.zeros_like(p)
    for j in (0,3):
        batch = p[:, :, j:j+3]
        check(np.all(batch[..., :4, :, :] == batch[:, :, :1, :4]), "motion before disturbance")
        offset[:, :, j:j+3, :, :, 1] = direction[:, :, None, None]*signal[None,None,:,:,None]
        for case in (1,2):
            sep = batch[:, :, case, 7]-batch[:, :, 0, 7]
            check(np.all(independent(sep) > 0) and
                  np.all(np.median(sep[...,1]*direction, axis=0) > 0), "missing displacement")
    close(loop["injection"], offset, "applied perturbation", 1e-12)
    error = independent(p-truth[:, None, None])
    displacement = independent(p-p[:, :, [0,0,0,3,3,3]])
    ik, caps, timer = (loop[k] for k in ("ik", "caps", "timer_ms"))
    for counts, limit in ((ik, 30), (caps, 3)):
        check(counts.dtype.kind in "iu" and counts.min() >= 0 and counts.max() <= limit,
              "interventions")
    check(np.isfinite(timer).all() and timer.min() >= 0, "callback latency")
    return dict(mean=error.mean(-1), end=error[..., -1], follow=independent(p-c).mean(-1),
                residual=displacement[..., 20:].mean(-1), arrival=displacement[..., 7],
                ik=ik, caps=caps, timer=timer)


def audit_rows(path, exp, task, seed, values, scores):
    """Match every ID to an independently computed scalar."""
    expected = {}
    for domain, goals in values.items():
        for i, row in enumerate(goals):
            for name, v in zip(SOURCES, row, strict=True):
                expected[f"{task}_{seed}_goal_{domain}_{i:03d}_{name}"] = v
    for i, trial in zip(selection(task), scores["mean"], strict=True):
        for j, mode in enumerate(CONTROLS):
            for k, case in enumerate(CASES):
                expected[f"{task}_{seed}_loop_{i:03d}_{mode}_{case}"] = trial[j, k]
    payload = path.read_bytes()
    records = list(map(json.loads, payload.splitlines()))
    check([r["id"] for r in records] == list(ids(task, seed)), "shard membership or order")
    observed = []
    for r in records:
        check(set(r) == {"id", "score", "status", "run_id", "input_sha256"} and
              r["status"] == "ok" and r["run_id"] == RUN and
              r["input_sha256"] == exp["input_sha256"] and type(r["score"]) in (int, float) and
              exp["min_score"] <= r["score"] <= exp["max_score"], "invalid score")
        observed.append(expected.pop(r["id"]))
    close(observed, [r["score"] for r in records], "independent re-score")
    check(not expected, "incomplete score ledger")
    return payload


def draw(n):
    from science10 import weights
    a, b = np.random.SeedSequence(BS_SEED).spawn(2)
    return weights(len(SEEDS), a, REPEATS), weights(n, b, REPEATS)


def compare(a, b, axes):
    """Two independent bootstrap implementations share the registered draws."""
    from science10 import contrasts
    from paired08 import paired
    check(np.isfinite(a).all() and np.isfinite(b).all(), "non-finite paired sample")
    result = contrasts(a, b, *axes)
    delta = a-b
    if min(a.min(), b.min()) < 0:
        test = paired(np.maximum(delta, 0), np.maximum(-delta, 0), BS_SEED, REPEATS)
        del test["a"], test["b"]
    else:
        test = paired(a, b, BS_SEED, REPEATS)
    for key, value in test.items():
        close(result[key], value, "paired inference "+key)
    by_episode = delta.mean(0)
    result.update(first=by_episode[0], best=by_episode.min(), worst=by_episode.max(),
                  worst_index=int(by_episode.argmax()))
    return result


def infer(goals, arrays):
    paired = {}
    for dom, prefix in (("real", ""), ("sim", "sim_")):
        axes = draw(goals[dom].shape[1])
        z = dict(zip(SOURCES, goals[dom].transpose(2,0,1), strict=True))
        for k, a, b in (("d_velocity","d","velocity"), ("d_hold","d","hold"),
                        ("b_shuffle","visual","shuffle"), ("b_blank","visual","blank"),
                        ("visual_d","visual","d"), ("direction_d","direction","d"),
                        ("direction_quarter","direction","quarter"),
                        ("direction_gain","direction","gain")):
            paired[prefix+k] = compare(z[a],z[b],axes)
    clean = arrays["mean"][..., (0,3)].mean(-1)
    axes = draw(clean.shape[1])
    paired["tracking"] = compare(clean[..., 2], clean[..., 0], axes)
    paired["tracking_pair"] = compare(clean[..., 2], clean[..., 1], axes)
    disturbed = arrays["residual"][..., PULSES]
    for suffix, data in [("", disturbed.mean(-1))] + [
            ("_"+CASES[case], disturbed[..., j]) for j, case in enumerate(PULSES)]:
        paired["recovery"+suffix] = compare(data[..., 2], data[..., 0], axes)
        paired["projection"+suffix] = compare(data[..., 2], data[..., 1], axes)
    return paired


def direction_label(goals, dom, endpoint):
    """Future positions are only available here, after the decision was checked."""
    d = goals[dom+"_d"].reshape(-1,2,3)
    u = goals[dom+"_visual"].reshape(d.shape)-d
    r = endpoint-d
    arm = (np.sum(r[:,1]**2,1) > np.sum(r[:,0]**2,1)).astype(int)
    return (r*u).sum(2)[np.arange(len(d)), arm] > 0


def direction_stats(errors, alpha, p, label):
    check(p.shape == label.shape == alpha.shape == errors.shape[:2], "direction population")
    hist = [int(np.count_nonzero(alpha == w)) for w in (-.25, 0., .25)]
    check(sum(hist) == p.size, "direction histogram")
    return dict(hist=hist, positive=label.mean(), brier=((p.astype(float)-label)**2).mean(),
                accuracy=((p >= .5) == label).mean(),
                wins=int(np.count_nonzero(errors[..., -1] < errors[..., 0])))


def summarize(task, goals, arrays, choices):
    from attribution15 import domain
    n = LOOP[task]
    values = {d: dict(zip(SOURCES, x.mean((0, 1)), strict=True)) for d, x in goals.items()}
    direction = {d: direction_stats(errors, choices[d+"_alpha"], choices[d+"_prob"],
                                    choices[d+"_label"]) for d, errors in goals.items()}
    sim, real = (goals[d][...,1]-goals[d][...,0] for d in ("sim","real"))
    shift = domain(sim,real)
    close(shift["diff"], sim.mean()-real.mean(), "domain sign")
    close(shift["seeds"], sim.mean(1)-real.mean(1), "domain seeds")
    check(len(shift["ci"]) == 2 and np.isfinite(shift["ci"]).all()
          and shift["ci"][0] <= shift["ci"][1], "domain interval")
    sets = {}
    for j, ctrl in enumerate(CONTROLS):
        sets[ctrl] = {}
        for k, case in enumerate(CASES):
            trial = {key: x[:, :, j, k] for key, x in arrays.items()}
            check(trial["mean"].shape == (len(SEEDS), n), "paired population")
            item = {key: trial[key].mean() for key in ("mean", "end", "follow", "residual", "arrival")}
            item.update(count=trial["mean"].size, ik=int(trial["ik"].sum()),
                        caps=int(trial["caps"].sum()), p95_ms=np.percentile(trial["timer"], 95),
                        p95=np.percentile(trial["mean"].mean(0), 95))
            sets[ctrl][case] = item
    return dict(real_n=REAL[task], sim_n=SIM[task], loop_n=n, goals=values, sets=sets,
                paired=infer(goals, arrays), direction=direction, domain=shift)


def science(work):
    work = Path(work).resolve()
    exp = contract(work)
    cfg = read(pinned(V10/"configs/v10.json",
                       "3ee741ec0f0713e8f2a7339b5c0f25eacfd6944fdaeb243284e621544ab7a019"))
    historical = read(pinned(OLD/"summary.json",
                              "fba3904c06afb8c3d9c7863dae5c5b69b469e96ca845622651bb24ab543280e3"))["tasks"]
    check(cfg["tasks"] == REAL and cfg["seeds"] == list(SEEDS), "V1.0 population")
    modes = [(k, m) for k, names in cfg["cases"].items() for m in names]
    tasks, manifest = {}, {}
    ledger = hashlib.sha256()
    for task in REAL:
        origins = {}
        refs = {d: reference(task, d, True, origins) for d in ("real", "sim")}
        states = starts(task, origins)
        targets, trials, choices = [], [], []
        for seed in SEEDS:
            goals, loop = raw(work, task, seed)
            check_origins(task, goals, loop, origins, states)
            prior_goals(task,seed,goals)
            g = {}
            choices.append({d+s: goals[d+s] for d in refs for s in ("_alpha", "_prob")})
            for dom, truth in refs.items():
                choices[-1][dom+"_label"] = direction_label(goals,dom,truth[:,-1])
                g[dom] = np.column_stack([independent(goals[dom+"_"+s].reshape(-1, 2, 3)
                                                       -truth[:, -1]) for s in SOURCES])
            archive(task, seed, historical[task], modes, refs["real"], loop)
            scores = outcomes(task, loop, refs["real"][selection(task)])
            path = work/f"rows_{task}_{seed}.jsonl"
            manifest[path.name] = sha(path)
            ledger.update(audit_rows(path, exp, task, seed, g, scores))
            targets.append(g)
            trials.append(scores)
        tables = {d: np.stack([x[d] for x in targets]) for d in refs}
        arrays = {k: np.stack([x[k] for x in trials]) for k in trials[0]}
        decisions = {k: np.stack([x[k] for x in choices]) for k in choices[0]}
        tasks[task] = summarize(task, tables, arrays, decisions)
    check(read(work/"shards.json") == {"shards": manifest} and
          set(manifest) == {p.name for p in work.glob("rows_*.jsonl")} and
          ledger.hexdigest() == sha(work/"scored.jsonl"), "ledger reconciliation")
    statistics = {k: {t: (r["domain"] if k == "domain" else r["paired"][k])["ci"][1]
                      for t, r in tasks.items()} for k in PRIMARY}
    decisions = {k: all(v < 0 for v in group.values()) for k, group in statistics.items()}
    doc = dict(level="independent_mujoco", metrics=["demonstration_mm", "command_mm", "recovery_mm"],
               score_sha256=ledger.hexdigest(), bootstrap=REPEATS, bootstrap_seed=BS_SEED,
               seeds=SEEDS, tasks=tasks, statistics=statistics, decisions=decisions)
    save(work/"science.json", doc)
    print("Replayed", len(exp["expected_ids"]), "scores and matched",
          2*sum(LOOP.values())*len(SEEDS), "D linear branches.", decisions)


if __name__ == "__main__":
    {"verify": verify, "science": science}[sys.argv[1]](Path(sys.argv[2]))
