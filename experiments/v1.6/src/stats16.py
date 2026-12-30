"""Score frozen V1.6 goals and distinguish command drift from plant recovery.

The first pass projects raw traces to the registered ordered ledger. The second
uses independent clocks and norms, checks each score, then bootstraps by seed
and whole trajectory. Neither pass generates control actions.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"experiments/v1.5/src"))
from stats15 import (REAL, SIM, SEEDS, OLD, V10, LOOP, PULSES, selection, signs, check, close,
                     read, pinned, save, dump, sha, reference, raw, distance, independent,
                     starts, archive, draw, compare, REPEATS, BS_SEED, outcomes as basic_scores)

RUN = "sim16_stable_01"
PREV = ROOT/".sim-work/runs/sim15_direction_01"
VISION = ROOT/".sim-work/runs/sim12_goals_01"
HEADS = ("single", "multi", "object")
SOURCES = ("d", "visual", "blank", "shuffle", *HEADS, "zero_single", "zero_multi", "zero_object",
           "quarter", "direction", "finite", "innovation")
CONTROLS = ("linear_goal", "pair", "kine")
CASES = ("clean", "y20", "wave", "slew", "slew_y20", "slew_wave")
PRIMARY = ("visual_blank", "innovation_d", "finite_d", "finite_direction", "tracking",
           "drift_pair", "recovery_pair", "recovery")
GOAL_PAIRS = {"visual_d": ("visual", "d"), "visual_blank": ("visual", "blank"),
              "visual_shuffle": ("visual", "shuffle"),
              **{k+"_zero": (k, "zero_"+k) for k in HEADS},
              "innovation_d": ("innovation", "d"), "finite_d": ("finite", "d"),
              "finite_direction": ("finite", "direction"), "finite_quarter": ("finite", "quarter")}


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
          and exp["expected_ids"] == expected and len(set(expected)) == len(expected) == 79632,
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
                check(loop["pos"].shape == (len(truth), len(CONTROLS), len(CASES), 30, 2, 3), "rollout grid")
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


def check_origins(task, goals, loop, origins, states):
    take = selection(task)
    for dom, ix in origins.items():
        check(np.array_equal(goals[dom+"_rows"], ix), "endpoint order")
        p = goals[dom+"_prob"]
        check(p.shape == ix.shape and np.all((p >= 0) & (p <= 1)), "probability")
        z = {s: goals[dom+"_"+s] for s in SOURCES}
        check(all(v.shape == (len(ix),6) and np.isfinite(v).all() for v in z.values()),
              "goal coverage")
        d, v = z["d"], z["visual"]
        for key, goal in z.items():
            check(independent((goal-d).reshape(-1, 2, 3)).max() <= 50.+1e-7, "goal cap "+key)
        for key, prefix in (("visual", ""), ("blank", "zero_")):
            close(z[key], np.mean([z[prefix+k] for k in HEADS], axis=0), "head average "+key)
        close(z["innovation"], d+.25*(v-z["blank"]), "image contribution")
        close(z["quarter"], d+.25*(v-d), "fixed weight")
        alpha = .25*((p >= .6).astype(int)-(p <= .4).astype(int))
        close(goals[dom+"_alpha"], alpha, "direction decision", 0)
        close(z["finite"], d+alpha[:,None]*(v-d), "finite choice")
    check(np.array_equal(loop["real_rows"], origins["real"][take])
          and np.array_equal(loop["sign"], signs(task)), "rollout origin or sign")
    close(goals["real_d"][take], loop["d_goal"], "single vs batch D", 1e-5)
    grid = (len(take), len(CONTROLS), len(CASES))
    close(loop["qvel"], np.zeros((*grid, 12)), "initial joint velocity", 0)
    initial = states["real"][take][:, [0,1,2,7,8,9]].reshape(-1,2,3)
    close(loop["start_xyz"], initial, "filter origin", 1e-12)
    check(loop["pos"].shape == loop["cmd"].shape == loop["drive"].shape == (*grid, 30, 2, 3)
          and loop["ik"].shape == loop["caps"].shape == grid
          and loop["timer_ms"].shape == (*grid, 4), "physical population")


def check_baselines(task, seed, goals, loop):
    """Require both the earlier predictor outputs and the paired controller baseline."""
    stem = f"{task}_{seed}.npz"
    for folder, fields in ((PREV, ("rows","d","visual","blank","shuffle","quarter","direction")),
                           (VISION, HEADS)):
        path = folder/("goals_"+stem)
        check(path.resolve() == path, "indirect historical goal file")
        with np.load(path, allow_pickle=False) as prior:
            for dom in ("real", "sim"):
                for field in fields:
                    key = dom+"_"+field
                    close(prior[key], goals[key], "historical goal "+key, 0)
    path = PREV/("loop_"+stem)
    check(path.resolve() == path, "indirect historical loop file")
    with np.load(path, allow_pickle=False) as prior:
        for key in ("cmd","pos"):
            close(loop[key][:,:2,:3], prior[key][:,:2,:3], "V1.5 linear and pair "+key, 0)


def outcomes(task, loop, truth):
    # The unmodified V1.5 replay check verifies onset, signs, arm orientation,
    # actual disturbance, clocks and speed-matched recovery from plant positions.
    values = basic_scores(task, loop, truth)
    c = loop["cmd"]
    expected = c.copy()
    z = loop["start_xyz"][:,None,None]
    beta = .65+.30*np.sin(np.arange(1,31)*(2*np.pi/15))
    for k, weight in enumerate(beta):
        z = (1-weight)*z + weight*c[:,:,3:,k]
        expected[:,:,3:,k] = z
    close(loop["drive"], expected, "drive filter or clock", 1e-12)
    tail = c[...,20:,:,:]
    ref = np.repeat(tail[:,:,::3], 3, axis=2)
    values["drift"] = independent(tail-ref).mean(-1)
    return values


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


def infer(goals, arrays):
    paired = {}
    for dom, prefix in (("real", ""), ("sim", "sim_")):
        axes = draw(goals[dom].shape[1])
        z = dict(zip(SOURCES, goals[dom].transpose(2,0,1), strict=True))
        for k, (a, b) in GOAL_PAIRS.items():
            paired[prefix+k] = compare(z[a], z[b], axes)
    clean = arrays["mean"][..., (0,3)].mean(-1)
    axes = draw(clean.shape[1])
    for suffix, j in (("",0), ("_pair",1)):
        paired["tracking"+suffix] = compare(clean[...,2], clean[...,j], axes)
        for metric, label in (("residual","recovery"), ("drift","drift")):
            x = arrays[metric]
            views = [("", x[...,PULSES].mean(-1))]
            views.extend(("_"+CASES[k], x[...,k]) for k in PULSES)
            for case, v in views:
                paired[label+suffix+case] = compare(v[...,2], v[...,j], axes)
    check(len(paired) == 42, "incomplete contrasts")
    return paired


def direction_label(goals, dom, endpoint):
    """Counterfactual finite steps at scoring time. A tie always means hold."""
    d = goals[dom+"_d"].reshape(-1,2,3)
    step = .25*(goals[dom+"_visual"].reshape(d.shape)-d)
    neg, hold, pos = (independent(y-endpoint) for y in (d-step, d, d+step))
    return np.select([pos < np.minimum(neg,hold), neg < np.minimum(pos,hold)], [1.,0.], default=.5)


def direction_stats(errors, alpha, p, label):
    check(p.shape == label.shape == alpha.shape == errors.shape[:2], "direction population")
    hist = [int(np.count_nonzero(alpha == w)) for w in (-.25, 0., .25)]
    check(sum(hist) == p.size, "direction histogram")
    return dict(hist=hist, positive=(label == 1.).mean(), neutral=(label == .5).mean(),
                brier=((p.astype(float)-label)**2).mean(), accuracy=(alpha == (label-.5)/2).mean(),
                wins=int(np.count_nonzero(errors[..., SOURCES.index("finite")] < errors[..., 0])))


def domain(goals, base):
    """One common seed draw. Independent whole trajectories from each domain."""
    from science10 import weights
    r, a, b = np.random.SeedSequence(BS_SEED).spawn(3)
    sw = weights(len(SEEDS), r, REPEATS)
    groups = []
    for name, key in (("sim",a), ("real",b)):
        x = goals[name]
        gap = x[...,SOURCES.index("visual")]-x[...,SOURCES.index(base)]
        groups.append((gap.mean(1), ((sw@gap)*weights(gap.shape[1],key,REPEATS)).sum(1)))
    seeds, samples = (x-y for x,y in zip(*groups, strict=True))
    return dict(diff=seeds.mean(), seeds=seeds, ci=np.percentile(samples, [2.5,97.5]))


def summarize(task, goals, arrays, choices):
    n = LOOP[task]
    values = {d: dict(zip(SOURCES, x.mean((0, 1)), strict=True)) for d, x in goals.items()}
    direction = {d: direction_stats(errors, choices[d+"_alpha"], choices[d+"_prob"],
                                    choices[d+"_label"]) for d, errors in goals.items()}
    sets = {}
    for j, ctrl in enumerate(CONTROLS):
        sets[ctrl] = {}
        for k, case in enumerate(CASES):
            trial = {key: x[:, :, j, k] for key, x in arrays.items()}
            check(trial["mean"].shape == (len(SEEDS), n), "paired population")
            item = {key: trial[key].mean() for key in ("mean", "end", "follow", "residual", "arrival", "drift")}
            item.update(count=trial["mean"].size, ik=int(trial["ik"].sum()),
                        caps=int(trial["caps"].sum()), p95_ms=np.percentile(trial["timer"], 95),
                        p95=np.percentile(trial["mean"].mean(0), 95))
            sets[ctrl][case] = item
    return dict(real_n=REAL[task], sim_n=SIM[task], loop_n=n, goals=values, sets=sets,
                paired=infer(goals, arrays), direction=direction, domain=domain(goals,"d"),
                image_domain=domain(goals,"blank"))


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
            check_baselines(task, seed, goals, loop)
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
    statistics = {k: {t: r["paired"][k]["ci"][1]
                      for t, r in tasks.items()} for k in PRIMARY}
    decisions = {k: all(v < 0 for v in group.values()) for k, group in statistics.items()}
    doc = dict(level="independent_mujoco", metrics=["demonstration_mm", "command_mm", "recovery_mm"],
               score_sha256=ledger.hexdigest(), bootstrap=REPEATS, bootstrap_seed=BS_SEED,
               seeds=SEEDS, tasks=tasks, statistics=statistics, decisions=decisions)
    save(work/"science.json", doc)
    print("Replayed", len(exp["expected_ids"]), "scores and matched",
          6*sum(LOOP.values())*len(SEEDS), "V1.5 linear and paired branches.", decisions)


if __name__ == "__main__":
    {"verify": verify, "science": science}[sys.argv[1]](Path(sys.argv[2]))
