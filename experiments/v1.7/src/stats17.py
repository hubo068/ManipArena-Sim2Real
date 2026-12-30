"""Audit V1.7 abstention, visual interventions and matched perturbation controls.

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
from stats15 import (REAL, SIM, SEEDS, OLD, V10, LOOP, selection, signs, check, close,
                     read, pinned, save, dump, sha, reference, raw, distance, independent,
                     starts, archive, draw, compare, REPEATS, BS_SEED)

RUN = "sim17_matched_01"
PREV = ROOT/".sim-work/runs/sim16_stable_01"
INTERVENTIONS = ("region", "background", "gray", "light")
SOURCES = ("d", "visual", "blank", "quarter", "finite", "reject", *INTERVENTIONS)
CONTROLS = ("linear_goal", "pair", "kine", "matched")
CASES = ("clean", "y20", "wave", "lag", "lag_y20", "lag_wave", "slew", "slew_y20", "slew_wave")
PULSES = (1, 2, 4, 5, 7, 8)
INHERITED = (0, 1, 2, 6, 7, 8)
PRIMARY = ("reject_d", "reject_quarter", "drift_matched", "recovery_matched",
           "drift_pair", "recovery_pair", "recovery", "variable")
GOAL_PAIRS = {"visual_d": ("visual", "d"), "visual_blank": ("visual", "blank"),
              "reject_d": ("reject", "d"), "reject_quarter": ("reject", "quarter"),
              "reject_finite": ("reject", "finite"),
              **{k+"_visual": (k, "visual") for k in INTERVENTIONS}}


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
          and exp["expected_ids"] == expected and len(set(expected)) == len(expected) == 78750,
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
        close(z["quarter"], d+.25*(v-d), "fixed weight")
        alpha = .25*(p >= .6)
        close(goals[dom+"_alpha"], alpha, "reject decision", 0)
        close(z["reject"], np.where(alpha[:, None] > 0, z["quarter"], d), "reject choice", 0)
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
    """Every V1.6 field and callback latency must survive unchanged."""
    stem = f"{task}_{seed}.npz"
    path = PREV/("goals_"+stem)
    check(path.resolve() == path, "indirect historical goal file")
    with np.load(path, allow_pickle=False) as prior:
        for dom in ("real", "sim"):
            for field in ("rows", "d", "visual", "blank", "quarter", "finite"):
                key = dom+"_"+field
                close(prior[key], goals[key], "V1.6 goal "+key, 0)
    path = PREV/("loop_"+stem)
    check(path.resolve() == path, "indirect historical loop file")
    mask = np.zeros((LOOP[task],4,9), bool)
    mask[:, :3, INHERITED] = True
    check(loop["reused"].dtype == bool and np.array_equal(loop["reused"], mask), "reuse mask")
    meta = {"sign", "real_rows", "start_xyz", "d_goal", "baseline_pos", "baseline_cmd"}
    grid = {"pos", "cmd", "drive", "injection", "ik", "caps", "qvel", "timer_ms"}
    with np.load(path, allow_pickle=False) as prior:
        check(set(prior.files) == meta|grid and set(loop) == meta|grid|{"reused"}, "field roster")
        for key in sorted(meta|grid):
            old = prior[key]
            new = loop[key] if key in meta else loop[key][:, :3, INHERITED]
            check(old.dtype == new.dtype and np.array_equal(old, new), "V1.6 loop "+key)


def outcomes(task, loop, truth):
    """Independent pulse and drive clocks, always paired to the same response mode."""
    p, c = loop["pos"], loop["cmd"]
    check(np.isfinite(p).all() and np.isfinite(c).all(), "nonfinite trace")
    check(np.all(c[..., :8, :, :] == c[:, :1, :1, :8]), "command before feedback")
    check(np.all(p[..., :8, :, :] == p[:, :1, :, :8]), "different initial packets")
    direction = signs(task)[:, None, None]*np.array([1, -1])
    signal = np.zeros((3, 30))
    signal[1, 4:8] = .020
    signal[2, 4:20] = .020*np.sin(np.arange(1,17)*np.pi/8)
    offset = np.zeros_like(p)
    for j in (0,3,6):
        batch = p[:, :, j:j+3]
        check(np.all(batch[..., :4, :, :] == batch[:, :, :1, :4]), "motion before disturbance")
        offset[:, :, j:j+3, :, :, 1] = direction[:, :, None, None]*signal[None,None,:,:,None]
        for case in (1,2):
            sep = batch[:, :, case, 7]-batch[:, :, 0, 7]
            check(np.all(independent(sep) > 0) and
                  np.all(np.median(sep[...,1]*direction, axis=0) > 0), "missing displacement")
    close(loop["injection"], offset, "applied perturbation", 1e-12)
    expected = c.copy()
    for j, amp in ((3,0.), (6,.30)):
        z = loop["start_xyz"][:,None,None]
        beta = .65+amp*np.sin(np.arange(1,31)*(2*np.pi/15))
        for k, weight in enumerate(beta):
            z = (1-weight)*z + weight*c[:,:,j:j+3,k]
            expected[:,:,j:j+3,k] = z
    close(loop["drive"], expected, "drive filter or clock", 1e-12)
    error = independent(p-truth[:, None, None])
    displacement = independent(p-np.repeat(p[:,:,::3], 3, axis=2))
    tail = c[...,20:,:,:]
    drift = independent(tail-np.repeat(tail[:,:,::3], 3, axis=2)).mean(-1)
    ik, caps, timer = (loop[k] for k in ("ik", "caps", "timer_ms"))
    for counts, limit in ((ik, 30), (caps, 3)):
        check(counts.dtype.kind in "iu" and counts.min() >= 0 and counts.max() <= limit,
              "interventions")
    check(np.isfinite(timer).all() and timer.min() >= 0, "callback latency")
    return dict(mean=error.mean(-1), end=error[..., -1], follow=independent(p-c).mean(-1),
                residual=displacement[..., 20:].mean(-1), arrival=displacement[..., 7],
                drift=drift, ik=ik, caps=caps, timer=timer)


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
    clean = arrays["mean"][..., ::3].mean(-1)
    axes = draw(clean.shape[1])
    for suffix, j in (("",0), ("_pair",1), ("_matched",3)):
        paired["tracking"+suffix] = compare(clean[...,2], clean[...,j], axes)
    for metric, label, extra in (("residual","recovery",""), ("drift","drift","_cmd")):
        x = arrays[metric]
        pulse = x[..., PULSES].mean(-1)
        for suffix, j in (("",0), ("_pair",1), ("_matched",3)):
            paired[label+suffix] = compare(pulse[...,2], pulse[...,j], axes)
        # Matched difference per seed and trajectory first, before resampling.
        direct, lag, variable = ((x[...,2,j:j+2]-x[...,3,j:j+2]).mean(-1) for j in (1,4,7))
        paired["lag"+extra] = compare(lag, direct, axes)
        paired["variable"+extra] = compare(variable, lag, axes)
    check(len(paired) == 31, "incomplete contrasts")
    return paired


def gate_stats(errors, alpha, p):
    """At scoring only, classify strict gains and harms of always taking a quarter step."""
    check(p.shape == alpha.shape == errors.shape[:2], "gate population")
    d, q, z = (errors[..., SOURCES.index(s)] for s in ("d", "quarter", "reject"))
    accepted = alpha == .25
    good, bad = q < d, q > d
    close(z, np.where(accepted, q, d), "gate score", 0)
    def count(x):
        return int(np.count_nonzero(x))
    return dict(n=p.size, accepted=count(accepted), good=count(good), bad=count(bad),
                good_accepted=count(accepted & good), bad_accepted=count(accepted & bad),
                brier=((p.astype(float)-good)**2).mean())


def domain(goals, intervention, base):
    """One common seed draw. Independent whole trajectories from each domain."""
    from science10 import weights
    r, a, b = np.random.SeedSequence(BS_SEED).spawn(3)
    sw = weights(len(SEEDS), r, REPEATS)
    groups = []
    for name, key in (("sim",a), ("real",b)):
        x = goals[name]
        gap = x[...,SOURCES.index(intervention)]-x[...,SOURCES.index(base)]
        groups.append((gap.mean(1), ((sw@gap)*weights(gap.shape[1],key,REPEATS)).sum(1)))
    seeds, samples = (x-y for x,y in zip(*groups, strict=True))
    return dict(diff=seeds.mean(), seeds=seeds, ci=np.percentile(samples, [2.5,97.5]))


def summarize(task, goals, arrays, choices):
    n = LOOP[task]
    values = {d: dict(zip(SOURCES, x.mean((0, 1)), strict=True)) for d, x in goals.items()}
    gate = {d: gate_stats(errors, choices[d+"_alpha"], choices[d+"_prob"])
            for d, errors in goals.items()}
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
                paired=infer(goals, arrays), gate=gate, domain=domain(goals,"visual","blank"),
                interventions={k:domain(goals,k,"visual") for k in INTERVENTIONS})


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
          18*sum(LOOP.values())*len(SEEDS), "V1.6 branches.", decisions)


if __name__ == "__main__":
    {"verify": verify, "science": science}[sys.argv[1]](Path(sys.argv[2]))
