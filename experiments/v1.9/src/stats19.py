"""Audit V1.9 signed gains and multi-period residual feedback.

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
from stats18 import (REAL, SIM, SEEDS, OLD, V10, LOOP as PREVIOUS_COUNT,
                     selection as past, signs as old_signs, check, close,
                     read, pinned, save, dump, sha, reference, raw, distance, independent,
                     starts, draw, compare, REPEATS, BS_SEED)
import stats11 as old

RUN = "sim19_value_01_verify"
PREV = ROOT/".sim-work/runs/sim18_semantic_01_verify"
SOURCES = ("d","visual","quarter","calibrated","state","signal","static","motion","full","sign")
FORECAST = {name:"_"+name+"_value" for name in SOURCES[4:]}
LOOP = dict(blocks=11,fruit=18,buttons=15)
CONTROLS = ("linear_goal","kine","adaptive","fixed")
PERIODS = (15,10,30)
CASES = tuple(f"p{p}_{a}{w}" for p in PERIODS for a in (0,120,240) for w in ("","_wave"))
PRIMARY = ("full_d","full_calibrated","full_static","full_motion","full_sign",
           "tracking_fixed","recovery_fixed","recovery","fixed_kine")
GOAL_PAIRS = {k:k.split("_") for k in (
    "full_d","full_calibrated","full_state","full_signal","full_static","full_motion",
    "full_sign","static_signal","motion_signal","quarter_d")}


def subset(task):
    n, k = PREVIOUS_COUNT[task], LOOP[task]
    return np.array([int((i+.5)*n/k) for i in range(k)])


def selection(task):
    return past(task)[subset(task)]


def signs(task):
    return old_signs(task)[subset(task)]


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
          and exp["expected_ids"] == expected and len(set(expected)) == len(expected) == 66906,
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
        z = {s: goals[dom+"_"+s] for s in SOURCES}
        check(all(v.shape == (len(ix),6) and np.isfinite(v).all() for v in z.values()),
              "goal coverage")
        d, v = z["d"], z["visual"]
        for key, goal in z.items():
            check(independent((goal-d).reshape(-1, 2, 3)).max() <= 50.+1e-7, "goal cap "+key)
        close(z["quarter"], d+.25*(v-d), "fixed weight")
        for name, suffix in FORECAST.items():
            p = goals[dom+suffix]
            check(p.shape == ix.shape and np.isfinite(p).all(), "predicted gain or logit")
            close(z[name], np.where(p[:,None] > 0, z["quarter"], d), name+" choice", 0)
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
    """Check V1.8 reuse including the deployed adaptive gain, timing and saturation."""
    stem = f"{task}_{seed}.npz"
    path = PREV/("goals_"+stem)
    check(path.resolve() == path, "indirect historical goal file")
    with np.load(path, allow_pickle=False) as prior:
        for dom in ("real", "sim"):
            for field in ("rows", "d", "visual", "quarter", "calibrated", "cal"):
                key = dom+"_"+field
                close(prior[key], goals[key], "V1.8 goal "+key, 0)
    path = PREV/("loop_"+stem)
    check(path.resolve() == path, "indirect historical loop file")
    mask = np.zeros((LOOP[task],4,18), bool)
    mask[:, :3, :6] = True
    check(loop["reused"].dtype == bool and np.array_equal(loop["reused"], mask), "reuse mask")
    baseline = {"baseline_pos", "baseline_cmd"}
    origins = {"sign", "real_rows", "start_xyz", "d_goal"}
    grid = {"gain", "pos", "cmd", "drive", "injection", "ik", "caps", "qvel", "timer_ms"}
    fields = baseline|origins|grid|{"reused"}
    with np.load(path, allow_pickle=False) as prior:
        check(set(prior.files) == fields and set(loop) == fields, "field roster")
        for key in sorted(baseline|origins|grid):
            before, now = prior[key], loop[key]
            if key not in baseline:
                check(len(before) == PREVIOUS_COUNT[task], "historical population")
                before = before[subset(task)]
            if key in grid:
                check(before.shape[1:3] == (6,6), "historical axes")
                before = before[:,:3]
                now = now[:,:3,:6]
            check(before.dtype == now.dtype and np.array_equal(before, now), "V1.8 loop "+key)


def archive(task, seed, summary, modes, truth, loop):
    """Rebuild historical controls. Only the nominal prefix precedes the new filtering."""
    n, take = REAL[task], selection(task)
    stem = f"{task}_{seed}"
    path = OLD/(stem+".done.json")
    receipt = read(pinned(path, summary["shards"][path.name]))
    check(receipt["n"] == 18*n and receipt["mujoco"] == "3.2.7", "archive dimensions")
    rows = pinned(OLD/(stem+".jsonl"), receipt["file"]).read_bytes().splitlines()
    data = list(map(json.loads, rows))
    check([r["id"] for r in data] ==
          [f"{stem}_{i:03d}_{k}_{m}" for i in range(n) for k, m in modes], "archive order")
    jj = np.array([[modes.index((k, m)) for k in old.CASES] for m in old.CONTROLS])
    with np.load(pinned(OLD/(stem+".npz"), receipt["trace"]), allow_pickle=False) as f:
        traces = f["traces"].reshape(n, 18, 2, 30, 2, 3)[:, jj]
    p, c = traces[:, :, :, 0], traces[:, :, :, 1]
    for name, original in (("pos", p), ("cmd", c)):
        check(np.array_equal(loop["baseline_"+name], original[0]), "V1.0 baseline drift")
    check(np.all(loop["cmd"][..., :8, :, :] == c[take, :1, :1, :8]),
          "nominal command before goal handoff")

    def field(key):
        return np.asarray([[[data[i*18+j][key] for j in pair] for pair in jj] for i in range(n)])

    scores = old.outcomes(p, c, truth, independent)
    for key, measured in scores.items():
        close(measured, field(key), "V1.0 replay "+key)
    d = independent(loop["d_goal"].reshape(len(take), 2, 3)-truth[take, -1])
    close(np.broadcast_to(d[:, None, None], (len(take), 2, 2)), field("goal")[take], "D endpoints")
    scores.update(old.diagnostics(field("ik"), field("caps"), field("timer"), n))
    return {key: val[take] for key, val in scores.items()}



def outcomes(task, loop, truth):
    """Independent pulse and drive clocks, always paired to the same response mode."""
    p, c = loop["pos"], loop["cmd"]
    check(np.isfinite(p).all() and np.isfinite(c).all(), "nonfinite trace")
    check(np.all(c[..., :8, :, :] == c[:, :1, :1, :8]), "command before feedback")
    check(np.all(p[..., :8, :, :] == p[:, :1, :, :8]), "different initial packets")
    direction = signs(task)[:, None, None]*np.array([1, -1])
    signal = np.zeros(30)
    signal[4:20] = .020*np.sin(np.arange(1,17)*np.pi/8)
    offset = np.zeros_like(p)
    expected = np.empty_like(c)
    for j in range(0,18,2):
        batch = p[:, :, j:j+2]
        check(np.all(batch[..., :4, :, :] == batch[:, :, :1, :4]), "motion before disturbance")
        offset[:, :, j+1, :, :, 1] = direction[:, :, None]*signal[None,None,:,None]
        sep = batch[:, :, 1, 7]-batch[:, :, 0, 7]
        check(np.all(independent(sep) > 0) and
              np.all(np.median(sep[...,1]*direction, axis=0) > 0), "missing displacement")
        z = loop["start_xyz"][:,None,None]
        beta = .65 + .30*np.sin(np.arange(1,31)*(2*np.pi/PERIODS[j//6])+(j%6)*np.pi/3)
        for k, weight in enumerate(beta):
            z = (1-weight)*z + weight*c[:,:,j:j+2,k]
            expected[:,:,j:j+2,k] = z
    close(loop["injection"], offset, "applied perturbation", 1e-12)
    close(loop["drive"], expected, "drive filter or clock", 1e-12)
    error = independent(p-truth[:, None, None])
    displacement = independent(p-np.repeat(p[:,:,::2], 2, axis=2))
    tail = c[...,20:,:,:]
    drift = independent(tail-np.repeat(tail[:,:,::2], 2, axis=2)).mean(-1)
    ik, caps, timer = (loop[k] for k in ("ik", "caps", "timer_ms"))
    for counts, limit in ((ik, 30), (caps, 3)):
        check(counts.dtype.kind in "iu" and counts.min() >= 0 and counts.max() <= limit,
              "interventions")
    check(np.isfinite(timer).all() and timer.min() >= 0, "callback latency")
    gain = loop["gain"]
    check(gain.shape == (*p.shape[:3],3) and np.all((gain >= 0) & (gain <= 1))
          and np.all(gain[:,0] == 0) and np.all(gain[:,1] == 1), "invalid applied gain")
    check(0<gain[0,3,0,0]<1 and np.all(gain[:,3]==gain[0,3,0,0])
          and np.ptp(gain[:,2])>0, "fixed vs adaptive")
    return dict(gain=gain, mean=error.mean(-1), end=error[..., -1], follow=independent(p-c).mean(-1),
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


def infer(goals, arrays, choices):
    paired = {}
    for dom, prefix in (("real", ""), ("sim", "sim_")):
        axes = draw(goals[dom].shape[1])
        z = dict(zip(SOURCES, goals[dom].transpose(2,0,1), strict=True))
        for k, (a, b) in GOAL_PAIRS.items():
            paired[prefix+k] = compare(z[a], z[b], axes)
    clean = arrays["mean"][..., ::2]
    recovery = arrays["residual"][..., 1::2]
    drift = arrays["drift"][..., 1::2]
    axes = draw(clean.shape[1])
    for suffix,j in (("",0),("_kine",1),("_fixed",3)):
        for name,x in (("tracking",clean),("drift",drift),("recovery",recovery)):
            paired[name+suffix] = compare(x[...,2,:].mean(-1),x[...,j,:].mean(-1),axes)
            if name!="drift":
                for index,p in enumerate(PERIODS):
                    part = x[...,index*3:index*3+3].mean(-1)
                    paired[name+str(p)+suffix] = compare(part[...,2],part[...,j],axes)
    for key,j in (("fixed_linear",0),("fixed_kine",1)):
        paired[key] = compare(recovery[...,3,:].mean(-1),recovery[...,j,:].mean(-1),axes)
    check(len(paired)==49,"comparison coverage")
    return paired


def gate_stats(errors, name, p):
    """Audit gain, realized utility and the diagnostic oracle with identical denominators."""
    check(p.shape == errors.shape[:2], "gate population")
    d, q, z = (errors[..., SOURCES.index(s)] for s in ("d", "quarter", name))
    accepted = p > 0
    good, bad = q < d, q > d
    close(z, np.where(accepted, q, d), "gate score", 0)
    auc = []
    for score, positive in zip(p, good, strict=True):
        # Mann-Whitney statistic, half credit for ties, then equal seed weights.
        negatives = np.sort(score[~positive])
        check(positive.any() and len(negatives) > 0, "AUC requires two classes")
        edges = np.searchsorted(negatives, score[positive], "left")
        edges += np.searchsorted(negatives, score[positive], "right")
        auc.append(edges.mean()/(2*len(negatives)))

    def count(x):
        return int(np.count_nonzero(x))
    return dict(n=p.size, accepted=count(accepted), good=count(good), bad=count(bad),
                good_accepted=count(accepted & good), bad_accepted=count(accepted & bad),
                forecast=p.mean(), auc=np.mean(auc), realized=(d-z).mean(),
                mae=None if name=="sign" else np.abs(p-(d-q)).mean(),
                zero_mae=np.abs(d-q).mean(), regret=(z-np.minimum(d,q)).mean(),
                oracle=(d-np.minimum(d,q)).mean(), benefit=np.maximum(d-z,0).sum()/p.size,
                harm=np.maximum(z-d,0).sum()/p.size)


def summarize(task, goals, arrays, choices):
    n = LOOP[task]
    values = {d: dict(zip(SOURCES, x.mean((0, 1)), strict=True)) for d, x in goals.items()}
    gate = {d: {name:gate_stats(errors, name, choices[d+s]) for name, s in FORECAST.items()}
            for d, errors in goals.items()}
    sets = {}
    for j, ctrl in enumerate(CONTROLS):
        sets[ctrl] = {}
        for k, case in enumerate(CASES):
            trial = {key: x[:, :, j, k] for key, x in arrays.items()}
            check(trial["mean"].shape == (len(SEEDS), n), "paired population")
            item = {key: trial[key].mean() for key in ("mean", "end", "follow", "residual", "arrival", "drift", "gain")}
            item.update(count=trial["mean"].size, ik=int(trial["ik"].sum()),
                        caps=int(trial["caps"].sum()), p95_ms=np.percentile(trial["timer"], 95),
                        p95=np.percentile(trial["mean"].mean(0), 95))
            sets[ctrl][case] = item
    return dict(real_n=REAL[task], sim_n=SIM[task], loop_n=n, goals=values, sets=sets,
                paired=infer(goals, arrays, choices), gate=gate)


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
            fixed = read(work/f"train_{task}_{seed}.json")["fixed"]
            check(np.all(loop["gain"][:,3]==fixed),"training-only gain")
            g = {}
            choices.append({d+s: goals[d+s] for d in refs for s in FORECAST.values()})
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
          18*sum(LOOP.values())*len(SEEDS), "V1.8 branches.", decisions)


if __name__ == "__main__":
    {"verify": verify, "science": science}[sys.argv[1]](Path(sys.argv[2]))
