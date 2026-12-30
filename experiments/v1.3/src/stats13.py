"""Score frozen forecast and control branches, independently audit calibration and dynamics.

The Brier columns are dimensionless, all other ledger distances are in mm.
Rows from different domains never participate together in a paired contrast.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"experiments/v1.2/src"))
import stats12 as previous
from stats12 import (REAL, SIM, SEEDS, CASES, OLD, V10, LOOP, selection, signs, outcomes,
                     check, close, read, pinned, save, dump, sha, reference, raw, distance, independent)

RUN = "sim13_trust_01"
PREV = ROOT/".sim-work/runs/sim12_goals_01"
SOURCES = ("d", "visual", "fused")
FIELDS = SOURCES+("brier",)
CONTROLS = ("linear_goal", "blind", "adaptive")
PRIMARY = ("reliability", "fusion", "visual", "tracking", "recovery", "adaptation")
REPEATS, BS_SEED = 4000, 261283


def ids(task, seed):
    for domain, counts in (("real", REAL), ("sim", SIM)):
        for i in range(counts[task]):
            for src in FIELDS:
                yield f"{task}_{seed}_goal_{domain}_{i:03d}_{src}"
    for i in selection(task):
        for src in SOURCES:
            for ctrl in CONTROLS:
                for case in CASES:
                    yield f"{task}_{seed}_loop_{i:03d}_{src}_{ctrl}_{case}"


def expected_ids():
    return [key for task in REAL for seed in SEEDS for key in ids(task, seed)]


def contract(work):
    exp = read(work/"cohort.json")["experiment"]
    expected = expected_ids()
    check(exp["run_id"] == RUN and exp["input_sha256"] == sha(work/"input.jsonl")
          and exp["expected_ids"] == expected and len(set(expected)) == len(expected) == 34902,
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
                    check(x.shape == (len(t), 3, 6), "goal coverage")
                    error = distance(x.reshape(-1, 3, 2, 3)-t[:, None, -1])
                    p = goals[dom+"_p"]
                    check(p.shape == (len(t),) and np.all((0 <= p) & (p <= 1)), "probability")
                    brier = (p.astype(float) - (error[:,1] < error[:,0]))**2
                    cols.append(np.column_stack((error,brier)))
                check(loop["pos"].shape == (len(truth), 3, 3, 2, 30, 2, 3), "rollout grid")
                cols.append(distance(loop["pos"]-truth[:, None, None, None]).mean(-1))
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


def check_origins(task, goals, loop, origins):
    """Recover candidate means directly from the V1.2 files in science()."""
    take = selection(task)
    prior = goals["prior"]
    check(np.shape(prior) == () and 0 <= float(prior) <= 1, "training prior")
    for dom, ix in origins.items():
        check(np.array_equal(goals[dom+"_rows"], ix), "endpoint order")
        p = goals[dom+"_p"]
        check(p.shape == ix.shape and np.all((p >= 0) & (p <= 1)), "probability")
        d, v, f = [goals[dom+"_"+s] for s in SOURCES]
        check(d.shape == v.shape == f.shape == (len(ix),6), "goal dimensions")
        check(independent((v-d).reshape(-1,2,3)).max() <= 50.+1e-7, "goal cap")
        close(f, d+p[:,None]*(v-d), "confidence fusion")
    check(np.array_equal(loop["real_rows"], origins["real"][take])
          and np.array_equal(loop["sign"], signs(task)), "rollout origin or sign")
    close(loop["goals"], np.stack([goals["real_"+s][take] for s in SOURCES], 1), "target pairing", 0)
    close(loop["p"], goals["real_p"][take], "confidence pairing", 0)
    close(goals["real_d"][take], loop["d_goal"], "single vs batch D", 1e-5)
    grid = (len(take), 3, 3, 2)
    check(loop["pos"].shape == loop["cmd"].shape == (*grid, 30, 2, 3)
          and loop["ik"].shape == loop["caps"].shape == grid
          and loop["timer_ms"].shape == (*grid, 4), "physical population")


def prior_goals(task, seed, goals):
    path = PREV/f"goals_{task}_{seed}.npz"
    check(path.resolve() == path, "indirect V1.2 input")
    with np.load(path,allow_pickle=False) as prev:
        for dom in ("real","sim"):
            for field in ("rows", "d"):
                close(prev[dom+"_"+field], goals[dom+"_"+field], "V1.2 baseline", 0)
            avg = sum(prev[dom+"_"+s] for s in previous.VISION)/3
            close(avg,goals[dom+"_visual"],"V1.2 visual mean")


def archive(task, seed, summary, modes, truth, loop):
    # V1.2 authenticates D's archived records and evaluates all V1.0 raw traces.
    # Here also compare both complete newly-executed D × linear trajectories.
    previous.archive(task,seed,summary,modes,truth,loop)
    n = REAL[task]
    with np.load(OLD/f"{task}_{seed}.npz",allow_pickle=False) as f:
        traces = f["traces"].reshape(n,18,2,30,2,3)[selection(task)]
    jj = [modes.index((case,"linear_goal")) for case in CASES]
    for j,name in enumerate(("pos","cmd")):
        close(loop[name][:,0,0],traces[:,jj,j], "D linear replay "+name, 0)


def audit_rows(path, exp, task, seed, values, scores):
    """Match every ID to an independently computed scalar."""
    expected = {}
    for domain, goals in values.items():
        for i, row in enumerate(goals):
            for name, v in zip(FIELDS, row, strict=True):
                expected[f"{task}_{seed}_goal_{domain}_{i:03d}_{name}"] = v
    for name in SOURCES:
        for i, trial in zip(selection(task), scores[name]["mean"], strict=True):
            for j, mode in enumerate(CONTROLS):
                for k, case in enumerate(CASES):
                    expected[f"{task}_{seed}_loop_{i:03d}_{name}_{mode}_{case}"] = trial[j, k]
    payload = path.read_bytes()
    records = list(map(json.loads, payload.splitlines()))
    check([r["id"] for r in records] == list(ids(task, seed)), "shard membership or order")
    observed = []
    for r in records:
        check(set(r) == {"id", "score", "status", "run_id", "input_sha256"} and
              r["status"] == "ok" and r["run_id"] == RUN and
              r["input_sha256"] == exp["input_sha256"] and type(r["score"]) in (int, float) and
              exp["min_score"] <= r["score"] <= exp["max_score"], "invalid score")
        if r["id"].endswith("_brier"):
            check(r["score"] <= 1, "Brier range")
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


def calibration(p,y,prior):
    check(p.shape == y.shape and prior.shape == (len(SEEDS),1)
          and np.all((0 <= p) & (p <= 1)) and np.all((0 <= prior) & (prior <= 1)),
          "calibration coverage")
    bins, ece = [], 0.
    idx = np.searchsorted([.2,.4,.6,.8], p, side="right")
    for j in range(5):
        mask = idx==j
        n = int(mask.sum())
        avg, rate = (p[mask].mean(),y[mask].mean()) if n else (None,None)
        bins.append(dict(n=n,mean_p=avg,rate=rate))
        if n:
            ece += n*abs(avg-rate)/y.size
    return dict(mean_p=p.mean(),rate=y.mean(),prior=prior.mean(),brier=((p-y)**2).mean(),
                prior_brier=((prior-y)**2).mean(),ece=ece,bins=bins)


def infer(goals, arrays, probabilities, prior):
    out, cal = {}, {}
    for dom, prefix in (("real", ""), ("sim", "sim_")):
        d, vis, fused, brier = np.moveaxis(goals[dom], -1, 0)
        axes = draw(d.shape[1])
        y = (vis < d).astype(float)
        p = probabilities[dom]
        close((p-y)**2,brier,"Brier reconstruction")
        cal[dom] = calibration(p,y,prior)
        out[prefix+"reliability"] = compare(brier,(prior-y)**2,axes)
        out[prefix+"fusion"] = compare(fused,d,axes)
        out[prefix+"visual"] = compare(fused,vis,axes)
        out[prefix+"visual_d"] = compare(vis,d,axes)
    axes = draw(arrays["d"]["mean"].shape[1])
    for field, k, label, alt in (("mean",0,"tracking","adaptation"),
                                  ("residual",1,"recovery","adaptation_recovery"),
                                  ("mean",1,"pulse","adaptation_pulse")):
        linear = {}
        for src in SOURCES:
            suffix = "" if src=="fused" else "_"+src
            lin, blind, adaptive = np.moveaxis(arrays[src][field][:,:,:,k],-1,0)
            linear[src] = lin
            out[label+suffix] = compare(adaptive,lin,axes)
            out[alt+suffix] = compare(adaptive,blind,axes)
        if k == 0 or field == "residual":
            for key, a, b in (("fusion","fused","d"),("visual","fused","visual"),
                              ("visual_d","visual","d")):
                out["linear_"+label+"_"+key] = compare(linear[a],linear[b],axes)
    return out, cal


def summarize(task, goals, arrays, probabilities, prior):
    n = LOOP[task]
    values = {d: dict(zip(SOURCES, x[...,:3].mean((0, 1)), strict=True)) for d, x in goals.items()}
    first = selection(task)[0]
    example = dict(goals=dict(zip(SOURCES, goals["real"][0, first,:3], strict=True)), sets={})
    sets = {}
    for src, grid in arrays.items():
        sets[src], example["sets"][src] = {}, {}
        for j, ctrl in enumerate(CONTROLS):
            sets[src][ctrl] = {}
            example["sets"][src][ctrl] = dict(clean=grid["mean"][0, 0, j, 0],
                                               pulse=grid["mean"][0, 0, j, 1],
                                               residual=grid["residual"][0, 0, j, 1])
            for k, case in enumerate(CASES):
                trial = {key: x[:, :, j, k] for key, x in grid.items()}
                check(trial["mean"].shape == (len(SEEDS), n), "paired population")
                item = {key: trial[key].mean() for key in ("mean", "end", "follow", "residual", "arrival")}
                item.update(count=trial["mean"].size, ik=int(trial["ik"].sum()),
                            caps=int(trial["caps"].sum()), p95_ms=np.percentile(trial["timer"], 95),
                            p95=np.percentile(trial["mean"].mean(0), 95))
                sets[src][ctrl][case] = item
    paired, cal = infer(goals,arrays,probabilities,prior)
    return dict(real_n=REAL[task], sim_n=SIM[task], loop_n=n, goals=values, sets=sets,
                example=example, paired=paired, calibration=cal)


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
        targets, trials, probs, priors = [], [], [], []
        for seed in SEEDS:
            goals, loop = raw(work, task, seed)
            check_origins(task, goals, loop, origins)
            prior_goals(task,seed,goals)
            g = {}
            priors.append(float(goals["prior"]))
            probs.append({d:goals[d+"_p"].astype(float) for d in refs})
            for dom, truth in refs.items():
                errors = np.column_stack([independent(goals[dom+"_"+s].reshape(-1, 2, 3)
                                                        -truth[:, -1]) for s in SOURCES])
                label = (errors[:,1] < errors[:,0]).astype(float)
                g[dom] = np.column_stack((errors,np.square(probs[-1][dom]-label)))
            archive(task,seed,historical[task],modes,refs["real"],loop)
            scores = {}
            for j, src in enumerate(SOURCES):
                scores[src] = outcomes(task, loop, refs["real"][selection(task)], j)
            path = work/f"rows_{task}_{seed}.jsonl"
            manifest[path.name] = sha(path)
            ledger.update(audit_rows(path, exp, task, seed, g, scores))
            targets.append(g)
            trials.append(scores)
        tables = {d: np.stack([x[d] for x in targets]) for d in refs}
        arrays = {s: {k: np.stack([x[s][k] for x in trials]) for k in trials[0][s]} for s in SOURCES}
        p = {d:np.stack([s[d] for s in probs]) for d in refs}
        tasks[task] = summarize(task, tables, arrays, p, np.array(priors)[:,None])
    check(read(work/"shards.json") == {"shards": manifest} and
          set(manifest) == {p.name for p in work.glob("rows_*.jsonl")} and
          ledger.hexdigest() == sha(work/"scored.jsonl"), "ledger reconciliation")
    statistics = {k: {t: result["paired"][k]["ci"][1] for t, result in tasks.items()} for k in PRIMARY}
    decisions = {k: all(v < 0 for v in group.values()) for k, group in statistics.items()}
    doc = dict(level="independent_mujoco", metrics=["demonstration_mm", "command_mm", "recovery_mm"],
               score_sha256=ledger.hexdigest(), bootstrap=REPEATS, bootstrap_seed=BS_SEED,
               seeds=SEEDS, tasks=tasks, statistics=statistics, decisions=decisions)
    save(work/"science.json", doc)
    print("Replayed", len(exp["expected_ids"]), "scores and matched",
          2*sum(LOOP.values())*len(SEEDS), "D linear branches.", decisions)


if __name__ == "__main__":
    {"verify": verify, "science": science}[sys.argv[1]](Path(sys.argv[2]))
