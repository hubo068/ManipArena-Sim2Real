"""Independent checks of visual decisions and D-only disturbed feedback.

All scoring distances are millimetres. Disturbances are averaged within
episode and seed before estimating uncertainty on the two sampling axes.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"experiments/v1.2/src"))
import stats12 as previous
from stats12 import (REAL, SIM, SEEDS, OLD, V10, LOOP, selection, signs, check, close,
                     read, pinned, save, dump, sha, reference, raw, distance, independent)

RUN = "sim14_gain_01"
PREV = ROOT/".sim-work/runs/sim13_trust_01"
SOURCES = ("d", "visual", "fixed", "fused", "gain")
CONTROLS = ("linear_goal", "track", "recover")
CASES = ("clean", "y20", "yn20", "y10", "x20", "xn20")
PRIMARY = ("gain_d", "gain_fixed", "gain_fused", "tracking", "recovery", "loss")
REPEATS, BS_SEED = 4000, 261284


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
          and exp["expected_ids"] == expected and len(set(expected)) == len(expected) == 39375,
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
                    check(x.shape == (len(t), 5, 6), "goal coverage")
                    cols.append(distance(x.reshape(-1, 5, 2, 3)-t[:, None, -1]))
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


def check_origins(task, goals, loop, origins):
    """Recreate all inferred choices without access to scores or future frames."""
    take = selection(task)
    prior = goals["prior"]
    check(np.shape(prior) == () and 0 <= float(prior) <= 1, "training prior")
    for dom, ix in origins.items():
        check(np.array_equal(goals[dom+"_rows"], ix), "endpoint order")
        p = goals[dom+"_p"]
        check(p.shape == ix.shape and np.all((p >= 0) & (p <= 1)), "probability")
        d, v, fixed, fused, gain = [goals[dom+"_"+s] for s in SOURCES]
        check(d.shape == v.shape == fixed.shape == fused.shape == gain.shape == (len(ix), 6),
              "goal dimensions")
        check(independent((v-d).reshape(-1, 2, 3)).max() <= 50.+1e-7, "goal cap")
        close(fused, d+p[:, None]*(v-d), "confidence fusion")
        close(fixed, d+prior*(v-d), "constant weight")
        pred = goals[dom+"_pred"]
        check(pred.shape == (len(ix), 4) and np.isfinite(pred).all(), "gain predictions")
        # Select the first maximum including the zero-gain D fallback.
        table = np.column_stack((np.zeros(len(ix)), pred))
        alpha = (table == table.max(1, keepdims=True)).argmax(1)/4
        close(goals[dom+"_alpha"], alpha, "gain tie, order or decision", 0)
        close(gain, d+alpha[:, None]*(v-d), "gain interpolation")
    check(np.array_equal(loop["real_rows"], origins["real"][take])
          and np.array_equal(loop["sign"], signs(task)), "rollout origin or sign")
    close(goals["real_d"][take], loop["d_goal"], "single vs batch D", 1e-5)
    grid = (len(take), 3, 6)
    check(loop["pos"].shape == loop["cmd"].shape == (*grid, 30, 2, 3)
          and loop["ik"].shape == loop["caps"].shape == grid
          and loop["timer_ms"].shape == (*grid, 4), "physical population")


def prior_goals(task, seed, goals):
    path = PREV/f"goals_{task}_{seed}.npz"
    check(path.resolve() == path, "indirect V1.3 input")
    with np.load(path, allow_pickle=False) as prev:
        close(prev["prior"], goals["prior"], "V1.3 training prior", 0)
        for dom in ("real", "sim"):
            for field in ("rows", "d", "visual", "fused", "p"):
                key = dom+"_"+field
                close(prev[key], goals[key], "V1.3 baseline "+key, 0)


def archive(task, seed, summary, modes, truth, loop):
    # Map the two legacy cases back onto the original [source, control, case] grid.
    view = dict(loop)
    for name in ("pos", "cmd"):
        view[name] = loop[name][:, None, :, :2]
    previous.archive(task, seed, summary, modes, truth, view)
    n = REAL[task]
    with np.load(OLD/f"{task}_{seed}.npz", allow_pickle=False) as f:
        traces = f["traces"].reshape(n, 18, 2, 30, 2, 3)[selection(task)]
    jj = [modes.index((case, "linear_goal")) for case in previous.CASES]
    for j, name in enumerate(("pos", "cmd")):
        close(loop[name][:, 0, :2], traces[:, jj, j], "D linear replay "+name, 0)


def outcomes(task, loop, truth):
    p, c = loop["pos"], loop["cmd"]
    check(np.isfinite(p).all() and np.isfinite(c).all(), "nonfinite trace")
    check(np.all(c[..., :8, :, :] == c[:, :1, :1, :8]), "command before feedback")
    check(np.all(p[..., :4, :, :] == p[:, :1, :1, :4]), "motion before disturbance")
    check(np.all(p[..., :8, :, :] == p[:, :1, :, :8]), "different initial packets")
    direction = signs(task)[:, None, None]*np.array([1, -1])
    offset = np.zeros_like(p)
    sep = p[:, :, 1:, 7]-p[:, :, :1, 7]
    check(np.all(independent(sep) > 0), "missing displacement")
    for j, (axis, amount) in enumerate(((1, 20), (1, -20), (1, 10), (0, 20), (0, -20))):
        offset[:, :, j+1, 4:8, :, axis] = direction[:, :, None, :]*(amount/1000.)
        check(np.all(np.median(sep[:, :, j, :, axis]*direction*amount, axis=0) > 0),
              "reversed displacement")
    close(loop["injection"], offset, "applied perturbation", 1e-12)
    error = independent(p-truth[:, None, None])
    displacement = independent(p-p[:, :, :1])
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
        for j in (0, 2, 3):
            paired[prefix+"gain_"+SOURCES[j]] = compare(goals[dom][..., 4], goals[dom][..., j], axes)
    clean = arrays["mean"][..., 0]
    axes = draw(clean.shape[1])
    paired["tracking"] = compare(clean[..., 2], clean[..., 0], axes)
    paired["tracking_loss"] = compare(clean[..., 2], clean[..., 1], axes)
    disturbed = arrays["residual"][..., 1:]
    for suffix, data in [("", disturbed.mean(-1))] + [
            ("_"+case, disturbed[..., j]) for j, case in enumerate(CASES[1:])]:
        paired["recovery"+suffix] = compare(data[..., 2], data[..., 0], axes)
        paired["loss"+suffix] = compare(data[..., 2], data[..., 1], axes)
    return paired


def gains(errors, alpha, pred):
    actual = errors[..., 0]-errors[..., 4]
    check(actual.shape == alpha.shape and pred.shape == (*actual.shape, 4), "gain diagnostics")
    predicted = np.maximum(0., pred.astype(float).max(-1))
    hist = np.bincount((alpha*4).astype(int).ravel(), minlength=5).tolist()
    check(len(hist) == 5 and sum(hist) == actual.size, "gain histogram")
    nonzero = alpha > 0
    return dict(mean_pred=predicted.mean(), mean_true=actual.mean(),
                mae=np.abs(predicted-actual).mean(), hist=hist,
                chosen=int(nonzero.sum()), wins=int((nonzero & (actual > 0)).sum()))


def summarize(task, goals, arrays, choices):
    n = LOOP[task]
    values = {d: dict(zip(SOURCES, x.mean((0, 1)), strict=True)) for d, x in goals.items()}
    gain = {d: gains(errors, choices[d+"_alpha"], choices[d+"_pred"]) for d, errors in goals.items()}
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
                paired=infer(goals, arrays), gain=gain)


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
        targets, trials, choices = [], [], []
        for seed in SEEDS:
            goals, loop = raw(work, task, seed)
            check_origins(task, goals, loop, origins)
            prior_goals(task,seed,goals)
            g = {}
            choices.append({d+s: goals[d+s] for d in refs for s in ("_alpha", "_pred")})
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
