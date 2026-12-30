"""Frozen V1.2 grid, independent trajectory replay and paired inference.

Only this scoring path reads future demonstrations. The simulation and
recorded real populations are not paired to each other.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"experiments/v1.1/src"))
import stats11 as old
from stats11 import (REAL, SIM, SEEDS, CASES, OLD, V10, check, close, read, pinned,
                     save, dump, sha, reference, raw, distance, independent)

RUN = "sim12_goals_01"
LOOP = dict(blocks=32, fruit=56, buttons=47)
VISION = ("single", "multi", "object")
SOURCES = ("d", *VISION)
CONTROLS = ("linear_goal", "unmatched", "matched")
PRIMARY = ("multi", "object", "matching", "linear", "recovery")
REPEATS, BS_SEED = 4000, 261282


def selection(task):
    n, k = REAL[task], LOOP[task]
    return np.array([int((i+.5)*n/k) for i in range(k)])


def signs(task):
    n = REAL[task]
    return np.random.default_rng([261280, n]).choice([-1, 1], n)[selection(task)]


def ids(task, seed):
    for domain, counts in (("real", REAL), ("sim", SIM)):
        for i in range(counts[task]):
            for src in SOURCES:
                yield f"{task}_{seed}_goal_{domain}_{i:03d}_{src}"
    for i in selection(task):
        for src in VISION:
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
                    check(x.shape == (len(t), 4, 6), "goal coverage")
                    cols.append(distance(x.reshape(-1, 4, 2, 3)-t[:, None, -1]))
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
    take = selection(task)
    for domain, rows in origins.items():
        check(np.array_equal(goals[domain+"_rows"], rows), "endpoint order")
        for src in VISION:
            gap = goals[domain+"_"+src]-goals[domain+"_d"]
            check(independent(gap.reshape(len(rows), 2, 3)).max() <= 50.+1e-7, "goal cap")
    check(np.array_equal(loop["real_rows"], origins["real"][take])
          and np.array_equal(loop["sign"], signs(task)), "rollout origin or sign")
    close(loop["goals"], np.stack([goals["real_"+s][take] for s in VISION], 1), "target pairing", 0)
    close(goals["real_d"][take], loop["d_goal"], "single vs batch D", 1e-5)
    grid = (len(take), 3, 3, 2)
    check(loop["pos"].shape == loop["cmd"].shape == (*grid, 30, 2, 3)
          and loop["ik"].shape == loop["caps"].shape == grid
          and loop["timer_ms"].shape == (*grid, 4), "physical population")


def outcomes(task, loop, truth, j):
    """Second score: independently reconstruct each case from the saved trace."""
    p, c = loop["pos"][:, j], loop["cmd"][:, j]
    check(np.isfinite(p).all() and np.isfinite(c).all(), "nonfinite trace")
    close(p[:, :, 1, :4], p[:, :, 0, :4], "motion before disturbance", 0)
    close(c[:, :, 1, :8], c[:, :, 0, :8], "command before feedback", 0)
    sep = p[:, :, 1, 7]-p[:, :, 0, 7]
    check(np.all(independent(sep) > 0) and
          np.all(np.median(sep[..., 1]*signs(task)[:, None, None]*[1, -1], axis=0) > 0),
          "missing or reversed disturbance")
    error = independent(p-truth[:, None, None])
    displacement = independent(p-p[:, :, :1])
    ik, caps, timer = (loop[k][:, j] for k in ("ik", "caps", "timer_ms"))
    for counts, limit in ((ik, 30), (caps, 3)):
        check(counts.dtype.kind in "iu" and counts.min() >= 0 and counts.max() <= limit,
              "interventions")
    check(np.isfinite(timer).all() and timer.min() >= 0, "callback latency")
    return dict(mean=error.mean(-1), end=error[..., -1], follow=independent(p-c).mean(-1),
                residual=displacement[..., 20:].mean(-1), arrival=displacement[..., 7],
                ik=ik, caps=caps, timer=timer)


def archive(task, seed, summary, modes, truth, loop):
    """Rebuild both V1.0 D controls, retaining identical rows for the contrasts."""
    n, take = REAL[task], selection(task)
    stem = f"{task}_{seed}"
    path = OLD/(stem+".done.json")
    receipt = read(pinned(path, summary["shards"][path.name]))
    check(receipt["n"] == 18*n and receipt["mujoco"] == "3.2.7", "archive dimensions")
    rows = pinned(OLD/(stem+".jsonl"), receipt["file"]).read_bytes().splitlines()
    data = list(map(json.loads, rows))
    check([r["id"] for r in data] ==
          [f"{stem}_{i:03d}_{k}_{m}" for i in range(n) for k, m in modes], "archive order")
    jj = np.array([[modes.index((k, m)) for k in CASES] for m in old.CONTROLS])
    with np.load(pinned(OLD/(stem+".npz"), receipt["trace"]), allow_pickle=False) as f:
        traces = f["traces"].reshape(n, 18, 2, 30, 2, 3)[:, jj]
    p, c = traces[:, :, :, 0], traces[:, :, :, 1]
    for name, original in (("pos", p), ("cmd", c)):
        check(np.array_equal(loop["baseline_"+name], original[0]), "V1.0 baseline drift")
        check(np.all(loop[name][..., :8, :, :] == original[take, None, :1, :, :8]),
              "first packet changed before goal handoff")

    def field(key):
        return np.asarray([[[data[i*18+j][key] for j in pair] for pair in jj] for i in range(n)])

    scores = old.outcomes(p, c, truth, independent)
    for key, measured in scores.items():
        close(measured, field(key), "V1.0 replay "+key)
    d = independent(loop["d_goal"].reshape(len(take), 2, 3)-truth[take, -1])
    close(np.broadcast_to(d[:, None, None], (len(take), 2, 2)), field("goal")[take], "D endpoints")
    scores.update(old.diagnostics(field("ik"), field("caps"), field("timer"), n))
    return {key: val[take] for key, val in scores.items()}


def audit_rows(path, exp, task, seed, values, scores):
    """Match every ID to an independently computed scalar."""
    expected = {}
    for domain, goals in values.items():
        for i, row in enumerate(goals):
            for name, v in zip(SOURCES, row, strict=True):
                expected[f"{task}_{seed}_goal_{domain}_{i:03d}_{name}"] = v
    for name in VISION:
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
    out = {}
    for domain, prefix in (("real", ""), ("sim", "sim_")):
        d, single, multi, obj = np.moveaxis(goals[domain], -1, 0)
        axes = draw(d.shape[1])
        for name, vals in zip(VISION, (single, multi, obj), strict=True):
            if name != "single":
                out[prefix+name] = compare(vals, single, axes)
            out[prefix+name+"_d"] = compare(vals, d, axes)
    axes = draw(arrays["single"]["mean"].shape[1])
    for field, k, key, linear in (("mean", 0, "matching", "linear"),
                                  ("residual", 1, "recovery", "linear_recovery"),
                                  ("mean", 1, "pulse", "linear_pulse")):
        policy = np.stack([arrays[src][field][:, :, :, k] for src in VISION])
        # Average the three visual schemes within each seed and whole episode.
        # Treating them as independent episodes would inflate the denominator.
        for suffix, trials in [("", policy.mean(0)), *zip(("_"+s for s in VISION), policy)]:
            lin, unmatched, matched = np.moveaxis(trials, -1, 0)
            out[key+suffix] = compare(matched, unmatched, axes)
            out[linear+suffix] = compare(matched, lin, axes)
        if key in {"matching", "recovery"}:
            diffs = policy[..., 2]-policy[..., 1]
            label = "interaction" if key == "matching" else "interaction_recovery"
            for j, src in enumerate(VISION[1:], 1):
                out[label+"_"+src] = compare(diffs[j], diffs[0], axes)
    return out


def summarize(task, goals, arrays):
    n = LOOP[task]
    values = {d: dict(zip(SOURCES, x.mean((0, 1)), strict=True)) for d, x in goals.items()}
    first = selection(task)[0]
    example = dict(goals=dict(zip(SOURCES, goals["real"][0, first], strict=True)), sets={})
    sets = {}
    for src, grid in arrays.items():
        sets[src], example["sets"][src] = {}, {}
        for j, ctrl in enumerate(old.CONTROLS if src == "d" else CONTROLS):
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
    return dict(real_n=REAL[task], sim_n=SIM[task], loop_n=n, goals=values, sets=sets,
                example=example, paired=infer(goals, arrays))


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
        targets, trials = [], []
        for seed in SEEDS:
            goals, loop = raw(work, task, seed)
            check_origins(task, goals, loop, origins)
            g = {}
            for dom, truth in refs.items():
                g[dom] = np.column_stack([independent(goals[dom+"_"+s].reshape(-1, 2, 3)
                                                        -truth[:, -1]) for s in SOURCES])
            scores = {"d": archive(task, seed, historical[task], modes, refs["real"], loop)}
            for j, src in enumerate(VISION):
                scores[src] = outcomes(task, loop, refs["real"][selection(task)], j)
            path = work/f"rows_{task}_{seed}.jsonl"
            manifest[path.name] = sha(path)
            ledger.update(audit_rows(path, exp, task, seed, g, scores))
            targets.append(g)
            trials.append(scores)
        tables = {d: np.stack([x[d] for x in targets]) for d in refs}
        arrays = {s: {k: np.stack([x[s][k] for x in trials]) for k in trials[0][s]} for s in SOURCES}
        tasks[task] = summarize(task, tables, arrays)
    check(read(work/"shards.json") == {"shards": manifest} and
          set(manifest) == {p.name for p in work.glob("rows_*.jsonl")} and
          ledger.hexdigest() == sha(work/"scored.jsonl"), "ledger reconciliation")
    statistics = {k: {t: result["paired"][k]["ci"][1] for t, result in tasks.items()} for k in PRIMARY}
    decisions = {k: all(v < 0 for v in group.values()) for k, group in statistics.items()}
    doc = dict(level="independent_mujoco", metrics=["demonstration_mm", "command_mm", "recovery_mm"],
               score_sha256=ledger.hexdigest(), bootstrap=REPEATS, bootstrap_seed=BS_SEED,
               seeds=SEEDS, tasks=tasks, statistics=statistics, decisions=decisions)
    save(work/"science.json", doc)
    print("Replayed", len(exp["expected_ids"]), "scores including same-origin comparisons to",
          4*sum(LOOP.values())*len(SEEDS), "archived branches.", decisions)


if __name__ == "__main__":
    {"verify": verify, "science": science}[sys.argv[1]](Path(sys.argv[2]))
