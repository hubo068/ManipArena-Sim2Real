"""Score V1.1 observations without running a controller or fitting a model.

verify() writes an ordered projection from trajectories. science() reopens the
trajectory arrays, uses a separate interpolation and distance calculation,
and checks each combination before doing paired inference. Historical controls
are scored from the V1.0 trajectories, outside the new-branch denominator.
"""
import hashlib
import json
from pathlib import Path
import sys

try:
    import numpy as np
except ImportError:
    np = None  # The frozen ID list can also be read on a reporting-only host.

ROOT = Path(__file__).resolve().parents[3]
V10 = ROOT/"experiments/v1.0"
OLD = V10/"data"
sys.path[:0] = [str(ROOT/"experiments/shared"), str(ROOT/"v08/src")]
REAL = dict(blocks=72, fruit=129, buttons=107)
SIM = dict(blocks=99, fruit=100, buttons=132)
SEEDS = tuple(range(261270, 261277))
SOURCES = ("d", "state", "vision")
CONTROLS = ("linear_goal", "guided")
CASES = ("clean", "pulse")
RUN = "sim11_front_01"
REPEATS, BS_SEED = 4000, 261281


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    check(path.resolve() == path, "indirect input")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pinned(path, digest):
    check(sha(path) == digest, "modified "+path.name)
    return path


def dump(obj):
    return json.dumps(obj, default=lambda a: a.tolist(), allow_nan=False, separators=(",", ":"))+"\n"


def save(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        f.write(dump(obj))


def close(a, b, why, tol=1e-8):
    check(np.shape(a) == np.shape(b) and np.allclose(a, b, atol=tol, rtol=0), why)


def ids(task, seed):
    for domain, counts in (("real", REAL), ("sim", SIM)):
        for i in range(counts[task]):
            for src in SOURCES:
                yield f"{task}_{seed}_goal_{domain}_{i:03d}_{src}"
    for i in range(REAL[task]):
        for src in SOURCES[1:]:
            for ctrl in CONTROLS:
                for case in CASES:
                    yield f"{task}_{seed}_loop_{i:03d}_{src}_{ctrl}_{case}"


def expected_ids():
    return [key for task in REAL for seed in SEEDS for key in ids(task, seed)]


def contract(work):
    exp = read(work/"cohort.json")["experiment"]
    expected = expected_ids()
    check(exp["run_id"] == RUN and exp["input_sha256"] == sha(work/"input.jsonl") and
          exp["expected_ids"] == expected and len(set(expected)) == len(expected) == 30667,
          "unmatched pilot inputs or branch grid")
    return exp


def reference(task, domain, second, origins=None):
    meta = read(pinned(ROOT/"v05/data/inputs.json",
                       "4ac99fc5161de5d0d9ce18dbc0f3fb30d4bbbb40e1ff744c9bc59340f3f64dca"))
    tag = task+("_real_check" if domain == "real" else "_new_check")
    n = (REAL if domain == "real" else SIM)[task]
    with np.load(pinned(ROOT/"v05/cache"/(tag+".npz"), meta["sets"][tag]["sha256"]),
                 allow_pickle=False) as f:
        sz, x = f["sizes"], f["x"]
        if second:
            labels = f["y"]
    check(len(sz) == n and sz.min() > 20 and x.shape == (sz.sum(), 52), "episode windows")
    start = sz.cumsum()-sz+np.random.default_rng(261279).integers(sz-20)
    if origins is not None:
        origins[domain] = start
    if domain == "real":
        path = pinned(OLD/"input.jsonl", "f173cced7ed5fa285b83941658300d31fce32920ce12475a33e31e50f9ad18b8")
        obs = [r for r in map(json.loads, path.read_bytes().splitlines()) if r["task"] == task]
        sign = np.random.default_rng([261280, n]).choice([-1, 1], n)
        check([v["index"] for v in obs] == list(range(n)) and
              [v["main"]["row"] for v in obs] == start.tolist() and
              [v["sign"] for v in obs] == sign.tolist(), "historical start or pulse sign")
        close(x[start], [v["main"]["x"] for v in obs], "historical observations", 0.)
    xyz = x[start[:, None]+np.arange(21)][:, :, [0, 1, 2, 7, 8, 9]].astype(float)
    if second:
        close(xyz[:, -1]-xyz[:, 0], labels[start][:, [42, 43, 44, 49, 50, 51]],
              "one-second label index or frame shift", 1e-6)  # cache rounded to float32, metres
        # Interpolate each time series on the physical 30 Hz clock.
        ticks = np.arange(1, 31)/30.
        times = np.arange(21)/20.
        value = np.stack([np.interp(ticks, times, v) for v in xyz.transpose(0, 2, 1).reshape(-1, 21)])
        return value.reshape(n, 2, 3, 30).transpose(0, 3, 1, 2)
    i, w = divmod(np.arange(2, 61, 2), 3)
    return (xyz[:, i]+(xyz[:, i+(w > 0)]-xyz[:, i])*w[None, :, None]/3).reshape(n, 30, 2, 3)


def distance(delta):
    return 1000*np.linalg.norm(delta, axis=-1).max(axis=-1)


def independent(delta):
    return np.maximum.reduce(np.hypot.reduce(delta, axis=-1), axis=-1)*1000


def outcomes(pos, cmd, truth, length):
    """pos and cmd have axes [episode, control, condition, tick, arm, xyz]."""
    n = len(truth)
    check(pos.shape == cmd.shape == (n, 2, 2, 30, 2, 3) and
          np.isfinite(pos).all() and np.isfinite(cmd).all(), "non-finite or incomplete trial")
    close(pos[:, :, 1, :4], pos[:, :, 0, :4], "motion before pulse")
    close(cmd[:, :, 1, :8], cmd[:, :, 0, :8], "command before first feedback")
    sep = pos[:, :, 1]-pos[:, :, 0]
    signs = np.random.default_rng([261280, n]).choice([-1, 1], n)
    check(np.all(length(sep[:, :, 7]) > 0) and
          np.all(np.median(sep[:, :, 7, :, 1]*signs[:, None, None]*[1, -1], axis=0) > 0),
          "missing or reversed disturbance")
    deviation = length(pos-pos[:, :, :1])
    error = length(pos-truth[:, None, None])
    return dict(mean=error.mean(-1), end=error[..., -1], follow=length(pos-cmd).mean(-1),
                residual=deviation[..., 20:].mean(-1), arrival=deviation[..., 7])


def goal_errors(goals, refs, length):
    values = {}
    for key, truth in refs.items():
        x = np.stack([goals[key+"_"+s] for s in SOURCES], axis=1)
        check(x.shape == (len(truth), 3, 6) and np.isfinite(x).all(), "goal dimensions")
        values[key] = length(x.reshape(len(truth), 3, 2, 3)-truth[:, None, -1])
    return values


def raw(work, task, seed):
    for prefix in ("goals", "loop"):
        path = work/f"{prefix}_{task}_{seed}.npz"
        check(path.resolve() == path, "linked rollout input")
        with np.load(path, allow_pickle=False) as f:
            yield {k: f[k] for k in f.files}


def verify(work):
    work = Path(work).resolve()
    exp = contract(work)
    manifest = {}
    with (work/"scored.jsonl").open("x", encoding="utf8", newline="\n") as total:
        for task in REAL:
            refs = {d: reference(task, d, False) for d in ("real", "sim")}
            for seed in SEEDS:
                goals, loop = raw(work, task, seed)
                g = goal_errors(goals, refs, distance)
                n = REAL[task]
                close(goals["real_d"], loop["d_goal"], "initial D target", 1e-5)
                check(loop["pos"].shape == loop["cmd"].shape == (n, 2, 2, 2, 30, 2, 3),
                      "new controller grid")
                err = [outcomes(loop["pos"][:, j], loop["cmd"][:, j], refs["real"],
                                distance)["mean"] for j in range(2)]
                scores = np.concatenate((g["real"].ravel(), g["sim"].ravel(),
                                         np.stack(err, axis=1).ravel()))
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



def diagnostics(ik, caps, timer, n):
    for x, limit in ((ik, 30), (caps, 3)):
        check(x.shape == (n, 2, 2) and x.dtype.kind in "iu" and
              x.min() >= 0 and x.max() <= limit, "invalid intervention counts")
    check(timer.shape == (n, 2, 2, 4) and np.isfinite(timer).all() and timer.min() >= 0,
          "callback timing")
    return dict(ik=ik, caps=caps, timer=timer)


def archive(task, seed, summary, modes, truth, loop):
    """Recover all four old D branches for each main origin, never the alternate origin."""
    n = len(truth)
    stem = task+"_"+str(seed)
    path = OLD/(stem+".done.json")
    receipt = read(pinned(path, summary["shards"][path.name]))
    check(receipt["n"] == 18*n and receipt["mujoco"] == "3.2.7", "archive dimensions")
    rows = pinned(OLD/(stem+".jsonl"), receipt["file"]).read_bytes().splitlines()
    data = list(map(json.loads, rows))
    check([r["id"] for r in data] ==
          [f"{stem}_{i:03d}_{k}_{m}" for i in range(n) for k, m in modes], "archive order")
    jj = np.array([[modes.index((k, m)) for k in CASES] for m in CONTROLS])
    with np.load(pinned(OLD/(stem+".npz"), receipt["trace"]), allow_pickle=False) as f:
        traces = f["traces"].reshape(n, 18, 2, 30, 2, 3)[:, jj]
    p, c = traces[:, :, :, 0], traces[:, :, :, 1]
    for name, original in (("pos", p), ("cmd", c)):
        check(np.array_equal(loop["baseline_"+name], original[0]), "V1.0 baseline drift")
        check(np.all(loop[name][..., :8, :, :] == original[:, None, :, :, :8]),
              "first packet changed before goal handoff")

    def field(key):
        return np.asarray([[[data[i*18+j][key] for j in pair] for pair in jj] for i in range(n)])

    scores = outcomes(p, c, truth, independent)
    for key, measured in scores.items():
        close(measured, field(key), "V1.0 replay "+key)
    d = independent(loop["d_goal"].reshape(n, 2, 3)-truth[:, -1])
    close(np.broadcast_to(d[:, None, None], (n, 2, 2)), field("goal"), "V1.0 endpoints")
    scores.update(diagnostics(field("ik"), field("caps"), field("timer"), n))
    return scores


def audit_rows(path, exp, task, seed, values, scores):
    """Match each ID to a named value independently of the flattening in verify()."""
    expected = {}
    for domain, goals in values.items():
        for i, row in enumerate(goals):
            for name, v in zip(SOURCES, row, strict=True):
                expected[f"{task}_{seed}_goal_{domain}_{i:03d}_{name}"] = v
    for name in ("vision", "state"):
        for i, trial in enumerate(scores[name]["mean"]):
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


def compare(a, b, axes):
    from science10 import contrasts
    from paired08 import paired
    check(np.isfinite(a).all() and np.isfinite(b).all(), "non-finite paired sample")
    result = contrasts(a, b, *axes)
    # A difference-in-differences may have signed inputs. Supply its signed
    # delta as two nonnegative parts to the original episode-error checker.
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


def draw(n):
    from science10 import weights
    streams = np.random.SeedSequence(BS_SEED).spawn(2)
    return [weights(k, child, REPEATS) for k, child in zip((len(SEEDS), n), streams)]


def infer(goals, arrays):
    out = {}
    for domain, prefix in (("real", ""), ("sim", "sim_")):
        d, state, vision = np.moveaxis(goals[domain], -1, 0)
        axes = draw(len(d[0]))
        out[prefix+"visual"] = compare(vision, state, axes)
        out[prefix+"visual_d"] = compare(vision, d, axes)
        out[prefix+"state_d"] = compare(state, d, axes)
    axes = draw(goals["real"].shape[1])
    error = goals["real"][:, :, 2].mean(0)
    low = error <= np.median(error)
    strata = dict(median=np.median(error), low_n=int(low.sum()))
    for metric, key, k in (("tracking", "mean", 0), ("pulse", "mean", 1),
                           ("recovery", "residual", 1)):
        diffs = {}
        for src in SOURCES:
            linear, guided = (arrays[src][key][:, :, j, k] for j in range(2))
            diffs[src] = guided-linear
            out[metric+("" if src == "vision" else "_"+src)] = compare(guided, linear, axes)
        for j, name in enumerate(CONTROLS):
            out[metric+"_gain_"+name] = compare(arrays["vision"][key][:, :, j, k],
                                                arrays["state"][key][:, :, j, k], axes)
        if metric in ("tracking", "recovery"):
            name = "interaction" if metric == "tracking" else "interaction_recovery"
            out[name] = compare(diffs["vision"], diffs["state"], axes)
            for side, mask in (("low", low), ("high", ~low)):
                strata[metric+"_"+side] = diffs["vision"][:, mask].mean() if mask.any() else None
    return out, strata


def summarize(task, goals, arrays, old):
    n = REAL[task]
    values = {domain: dict(zip(SOURCES, x.mean(axis=(0, 1)))) for domain, x in goals.items()}
    example = dict(goals=dict(zip(SOURCES, goals["real"][0, 0])), sets={})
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
                            caps=int(trial["caps"].sum()), p95_ms=np.percentile(trial["timer"], 95))
                if src == "d":
                    baseline = old["sets"][case][ctrl]
                    for key, v in item.items():
                        close(v, baseline[key], "V1.0 benchmark "+key)
                    close(values["real"]["d"], baseline["goal"], "batched D vs V1.0", .02)
                item["p95"] = np.percentile(trial["mean"].mean(0), 95)
                sets[src][ctrl][case] = item
    paired, strata = infer(goals, arrays)
    return dict(real_n=n, sim_n=SIM[task], goals=values, sets=sets, example=example,
                paired=paired, strata=strata)



def check_origins(goals, loop, origins):
    n = len(origins["real"])
    for domain, rows in origins.items():
        check(np.array_equal(goals[domain+"_rows"], rows), "endpoint order")
        for src in ("state", "vision"):
            gap = goals[domain+"_"+src]-goals[domain+"_d"]
            check(independent(gap.reshape(len(rows), 2, 3)).max() <= 50.+1e-7, "goal cap")
    check(np.array_equal(loop["real_rows"], origins["real"]) and
          np.array_equal(loop["sign"], np.random.default_rng([261280, n]).choice([-1, 1], n)),
          "rollout origin or sign")
    close(loop["goals"], np.stack([goals["real_"+s] for s in SOURCES[1:]], 1), "target pairing", 0)
    close(goals["real_d"], loop["d_goal"], "single vs batch D", 1e-5)
    check(loop["pos"].shape == loop["cmd"].shape == (n, 2, 2, 2, 30, 2, 3) and
          loop["ik"].shape == loop["caps"].shape == (n, 2, 2, 2) and
          loop["timer_ms"].shape == (n, 2, 2, 2, 4), "physical population")


def science(work):
    work = Path(work).resolve()
    exp = contract(work)
    cfg = read(pinned(V10/"configs/v10.json",
                       "3ee741ec0f0713e8f2a7339b5c0f25eacfd6944fdaeb243284e621544ab7a019"))
    old = read(pinned(OLD/"summary.json",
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
            check_origins(goals, loop, origins)
            g = goal_errors(goals, refs, independent)
            scores = {"d": archive(task, seed, old[task], modes, refs["real"], loop)}
            for j, src in enumerate(("state", "vision")):
                scores[src] = outcomes(loop["pos"][:, j], loop["cmd"][:, j], refs["real"], independent)
                scores[src].update(diagnostics(loop["ik"][:, j], loop["caps"][:, j],
                                                loop["timer_ms"][:, j], REAL[task]))
            path = work/f"rows_{task}_{seed}.jsonl"
            manifest[path.name] = sha(path)
            ledger.update(audit_rows(path, exp, task, seed, g, scores))
            targets.append(g)
            trials.append(scores)
        tables = {d: np.stack([x[d] for x in targets]) for d in refs}
        arrays = {s: {k: np.stack([x[s][k] for x in trials]) for k in trials[0][s]} for s in SOURCES}
        tasks[task] = summarize(task, tables, arrays, old[task])
    check(read(work/"shards.json") == {"shards": manifest} and
          set(manifest) == {p.name for p in work.glob("rows_*.jsonl")} and
          ledger.hexdigest() == sha(work/"scored.jsonl"), "ledger reconciliation")
    statistics = {k: {t: result["paired"][k]["ci"][1] for t, result in tasks.items()}
                  for k in ("visual", "tracking", "recovery")}
    decisions = {k: all(v < 0 for v in group.values()) for k, group in statistics.items()}
    doc = dict(level="independent_mujoco", metrics=["demonstration_mm", "command_mm", "recovery_mm"],
               score_sha256=ledger.hexdigest(), bootstrap=REPEATS, bootstrap_seed=BS_SEED,
               seeds=SEEDS, tasks=tasks, statistics=statistics, decisions=decisions)
    save(work/"science.json", doc)
    print("Replayed", len(exp["expected_ids"]), "scores and", 4*sum(REAL.values())*len(SEEDS),
          "archived branches.", decisions)


if __name__ == "__main__":
    {"verify": verify, "science": science}[sys.argv[1]](Path(sys.argv[2]))
