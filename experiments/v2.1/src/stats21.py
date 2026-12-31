"""V2.1 learning curves, paired simulation contrasts and raw trajectory audit.

Each shard has one ordered score per pre-registered endpoint or closed rollout.
Scoring reopens the traces with a second interpolation and norm implementation;
training sets, seed counts and endpoint selections cannot change after freezing.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/"experiments"/v/"src") for v in ("v2.0","v1.8")]
from stats20 import (REAL, SIM, SEEDS, LOOP, selection, signs, check, close, read,
                     save, dump, sha, reference, raw, distance, independent, starts,
                     draw, compare, REPEATS, BS_SEED)

RUN = "sim21_scale_01"
PREV = ROOT/".sim-work/runs/sim20_interface_01_verify"
SIZES = (6, 12, 24, 48)
HISTORICAL = ("oldA", "oldB", "oldC", "oldE")
SOURCES = tuple(f"{g}{n}" for n in SIZES for g in "RACE")+HISTORICAL
CONTROLS = SOURCES
CASES = ("p15_0", "p15_0_wave")
PRIMARY = tuple(f"{g}{n}_{r}{n}" for n in SIZES for r in "AR" for g in "CE")+("A48_A6",)
PAIRS = {f"{a}{n}_{b}{n}": (a+str(n), b+str(n)) for n in SIZES
         for a,b in ("CA", "EA", "CR", "ER", "EC", "AR")}
PAIRS.update({k: tuple(k.split("_")) for k in ("A12_A6","A24_A12","A48_A24","A48_A6")})
INTERACTIONS = {f"{a}_{b}_scale": (f"{a}48_{b}48", f"{a}6_{b}6")
                for a,b in ("CA", "EA", "CR", "ER")}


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
          and exp["expected_ids"] == expected and len(set(expected)) == len(expected) == 101780,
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
        origin = states[dom][:,[0,1,2,7,8,9]]
        for key in SOURCES:
            check(independent((z[key]-origin).reshape(-1,2,3)).max()<=400.0001, "goal cap")
    check(np.array_equal(loop["real_rows"], origins["real"][take])
          and np.array_equal(loop["sign"], signs(task)), "rollout origin or sign")
    grid = (len(take), len(CONTROLS), len(CASES))
    close(loop["qvel"], np.zeros((*grid, 12)), "initial joint velocity", 0)
    initial = states["real"][take][:, [0,1,2,7,8,9]].reshape(-1,2,3)
    close(loop["start_xyz"], initial, "filter origin", 1e-12)
    check(loop["pos"].shape == loop["cmd"].shape == loop["drive"].shape == (*grid, 30, 2, 3)
          and loop["ik"].shape == loop["caps"].shape == grid
          and loop["timer_ms"].shape == (*grid, 4), "physical population")


def check_baselines(task, seed, goals, loop):
    """Verify every archived V2.0 endpoint, first-origin replay and old branch."""
    stem = f"{task}_{seed}.npz"
    path = PREV/("goals_"+stem)
    check(path.resolve() == path, "indirect historical goal file")
    with np.load(path, allow_pickle=False) as prior:
        for dom in ("real_", "sim_"):
            check(np.array_equal(prior[dom+"rows"], goals[dom+"rows"]), "prior origin")
            for key in HISTORICAL:
                close(prior[dom+key[3:]], goals[dom+key], "V2.0 endpoint "+key, 0)
    path = PREV/("loop_"+stem)
    check(path.resolve() == path, "indirect historical loop file")
    mask = np.zeros((LOOP[task],20,2),bool)
    mask[:,16:] = True
    check(loop["reused"].dtype == bool and np.array_equal(loop["reused"], mask), "reuse mask")
    origins = {"sign", "real_rows", "start_xyz", "d_goal"}
    grid = {"gain", "pos", "cmd", "drive", "injection", "ik", "caps", "qvel", "timer_ms"}
    fields = origins|grid|{"baseline_pos", "baseline_cmd", "first_xyz", "reused"}
    with np.load(path, allow_pickle=False) as prior:
        check(set(loop) == fields, "field roster")
        for name in ("pos", "cmd"):
            close(prior[name][0,4,:2], loop["baseline_"+name], "probe "+name, 0)
        for key in sorted(origins|grid):
            before, now = prior[key], loop[key]
            if key in grid:
                check(before.shape[1:3] == (13,6), "historical axes")
                before = before[:,[4,5,6,8],:2]
                now = now[:,16:]
            check(before.dtype == now.dtype and np.array_equal(before, now), "V2.0 loop "+key)


def outcomes(task, loop, truth):
    """Recompute pulse, drive, tracking, command and perturbation clocks."""
    p,c = loop["pos"], loop["cmd"]
    check(np.isfinite(p).all() and np.isfinite(c).all(), "nonfinite trace")
    check(np.all(c[..., :8,:,:] == c[:, :1, :1, :8]), "command before feedback")
    check(np.all(p[..., :8,:,:] == p[:, :1, :, :8]), "different initial packets")
    check(np.all(p[:, :, 0, :4] == p[:, :, 1, :4]), "motion before disturbance")
    direction = signs(task)[:, None, None]*np.array([1, -1])
    signal = .020*np.sin(np.arange(1,17)*np.pi/8)
    offset = np.zeros_like(p)
    offset[:, :, 1, 4:20, :, 1] = direction[:, :, None]*signal[None,None,:,None]
    sep = p[:, :, 1, 7]-p[:, :, 0, 7]
    check(np.all(independent(sep) > 0) and
          np.all(np.median(sep[...,1]*direction,axis=0)>0), "missing displacement")
    expected = np.empty_like(c)
    z = loop["start_xyz"][:,None,None]
    beta = .65 + .30*np.sin(np.arange(1,31)*(2*np.pi/15))
    for k,weight in enumerate(beta):
        z = (1-weight)*z + weight*c[:,:,:,k]
        expected[:,:,:,k] = z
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
    check(gain.shape==(*p.shape[:3],3) and np.all(gain==0), "linear routes only")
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


def infer(goals, arrays):
    """Construct signed interactions inside each paired seed/trajectory cell."""
    paired = {}
    for prefix, values in (("",goals["real"]), ("sim_",goals["sim"]),
                           ("tracking_",arrays["mean"][...,0]),
                           ("recovery_",arrays["residual"][...,1])):
        axes = draw(values.shape[1])
        table = dict(zip(SOURCES,values.transpose(2,0,1),strict=True))
        delta = {}
        for label,(a,b) in PAIRS.items():
            paired[prefix+label] = compare(table[a],table[b],axes)
            delta[label] = table[a]-table[b]
        for label,(high,low) in INTERACTIONS.items():
            paired[prefix+label] = compare(delta[high],delta[low],axes)
    check(len(paired)==128, "comparison coverage")
    return paired


def summarize(task, goals, arrays):
    n = LOOP[task]
    values = {d: dict(zip(SOURCES, x.mean((0, 1)), strict=True)) for d, x in goals.items()}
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
                paired=infer(goals, arrays))


def science(work):
    work = Path(work).resolve()
    exp = contract(work)
    tasks, manifest = {}, {}
    ledger = hashlib.sha256()
    for task in REAL:
        origins = {}
        refs = {d: reference(task, d, True, origins) for d in ("real", "sim")}
        states = starts(task, origins)
        targets, trials = [], []
        for seed in SEEDS:
            goals, loop = raw(work, task, seed)
            check_origins(task, goals, loop, origins, states)
            check_baselines(task, seed, goals, loop)
            g = {}
            for dom, truth in refs.items():
                g[dom] = np.column_stack([independent(goals[dom+"_"+s].reshape(-1, 2, 3)
                                                       -truth[:, -1]) for s in SOURCES])
            scores = outcomes(task, loop, refs["real"][selection(task)])
            path = work/f"rows_{task}_{seed}.jsonl"
            manifest[path.name] = sha(path)
            ledger.update(audit_rows(path, exp, task, seed, g, scores))
            targets.append(g)
            trials.append(scores)
        tables = {d: np.stack([x[d] for x in targets]) for d in refs}
        arrays = {k: np.stack([x[k] for x in trials]) for k in trials[0]}
        tasks[task] = summarize(task, tables, arrays)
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
          8*sum(LOOP.values())*len(SEEDS), "V2.0 branches.", decisions)


if __name__ == "__main__":
    {"verify": verify, "science": science}[sys.argv[1]](Path(sys.argv[2]))
