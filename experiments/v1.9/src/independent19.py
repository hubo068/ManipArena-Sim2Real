"""Rebuild V1.9 from the ordered input manifest and raw traces, with NumPy only."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if not __debug__:
    raise RuntimeError("independent replay requires assertions")

RUN = "sim19_value_01_verify"
OLD = Path(".sim-work/runs/sim18_semantic_01_verify").resolve()
SRC = Path("experiments/v1.9")
OLD_INPUT = "f849c335152102a23222f9d99edbb1f021a7077d4e79082c09c70b0762061ffc"
SEEDS = tuple(range(261270, 261277))
PERIODS = (15, 10, 30)
CASES = [f"p{period}_{phase}{suffix}" for period in PERIODS
         for phase in (0, 120, 240) for suffix in ("", "_wave")]
METHODS = ["linear_goal", "kine", "adaptive", "fixed"]
SOURCES = "d visual quarter calibrated state signal static motion full sign".split()
PRIMARY = ("full_d full_calibrated full_static full_motion full_sign "
           "tracking_fixed recovery_fixed recovery fixed_kine").split()
COUNTS = {"blocks": (72, 99, 32, 18, 11), "fruit": (129, 100, 56, 31, 18),
          "buttons": (107, 132, 47, 26, 15)}


def read(path):
    return json.loads(path.read_bytes())


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def close(x, y, eps=1e-8):
    assert np.isfinite(x).all() and np.isfinite(y).all()
    np.testing.assert_allclose(x, y, atol=eps, rtol=0)


def mm(x):
    assert x.shape[-2:] == (2, 3)
    return 1000*np.sqrt(np.max(np.sum(x*x, axis=-1), axis=-1))


def middle(n, m):
    return np.floor((np.arange(m)+.5)*n/m).astype("i8")


def interval(x, y, ref):
    """Independent direct bootstrap with paired draws along both axes."""
    assert x.shape == y.shape and x.ndim == 2 and x.shape[0] == 7
    n = x.shape[1]
    d = x-y
    a, b = np.random.SeedSequence(261285).spawn(2)
    i = np.random.default_rng(a).integers(7, size=(4000, 7))
    j = np.random.default_rng(b).integers(n, size=(4000, n))
    draws = np.concatenate([d[s[:, :, None], t[:, None, :]].mean((1, 2))
                            for s, t in zip(np.split(i, 40), np.split(j, 40), strict=True)])
    limits = np.percentile(draws, [2.5, 97.5])
    close(limits, ref["ci"])
    close([x.mean(), y.mean(), d.mean()], [ref[k] for k in ("a", "b", "diff")])
    by_seed = d.mean(1)
    close(by_seed, ref["seeds"])
    omitted = (by_seed.sum()-by_seed)/6
    close([omitted.min(), omitted.max()], ref["loo"])
    traj = d.mean(0)
    close(np.percentile(traj[j].mean(1), [2.5, 97.5]), ref["episode_ci"])
    close([traj.min(), traj.max(), traj[0]], [ref[k] for k in ("best", "worst", "first")])
    return limits[1]


def decision(q, d, v, name, ref):
    take = v > 0
    win, lose = q < d, q > d
    assert v.shape == d.shape == q.shape and np.isfinite(v).all()
    counts = ("n", "accepted", "good", "bad", "good_accepted", "bad_accepted")
    assert [v.size, take.sum(), win.sum(), lose.sum(), (take & win).sum(),
            (take & lose).sum()] == [ref[k] for k in counts]
    auc = []
    for scores, good in zip(v, win, strict=True):
        gap = scores[good, None]-scores[~good][None, :]
        assert gap.size
        auc.append(((gap > 0)+.5*(gap == 0)).mean())
    close(np.mean(auc), ref["auc"])
    close(v.mean(), ref["forecast"])
    gain = d-q
    achieved = gain*take
    oracle = gain.clip(min=0)
    close([(oracle-achieved).mean(), achieved.mean(), oracle.mean(), np.abs(gain).mean(),
           (gain*(take & win)).mean(), (-gain*(take & lose)).mean()],
          [ref[k] for k in ("regret", "realized", "oracle", "zero_mae", "benefit", "harm")])
    if name == "sign":
        assert ref["mae"] is None
    else:
        close(np.abs(v-(d-q)).mean(), ref["mae"])


def origins(task, roster):
    n, n_sim, n17, n18, count = COUNTS[task]
    sub = middle(n18, count)
    take = middle(n, n17)[middle(n17, n18)][sub]
    truth, origin = {}, {}
    for dom, tag, size in (("real", "real_check", n), ("sim", "new_check", n_sim)):
        part = [r for r in roster if r["task"] == task and r["fold"] == tag]
        # Both check caches contain only the authorized internal population.
        with np.load(f"v05/cache/{task}_{tag}.npz", allow_pickle=False) as f:
            length = f["sizes"]
            assert len(length) == size and np.all(length > 20)
            ix = np.r_[0, np.cumsum(length[:-1])]+np.random.default_rng(261279).integers(length-20)
            assert np.all(ix+20 < length.cumsum())
            state = f["x"][ix[:, None]+np.arange(21)][..., [0, 1, 2, 7, 8, 9]].astype("d")
        np.testing.assert_array_equal(ix, [r["row"] for r in part])
        if dom == "real":
            np.testing.assert_array_equal(take, np.flatnonzero([r["loop"] for r in part]))
            sign = np.random.default_rng([261280, n]).choice([-1, 1], n)[take]
            np.testing.assert_array_equal(sign, np.array([r["sign"] for r in part])[take])
            initial = state[take, 0].reshape(count, 2, 3)
        origin[dom] = ix
        # 20 Hz reference at 30 Hz samples, including exactly the 1 s endpoint.
        step, frac = np.divmod(2*np.arange(1, 31), 3)
        truth[dom] = (state[:, step]+(state[:, np.minimum(step+1, 20)]-state[:, step])*
                      (frac/3.)[None, :, None]).reshape(-1, 30, 2, 3)
    return sub, take, truth, origin, sign, initial


def control(z, old, sub, take, initial, sign, indices, goal, demo, fixed):
    n = len(take)
    pos, cmd, drive, gain = (z[k] for k in ("pos", "cmd", "drive", "gain"))
    grid = (n, 4, 18)
    assert pos.shape == cmd.shape == drive.shape == (*grid, 30, 2, 3)
    assert gain.shape == (*grid, 3) and np.all((0 <= gain) & (gain <= 1))
    assert np.all(gain[:, 0] == 0) and np.all(gain[:, 1] == 1)
    assert 0 < fixed < 1
    assert np.all(gain[:, 3] == fixed)
    np.testing.assert_array_equal(z["real_rows"], indices[take])
    np.testing.assert_array_equal(z["sign"], sign)
    np.testing.assert_array_equal(z["start_xyz"], initial)
    close(z["d_goal"], goal[take], 1e-5)
    assert not z["qvel"].any()
    for key in ("baseline_cmd", "baseline_pos"):
        np.testing.assert_array_equal(z[key], old[key])
    for key in ("pos", "cmd", "drive", "injection", "qvel", "timer_ms", "ik", "caps", "gain"):
        np.testing.assert_array_equal(z[key][:, :3, :6], old[key][sub, :3, :6])
    reuse = np.zeros(grid, dtype=bool)
    reuse[:, :3, :6] = True
    np.testing.assert_array_equal(z["reused"], reuse)
    assert np.all(cmd[:, :, :, :8] == cmd[:, :1, :1, :8])
    assert np.all(pos[:, :, :, :8] == pos[:, :1, :, :8])
    assert np.all(pos[:, :, 1::2, :4] == pos[:, :, ::2, :4])
    previous = np.broadcast_to(initial[:, None, None, None], drive[:, :, :, :1].shape)
    previous = np.concatenate((previous, drive[:, :, :, :-1]), axis=3)
    phase = np.tile(np.repeat(np.arange(3), 2), 3)[:, None]/3.
    period = np.repeat(PERIODS, 6)[:, None]
    beta = .65+.30*np.sin(2*np.pi*(np.arange(1, 31)/period+phase))
    close(drive, previous+beta[..., None, None]*(cmd-previous), 1e-12)
    injected = np.zeros_like(pos)
    wave = .02*np.sin(np.arange(1, 17)*np.pi/8)
    injected[:, :, 1::2, 4:20, 0, 1] = sign[:, None, None, None]*wave
    injected[:, :, 1::2, 4:20, 1, 1] = -sign[:, None, None, None]*wave
    close(z["injection"], injected, 1e-12)
    ref = mm(pos-demo[take, None, None])
    matched = np.arange(18) & ~1
    gap = mm(pos-pos[:, :, matched])
    drift = mm(cmd[:, :, :, -10:]-cmd[:, :, matched, -10:]).mean(-1)
    return dict(mean=ref.mean(-1), end=ref[..., -1], arrival=gap[..., 7],
                follow=mm(pos-cmd).mean(-1), residual=gap[..., -10:].mean(-1),
                drift=drift, ik=z["ik"], caps=z["caps"], timer=z["timer_ms"], gain=gain)


def comparisons(endpoints, forecasts, stats, result, totals):
    pairs = {}
    for dom, prefix in (("real", ""), ("sim", "sim_")):
        errors = {k: np.stack([trial[k] for trial in endpoints[dom]]) for k in SOURCES}
        for key, e in errors.items():
            close(e.mean(), result["goals"][dom][key])
        for name in SOURCES[4:]:
            v = np.stack([trial[name] for trial in forecasts[dom]])
            decision(errors["quarter"], errors["d"], v, name, result["gate"][dom][name])
            totals["decisions"] += v.size
        for key in ("full_d full_calibrated full_state full_signal full_static full_motion "
                    "full_sign static_signal motion_signal quarter_d").split():
            left, right = key.split("_")
            pairs[prefix+key] = errors[left], errors[right]
    matrix = {k: np.stack([v[k] for v in stats]) for k in stats[0]}
    totals["gain_count"] += matrix["gain"].size
    for i, method in enumerate(METHODS):
        for j, case in enumerate(CASES):
            cell = result["sets"][method][case]
            trial = {k: v[:, :, i, j] for k, v in matrix.items()}
            assert cell["count"] == trial["mean"].size
            for key in ("mean", "end", "arrival", "follow", "residual", "drift", "gain"):
                close(cell[key], trial[key].mean())
            for key in ("caps", "ik"):
                assert cell[key] == trial[key].sum()
            close(np.percentile(trial["timer"], 95), cell["p95_ms"])
            close(np.percentile(trial["mean"].mean(0), 95), cell["p95"])
            totals["cells"] += 1
    for key, title, parity in (("mean", "tracking", 0), ("residual", "recovery", 1),
                               ("drift", "drift", 1)):
        data = matrix[key][..., parity::2]
        pooled = data.mean(-1)
        for index, suffix in ((0, ""), (1, "_kine"), (3, "_fixed")):
            pairs[title+suffix] = pooled[..., 2], pooled[..., index]
            if key != "drift":
                for j, ticks in enumerate(PERIODS):
                    per = data[..., 3*j:3*j+3].mean(-1)
                    pairs[title+str(ticks)+suffix] = per[..., 2], per[..., index]
        if key == "residual":
            pairs["fixed_linear"] = pooled[..., 3], pooled[..., 0]
            pairs["fixed_kine"] = pooled[..., 3], pooled[..., 1]
    assert len(pairs) == 49 and set(pairs) == set(result["paired"])
    return pairs


def main(work):
    config = read(SRC/"configs/v19.json")
    science = read(work/"science.json")
    training = read(work/"training.json")
    workflow = read(SRC/"workflow.json")
    assert workflow["run_id"] == RUN and workflow["hypotheses"] == PRIMARY
    assert config["controllers"] == METHODS and config["cases"] == CASES and config["sources"] == SOURCES
    assert (training["heads"], training["steps"]) == (126, 100800)
    assert science["seeds"] == list(SEEDS)
    assert (science["bootstrap_seed"], science["bootstrap"]) == (261285, 4000)
    inputs = (work/"input.jsonl").read_bytes()
    old_inputs = (OLD/"input.jsonl").read_bytes()
    assert sha(old_inputs) == OLD_INPUT == config["input18"]
    roster = list(map(json.loads, inputs.splitlines()))
    assert len(roster) == 19071 and sum(r["loop"] for r in roster) == 44
    for a, b in zip(roster, map(json.loads, old_inputs.splitlines()), strict=True):
        assert dict(a, loop=b["loop"]) == b and (b["loop"] or not a["loop"])
    ledger = (work/"scored.jsonl").read_bytes()
    assert sha(ledger) == science["score_sha256"]
    shards = read(work/"shards.json")["shards"]
    assert len(shards) == 21
    cohort = read(work/"cohort.json")["experiment"]
    assert cohort["run_id"] == RUN and cohort["input_sha256"] == sha(inputs)
    assert len(set(cohort["expected_ids"])) == len(cohort["expected_ids"]) == 66906
    ordered = iter(cohort["expected_ids"])
    joined = hashlib.sha256()
    totals = Counter()
    maximum = 0.
    verdict = dict.fromkeys(PRIMARY, True)
    for task, (n, n_sim, _, _, count) in COUNTS.items():
        result = science["tasks"][task]
        assert (result["real_n"], result["sim_n"], result["loop_n"]) == (n, n_sim, count)
        sub, take, truth, origin, sign, initial = origins(task, roster)
        forecasts = {d: [] for d in ("real", "sim")}
        endpoints = {d: [] for d in forecasts}
        stats = []
        for seed in SEEDS:
            tag = f"{task}_{seed}"
            piece = work/f"rows_{tag}.jsonl"
            payload = piece.read_bytes()
            assert sha(payload) == shards[piece.name]
            joined.update(payload)
            rows = map(json.loads, payload.splitlines())

            def score(key, value, kind):
                nonlocal maximum
                row = next(rows)
                assert row["id"] == key == next(ordered), (key, row["id"])
                assert row["status"] == "ok" and row["run_id"] == RUN
                assert row["input_sha256"] == cohort["input_sha256"] and 0 <= row["score"] <= 10000
                maximum = max(maximum, abs(row["score"]-float(value)))
                assert np.isfinite(value) and maximum < 1e-8, (key, row["score"], value)
                totals[kind] += 1

            with np.load(work/f"goals_{tag}.npz", allow_pickle=False) as g, \
                    np.load(OLD/f"goals_{tag}.npz", allow_pickle=False) as old:
                for dom in forecasts:
                    key = dom+"_"
                    np.testing.assert_array_equal(g[key+"rows"], origin[dom])
                    for name in ("rows", "cal", *SOURCES[:4]):
                        np.testing.assert_array_equal(g[key+name], old[key+name])
                    d, v, q = (g[key+k] for k in ("d", "visual", "quarter"))
                    close(q, (3*d+v)/4, 1e-13)
                    np.testing.assert_array_equal(g[key+"calibrated"], np.where(g[key+"cal"][:, None] >= .6, q, d))
                    values = {k: g[key+k+"_value"] for k in SOURCES[4:]}
                    for name, pred in values.items():
                        assert pred.shape == origin[dom].shape
                        np.testing.assert_array_equal(g[key+name], np.where(pred[:, None] > 0, q, d))
                    forecasts[dom].append(values)
                    errors = {k: mm(g[key+k].reshape(-1, 2, 3)-truth[dom][:, -1]) for k in SOURCES}
                    endpoints[dom].append(errors)
                    for i in range(len(d)):
                        for name in SOURCES:
                            score(f"{tag}_goal_{dom}_{i:03d}_{name}", errors[name][i], "offline")
                goal = g["real_d"]
            fit = read(work/f"train_{tag}.json")
            assert (fit["task"], fit["seed"]) == (task, seed)
            close((fit["clean"]+fit["perturbed"])/2, fit["fixed"], 2e-7)
            with np.load(work/f"loop_{tag}.npz", allow_pickle=False) as z, \
                    np.load(OLD/f"loop_{tag}.npz", allow_pickle=False) as old:
                stats.append(control(z, old, sub, take, initial, sign, origin["real"],
                                     goal, truth["real"], fit["fixed"]))
                totals["reused"] += int(z["reused"].sum())
                for i, trial in zip(take, stats[-1]["mean"], strict=True):
                    for a, name in enumerate(METHODS):
                        for b, case in enumerate(CASES):
                            score(f"{tag}_loop_{i:03d}_{name}_{case}", trial[a, b], "loop")
            assert next(rows, None) is None
        pairs = comparisons(endpoints, forecasts, stats, result, totals)
        for key, (x, y) in pairs.items():
            high = interval(x, y, result["paired"][key])
            totals["pairs"] += 1
            if key in PRIMARY:
                close(high, science["statistics"][key][task])
                verdict[key] &= bool(high < 0)
        print(task, "49 contrasts, 72 cells; adaptive minus fixed recovery (mm), periods", PERIODS,
              [round(float(np.subtract(*pairs[f"recovery{k}_fixed"]).mean()), 5) for k in PERIODS])
    assert next(ordered, None) is None and joined.hexdigest() == science["score_sha256"]
    assert verdict == science["decisions"]
    expected = dict(offline=44730, loop=22176, reused=5544, pairs=147, cells=216,
                    gain_count=66528, decisions=26838)
    assert totals == expected, totals
    print("Independent replay PASS", dict(totals), "max ledger error (mm)", maximum)
    print("Primary decisions", verdict)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
