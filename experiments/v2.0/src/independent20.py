"""Rebuild V2.0 from the ordered input manifest and raw traces, with NumPy only."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if not __debug__:
    raise RuntimeError("independent replay requires assertions")

RUN = "sim20_interface_01_verify"
OLD = Path(".sim-work/runs/sim19_value_01_verify").resolve()
CACHE = Path(".sim-work/cache/sim20_interface_01").resolve()
SRC = Path("experiments/v2.0")
OLD_INPUT = "c86c52f4d1f1dd46991350a6f627b8b35f1fd01fda2f2b3e5630baa2a04966ef"
SEEDS = tuple(range(261270, 261277))
CASES = [f"p15_{phase}{suffix}" for phase in (0, 120, 240) for suffix in ("", "_wave")]
SOURCES = "d visual A B C D E F A_state A_grid E_state".split()
METHODS = "d_linear d_kine d_adaptive d_fixed".split()+[k+"_linear" for k in SOURCES[2:]]
PRIMARY = ("B_A C_A D_A E_A F_A tracking_B_A tracking_C_A tracking_D_A tracking_E_A "
           "tracking_F_A recovery_F_A A_state A_grid").split()
OFFLINE = {"B_A": ("B", "A"), "C_A": ("C", "A"), "D_A": ("D", "A"),
           "E_A": ("E", "A"), "F_A": ("F", "A"), "A_state": ("A", "A_state"),
           "A_grid": ("A", "A_grid"), "E_state": ("E", "E_state"),
           "E_C": ("E", "C"), "A_old": ("A", "d")}
ROUTES = {"B_A": (5, 4), "C_A": (6, 4), "D_A": (7, 4), "E_A": (8, 4),
          "F_A": (9, 4), "A_state": (4, 10), "A_grid": (4, 11), "E_state": (8, 12),
          "E_C": (8, 6), "d_fixed": (3, 0), "d_adaptive": (2, 0),
          "d_kine": (1, 0), "adaptive_fixed": (2, 3)}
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


def check_shots(summary, roster, cache):
    """Reconcile the 36 real-fit videos separately from the unchanged check roster."""
    assert set(summary) == set(COUNTS)
    video = {r["video"] for r in roster}
    assert len(video) == 927
    for task in COUNTS:
        blocked = {r["episode"] for r in roster if r["task"] == task and r["fold"] == "real_check"}
        path = cache/f"{task}_real_fit.npz"
        info = summary[task]
        assert path.resolve() == path and sha(path.read_bytes()) == info["digest"]
        assert info["n"] == 768 and info["episodes"] == 12
        with np.load(path, allow_pickle=False) as f:
            ids, clips, rows, frames = (f[k].reshape(12, 64) for k in ("episode", "sha256", "rows", "frame"))
            assert np.all(ids == ids[:, :1]) and np.all(clips == clips[:, :1])
            assert len(set(ids[:, 0].tolist())) == len(set(clips[:, 0].tolist())) == 12
            assert not blocked.intersection(ids[:, 0]) and not video.intersection(clips[:, 0])
            video.update(clips[:, 0])
            assert np.all(np.diff(rows.ravel()) > 0) and np.all(frames >= 2)
            assert np.all(np.diff(rows, axis=1) == np.diff(frames, axis=1))
            assert np.all(frames+20 < f["lengths"].reshape(12, 64))
            assert info["empty"] == int(np.count_nonzero(~f["tracks"][:, 2, :, 0].any(axis=1)))
            assert info["unmatched"] == int(np.count_nonzero(np.all(f["links"][:, 1] < 0, axis=1)))
    assert len(video) == 963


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
    return take, truth, origin, sign, initial


def handoff(z, targets):
    """Check observable goal effects without running the policy or reading a label.

    At 0.25 s the nine new methods share feedback for each condition. On the 0.50 s
    knot smoothing has faded, and velocity contributes the same 50 percent
    for both linear paths. Their commands differ by half the goal difference
    divided by the three remaining packets, provided neither path saturated.
    A positive clip count can refer to any update, so exclude those pairs
    from this identity only. They stay in every performance comparison.
    """
    cmd, caps = z["cmd"], z["caps"]
    # Compare only to method A. The four historical D paths have a different initial packet.
    left = cmd[:, 5:, :, 14].reshape(len(cmd), 8, 6, 6)
    right = cmd[:, 4, :, 14].reshape(len(cmd), 1, 6, 6)
    rhs = (targets[:, 1:].astype(float)-targets[:, :1])/6
    mask = (caps[:, 5:] == 0) & (caps[:, 4:5] == 0)
    close((left-right)[mask], np.broadcast_to(rhs[:, :, None], left.shape)[mask], 1e-6)
    return mask.sum((0, 2))


def neutral(cmd, initial):
    """The nine new paths hold their own initial XYZ for the first eight commands."""
    first = cmd[:, 4:, :, :8]
    close(first, np.broadcast_to(initial[:, None, None, None], first.shape), 1e-12)


def control(z, old, take, initial, sign, indices, goal, demo, fixed):
    n = len(take)
    pos, cmd, drive, gain = (z[k] for k in ("pos", "cmd", "drive", "gain"))
    grid = (n, 13, 6)
    assert pos.shape == cmd.shape == drive.shape == (*grid, 30, 2, 3)
    assert gain.shape == (*grid, 3) and np.all((0 <= gain) & (gain <= 1))
    assert np.all(gain[:, 4:] == 0) and np.all(gain[:, 0] == 0) and np.all(gain[:, 1] == 1)
    assert 0 < fixed < 1
    assert np.all(gain[:, 3] == fixed)
    np.testing.assert_array_equal(z["real_rows"], indices[take])
    np.testing.assert_array_equal(z["sign"], sign)
    np.testing.assert_array_equal(z["start_xyz"], initial)
    close(z["d_goal"], goal, 1e-5)
    assert not z["qvel"].any()
    for key in ("baseline_cmd", "baseline_pos", "d_goal", "start_xyz", "sign", "real_rows"):
        np.testing.assert_array_equal(z[key], old[key])
    for key in ("pos", "cmd", "drive", "injection", "qvel", "timer_ms", "ik", "caps", "gain"):
        np.testing.assert_array_equal(z[key][:, :4], old[key][:, :, :6])
    reuse = np.zeros(grid, dtype=bool)
    reuse[:, :4] = True
    np.testing.assert_array_equal(z["reused"], reuse)
    neutral(cmd, initial)
    for lo, hi in ((0, 4), (4, 13)):
        assert np.all(cmd[:, lo:hi, :, :8] == cmd[:, lo:lo+1, :1, :8])
        assert np.all(pos[:, lo:hi, :, :8] == pos[:, lo:lo+1, :, :8])
    assert np.all(pos[:, :, 1::2, :4] == pos[:, :, ::2, :4])
    previous = np.broadcast_to(initial[:, None, None, None], drive[:, :, :, :1].shape)
    previous = np.concatenate((previous, drive[:, :, :, :-1]), axis=3)
    phase = np.repeat(np.arange(3), 2)[:, None]/3.
    beta = .65+.30*np.sin(2*np.pi*(np.arange(1, 31)/15.+phase))
    close(drive, previous+beta[..., None, None]*(cmd-previous), 1e-12)
    injected = np.zeros_like(pos)
    wave = .02*np.sin(np.arange(1, 17)*np.pi/8)
    injected[:, :, 1::2, 4:20, 0, 1] = sign[:, None, None, None]*wave
    injected[:, :, 1::2, 4:20, 1, 1] = -sign[:, None, None, None]*wave
    close(z["injection"], injected, 1e-12)
    ref = mm(pos-demo[take, None, None])
    matched = np.arange(6) & ~1
    gap = mm(pos-pos[:, :, matched])
    drift = mm(cmd[:, :, :, -10:]-cmd[:, :, matched, -10:]).mean(-1)
    return dict(mean=ref.mean(-1), end=ref[..., -1], arrival=gap[..., 7],
                follow=mm(pos-cmd).mean(-1), residual=gap[..., -10:].mean(-1),
                drift=drift, ik=z["ik"], caps=z["caps"], timer=z["timer_ms"], gain=gain)


def comparisons(endpoints, stats, result, totals):
    pairs = {}
    for dom, prefix in (("real", ""), ("sim", "sim_")):
        errors = {k: np.stack([trial[k] for trial in endpoints[dom]]) for k in SOURCES}
        for key, e in errors.items():
            close(e.mean(), result["goals"][dom][key])
        for name, (left, right) in OFFLINE.items():
            pairs[prefix+name] = errors[left], errors[right]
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
    for title, key, cases in (("tracking", "mean", [0, 2, 4]),
                              ("follow", "follow", [1, 3, 5]),
                              ("recovery", "residual", [1, 3, 5]),
                              ("drift", "drift", [1, 3, 5])):
        # Average three phases inside each trajectory before paired sampling.
        avg = matrix[key][..., cases].mean(-1)
        for name, (left, right) in ROUTES.items():
            pairs[title+"_"+name] = avg[..., left], avg[..., right]
    assert len(pairs) == 72 and set(pairs) == set(result["paired"])
    return pairs


def main(work):
    config = read(SRC/"configs/v20.json")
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
    assert sha(old_inputs) == OLD_INPUT and inputs == old_inputs
    roster = list(map(json.loads, inputs.splitlines()))
    assert len(roster) == 19071 and sum(r["loop"] for r in roster) == 44
    check_shots(read(work/"shots.json"), roster, CACHE)
    ledger = (work/"scored.jsonl").read_bytes()
    assert sha(ledger) == science["score_sha256"]
    shards = read(work/"shards.json")["shards"]
    assert len(shards) == 21
    cohort = read(work/"cohort.json")["experiment"]
    assert cohort["run_id"] == RUN and cohort["input_sha256"] == sha(inputs)
    assert len(set(cohort["expected_ids"])) == len(cohort["expected_ids"]) == 73227
    ordered = iter(cohort["expected_ids"])
    joined = hashlib.sha256()
    totals = Counter()
    maximum = 0.
    checked = np.zeros(8, dtype=np.int64)
    verdict = dict.fromkeys(PRIMARY, True)
    for task, (n, n_sim, _, _, count) in COUNTS.items():
        result = science["tasks"][task]
        assert (result["real_n"], result["sim_n"], result["loop_n"]) == (n, n_sim, count)
        take, truth, origin, sign, initial = origins(task, roster)
        endpoints = {"real": [], "sim": []}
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
                for dom in endpoints:
                    key = dom+"_"
                    np.testing.assert_array_equal(g[key+"rows"], origin[dom])
                    for name in ("rows", *SOURCES[:2]):
                        np.testing.assert_array_equal(g[key+name], old[key+name])
                    assert all(g[key+k].shape == (len(origin[dom]), 6) for k in SOURCES)
                    errors = {k: mm(g[key+k].reshape(-1, 2, 3)-truth[dom][:, -1]) for k in SOURCES}
                    endpoints[dom].append(errors)
                    for i in range(len(origin[dom])):
                        for name in SOURCES:
                            score(f"{tag}_goal_{dom}_{i:03d}_{name}", errors[name][i], "offline")
                goal = g["real_d"][take]
                targets = np.stack([g["real_"+k][take] for k in SOURCES[2:]], axis=1)
            fit = read(work/f"train_{tag}.json")
            assert fit["fixed"] == read(OLD/f"train_{tag}.json")["fixed"]
            with np.load(work/f"loop_{tag}.npz", allow_pickle=False) as z, \
                    np.load(OLD/f"loop_{tag}.npz", allow_pickle=False) as old:
                stats.append(control(z, old, take, initial, sign, origin["real"],
                                     goal, truth["real"], fit["fixed"]))
                checked += handoff(z, targets)
                totals["reused"] += int(z["reused"].sum())
                for i, trial in zip(take, stats[-1]["mean"], strict=True):
                    for a, name in enumerate(METHODS):
                        for b, case in enumerate(CASES):
                            score(f"{tag}_loop_{i:03d}_{name}_{case}", trial[a, b], "loop")
            assert next(rows, None) is None
        pairs = comparisons(endpoints, stats, result, totals)
        for key, (x, y) in pairs.items():
            high = interval(x, y, result["paired"][key])
            totals["pairs"] += 1
            if key in PRIMARY:
                close(high, science["statistics"][key][task])
                verdict[key] &= bool(high < 0)
        print(task, len(pairs), "contrasts, 78 cells")
    assert next(ordered, None) is None and joined.hexdigest() == science["score_sha256"]
    assert verdict == science["decisions"]
    expected = dict(offline=49203, loop=24024, reused=7392, pairs=216, cells=234, gain_count=72072)
    assert totals == expected, totals
    print("Independent replay PASS", dict(totals), "max ledger error (mm)", maximum)
    print("Uncapped linear target checks vs A", dict(zip(SOURCES[3:], checked.tolist())),
          "out of", 44*7*6, "each. Saturated branches retained in all scores.")
    print("Primary decisions", verdict)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
