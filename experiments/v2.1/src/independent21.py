"""Rebuild V2.1 from the ordered input manifest and raw traces, with NumPy only."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if not __debug__:
    raise RuntimeError("independent replay requires assertions")

RUN = "sim21_scale_01"
OLD = Path(".sim-work/runs/sim20_interface_01_verify").resolve()
CACHE = Path(".sim-work/cache/sim21_scale_01").resolve()
ARCHIVED = Path(".sim-work/cache/sim20_interface_01").resolve()
SRC = Path("experiments/v2.1")
OLD_INPUT = "c86c52f4d1f1dd46991350a6f627b8b35f1fd01fda2f2b3e5630baa2a04966ef"
SEEDS = tuple(range(261270, 261277))
CASES = ["p15_0","p15_0_wave"]
SOURCES = ("R6 A6 C6 E6 R12 A12 C12 E12 R24 A24 C24 E24 "
           "R48 A48 C48 E48 oldA oldB oldC oldE").split()
PRIMARY = ("C6_A6 E6_A6 C6_R6 E6_R6 C12_A12 E12_A12 C12_R12 E12_R12 "
           "C24_A24 E24_A24 C24_R24 E24_R24 C48_A48 E48_A48 C48_R48 E48_R48 A48_A6").split()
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
    """Verify nested supports, matching original observations and clock margins."""
    assert set(summary) == set(COUNTS)
    video = {r["video"] for r in roster}
    assert len(video) == 927
    historical = read(OLD/"shots.json")
    for task in COUNTS:
        blocked = {r["episode"] for r in roster if r["task"] == task and r["fold"] == "real_check"}
        path = cache/f"{task}_real_fit.npz"
        original = ARCHIVED/path.name
        info = summary[task]
        assert path.resolve() == path and sha(path.read_bytes()) == info["digest"]
        assert original.resolve() == original and sha(original.read_bytes()) == historical[task]["digest"]
        assert info["n"] == 3072 and info["episodes"] == 48
        with np.load(path, allow_pickle=False) as f, np.load(original, allow_pickle=False) as previous:
            for key in ("rows","episode","frame","sha256","tracks","links","baseline"):
                np.testing.assert_array_equal(f[key][:768],previous[key])
            ids, clips, rows, frames = (f[k].reshape(48,64) for k in ("episode","sha256","rows","frame"))
            assert np.all(ids==ids[:, :1]) and np.all(clips==clips[:, :1])
            assert len(set(ids[:,0].tolist())) == len(set(clips[:,0].tolist())) == 48
            assert not blocked.intersection(ids[:,0]) and not video.intersection(clips[:,0])
            video.update(clips[:,0])
            assert np.all(np.diff(rows,axis=1)>0) and np.all(frames>=2)
            assert np.all(np.diff(rows,axis=1)==np.diff(frames,axis=1))
            assert np.all(frames+20 < f["lengths"].reshape(48,64))
            assert len(np.unique(rows)) == 3072
            with np.load(f"v05/cache/{task}_real_fit.npz",allow_pickle=False) as z:
                sizes = z["sizes"]
                selection = middle(len(sizes),12)
                for count in (12,24):
                    extra = [i for i in range(len(sizes)) if i not in selection]
                    selection = np.r_[selection,np.asarray(extra)[middle(len(extra),count)]]
                offsets = np.r_[0,sizes.cumsum()[:-1]][selection,None]
                local = np.stack([middle(int(sizes[i])-20,64) for i in selection])
                np.testing.assert_array_equal(frames,local+2)
                np.testing.assert_array_equal(rows,offsets+local)
    assert len(video)==1071


def training(models):
    """Reconcile the intermediate pure-real snapshot without billing it twice."""
    assert set(models)==set(SOURCES[:16])
    charged = 0
    for name,rec in models.items():
        real = 102400 if name.startswith("A") else 51200
        sim = 51200 if name[0] in "CE" else 0
        assert rec["presentations"]=={"real":real,"sim":sim}
        assert rec["episodes"]=={"real":int(name[1:]),"sim":12 if sim else 0}
        assert rec["samples"]==real+sim==rec["steps"]*256
        if not name.startswith("R"):
            charged += rec["steps"]
    assert charged==4800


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
    """Reproduce the 0.50 s knot, including every arm at the 50 mm cap.

    At 0.25 s all routes see identical live XYZ. The neutral first packet holds.
    The next knot halfway blends the clipped proposal and five times the
    current 50 ms displacement. The previous recorded sample is at 0.20 s.
    Reconstruct the absolute position allowing for float32 feedback, then
    check the common-history-free command differences at higher precision.
    """
    cmd, pos, measured = (z[k] for k in ("cmd","pos","first_xyz"))
    assert targets.shape==(len(cmd),20,6) and measured.shape==(len(cmd),2,2,3)
    live = measured[:,None]
    to_goal = targets.reshape(len(cmd),20,1,2,3).astype(float)-live
    norm = np.sqrt(np.sum(to_goal**2,axis=-1,keepdims=True))
    step = to_goal/np.maximum(3.,norm/.05)
    knot = cmd[:,:,:,14]
    close(knot, live+.5*step+2.5*(live-pos[:,:,:,5]),1.e-6)
    close(knot-knot[:,:1],.5*(step-step[:,:1]),1.e-10)
    clipped = (norm[...,0].max(axis=3)/3 > .049999)
    assert np.all(z["caps"]>=clipped.astype(int))
    return int(clipped.sum())


def control(z, old, take, initial, sign, indices, demo):
    n = len(take)
    pos, cmd, drive, gain = (z[k] for k in ("pos","cmd","drive","gain"))
    grid = (n,20,2)
    assert pos.shape == cmd.shape == drive.shape == (*grid,30,2,3)
    assert gain.shape==(*grid,3) and not gain.any()
    np.testing.assert_array_equal(z["real_rows"],indices[take])
    np.testing.assert_array_equal(z["sign"],sign)
    np.testing.assert_array_equal(z["start_xyz"],initial)
    assert not z["qvel"].any()
    for key in ("pos","cmd"):
        np.testing.assert_array_equal(z["baseline_"+key],old[key][0,4,:2])
    for key in ("d_goal","start_xyz","sign","real_rows"):
        np.testing.assert_array_equal(z[key],old[key])
    for key in ("pos","cmd","drive","injection","qvel","timer_ms","ik","caps","gain"):
        np.testing.assert_array_equal(z[key][:,16:],old[key][:,[4,5,6,8],:2])
    reuse = np.zeros(grid,dtype=bool)
    reuse[:,16:] = True
    np.testing.assert_array_equal(z["reused"],reuse)
    first = cmd[:,:,:,:8]
    close(first,np.broadcast_to(initial[:,None,None,None],first.shape),1e-12)
    assert np.all(pos[:,:,:,:8]==pos[:,:1,:,:8]) and np.all(pos[:,:,1,:4]==pos[:,:,0,:4])
    previous = np.broadcast_to(initial[:,None,None,None],drive[:,:,:,:1].shape)
    previous = np.concatenate((previous,drive[:,:,:,:-1]),axis=3)
    beta = .65+.30*np.sin(2*np.pi*np.arange(1,31)/15.)
    close(drive,previous+beta[:,None,None]*(cmd-previous),1e-12)
    injected = np.zeros_like(pos)
    wave = .02*np.sin(np.arange(1,17)*np.pi/8)
    injected[:,:,1,4:20,0,1] = sign[:,None,None]*wave
    injected[:,:,1,4:20,1,1] = -sign[:,None,None]*wave
    close(z["injection"],injected,1e-12)
    ref = mm(pos-demo[take,None,None])
    gap = mm(pos-pos[:,:,:1])
    drift = mm(cmd[:,:,:,-10:]-cmd[:,:,:1,-10:]).mean(-1)
    return dict(mean=ref.mean(-1),end=ref[..., -1],arrival=gap[...,7],
                follow=mm(pos-cmd).mean(-1),residual=gap[..., -10:].mean(-1),
                drift=drift,ik=z["ik"],caps=z["caps"],timer=z["timer_ms"],gain=gain)


def contrasts(prefix, y):
    """Derive comparisons from branch order; 48-minus-6 on paired changes."""
    pairs = {}
    for i in range(0,16,4):
        for j,k in ((1,0),(2,1),(2,0),(3,1),(3,0),(3,2)):
            pairs[prefix+SOURCES[i+j]+"_"+SOURCES[i+k]] = y[i+j],y[i+k]
    for i,j in ((5,1),(9,5),(13,9),(13,1)):
        pairs[prefix+SOURCES[i]+"_"+SOURCES[j]] = y[i],y[j]
    for j in (2,3):
        for k in (0,1):
            key = prefix+SOURCES[j][0]+"_"+SOURCES[k][0]+"_scale"
            pairs[key] = y[j+12]-y[k+12], y[j]-y[k]
    assert len(pairs)==32
    return pairs


def comparisons(endpoints, stats, result, totals):
    pairs = {}
    for dom,prefix in (("real",""),("sim","sim_")):
        errors = [np.stack([trial[k] for trial in endpoints[dom]]) for k in SOURCES]
        for key,e in zip(SOURCES,errors,strict=True):
            close(e.mean(),result["goals"][dom][key])
        pairs.update(contrasts(prefix,errors))
    matrix = {k: np.stack([v[k] for v in stats]) for k in stats[0]}
    totals["gain_count"] += matrix["gain"].size
    for i, method in enumerate(SOURCES):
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
    for label,key,j in (("tracking_","mean",0),("recovery_","residual",1)):
        pairs.update(contrasts(label,matrix[key][...,j].transpose(2,0,1)))
    assert len(pairs)==128 and set(result["paired"])==set(pairs)
    return pairs


def main(work):
    config = read(SRC/"configs/v21.json")
    science = read(work/"science.json")
    info = read(work/"training.json")
    workflow = read(SRC/"workflow.json")
    assert workflow["run_id"] == RUN and workflow["hypotheses"] == PRIMARY
    assert config["controllers"] == SOURCES and config["cases"] == CASES and config["sources"] == SOURCES
    assert (info["heads"],info["snapshots"],info["steps"]) == (252,84,100800)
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
    assert len(set(cohort["expected_ids"])) == len(cohort["expected_ids"]) == 101780
    ordered = iter(cohort["expected_ids"])
    joined = hashlib.sha256()
    totals = Counter()
    maximum = 0.
    clipped = 0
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
                    np.testing.assert_array_equal(g[key+"rows"],old[key+"rows"])
                    for name in SOURCES[-4:]:
                        np.testing.assert_array_equal(g[key+name],old[key+name[3:]])
                    assert all(g[key+k].shape == (len(origin[dom]), 6) for k in SOURCES)
                    errors = {k: mm(g[key+k].reshape(-1, 2, 3)-truth[dom][:, -1]) for k in SOURCES}
                    endpoints[dom].append(errors)
                    for i in range(len(origin[dom])):
                        for name in SOURCES:
                            score(f"{tag}_goal_{dom}_{i:03d}_{name}", errors[name][i], "offline")
                targets = np.stack([g["real_"+k][take] for k in SOURCES], axis=1)
            fit = read(work/f"train_{tag}.json")
            training(fit["models"])
            with np.load(work/f"loop_{tag}.npz", allow_pickle=False) as z, \
                    np.load(OLD/f"loop_{tag}.npz", allow_pickle=False) as old:
                stats.append(control(z, old, take, initial, sign, origin["real"],
                                     truth["real"]))
                clipped += handoff(z, targets)
                totals["reused"] += int(z["reused"].sum())
                for i, trial in zip(take, stats[-1]["mean"], strict=True):
                    for a, name in enumerate(SOURCES):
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
        print(task, len(pairs), "contrasts, 40 cells")
    assert next(ordered, None) is None and joined.hexdigest() == science["score_sha256"]
    assert verdict == science["decisions"]
    expected = dict(offline=89460, loop=12320, reused=2464, pairs=384, cells=120, gain_count=36960)
    assert totals == expected, totals
    print("Independent replay PASS", dict(totals), "max ledger error (mm)", maximum)
    print("Replayed 12320 first target handoffs; at limit:", clipped)
    print("Primary decisions", verdict)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
