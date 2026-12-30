"""Sim V1.0 independent replay in a read-only checkout, after the original verifier.

Usage: python -B science10.py SNAPSHOT PROJECT
Only the two reference manifests, simulation metadata, pinned upstream cache
and execution artifacts are read. No hardware API or model training is needed.
"""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np


RELEASE = "2bbd124d4554bccbf12a2ec115176cca09612c55"
FOLDERS = dict(blocks="put_blocks_to_color", fruit="pick_fruits_into_basket",
               buttons="press_button_in_order")
XYZ = [0, 1, 2, 7, 8, 9]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def close(a, b, reason, tol=1e-9):
    check(np.shape(a) == np.shape(b) and np.all(np.isfinite(a)) and
          np.allclose(a, b, atol=tol, rtol=0), reason)


def verified(path, expected):
    check(path.resolve() == path, "unexpected linked input")
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == expected, "digest "+path.name)
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def split_ids(groups):
    check(set(groups) == {"train", "val", "test"} and
          [len(groups[k]) for k in ("train", "val", "test")] == [361, 45, 45] and
          sorted(sum(groups.values(), [])) == list(range(451)), "overlap or incomplete split")
    return groups["train"]


def sim_rows(project, index, task, filename):
    # Verify only allowlisted metadata against the Git object ID in the pinned release.
    key = FOLDERS[task]
    name = f"sim/{key}/meta/{filename}.jsonl"
    [(n, oid)] = [(n, oid) for k, n, oid in index["tasks"][key] if k == name]
    p = project/"v02/raw"/RELEASE/name
    check(p.resolve() == p, "linked metadata")
    b = p.read_bytes()
    ptr = (f"version https://git-lfs.github.com/spec/v1\noid sha256:{hashlib.sha256(b).hexdigest()}"
           f"\nsize {n}\n").encode()
    check(len(b) == n and any(hashlib.sha1(f"blob {len(x)}\0".encode()+x).hexdigest() == oid
                              for x in (b, ptr)), "simulation metadata")
    return [json.loads(line) for line in b.splitlines()]


def population(project, info):
    """Rebuild the whole-episode V0.3 split without opening demonstration tables."""
    index = read(verified(project/"v02/data/official_index.json",
                          "a7696777a5f926928e97a839f35bae5aec0f614f2f01afc5037e29ff47c08569"))
    config = read(verified(project/"v03/configs/v03.json",
                           "385cf91f272183e2abea14d7c1723f0ad84e471de9163bf3eb5620c5b8b75380"))
    scope = read(verified(project/"v05/data/scope.json",
                          "97cb8aa170cd86358c82a1e45a1351f8e6c5fcdfda1d26108fc1e91ee0284cae"))
    check(scope["sim"] == index["sha"] == RELEASE and
          scope["references"] == info["references"], "upstream release")
    path = os.path.expandvars(read(project/"configs/v01.json")["main"])
    refs = Path(path).expanduser().resolve()/"artifacts/v01"
    split, norm = [read(verified(refs/(k+".json"), info["references"][k]))
                   for k in ("split", "norm")]
    check(split["task"] == FOLDERS["blocks"], "wrong split task")
    train = split_ids(split["partitions"])
    cells = defaultdict(list)
    sizes = {}
    for j, t in enumerate(FOLDERS):
        ids = train if t == "blocks" else range(config["counts"]["real"][j])
        cells[t, "real", "all", 0].extend(ids)
        labels = {r["task"]: r["task_index"] for r in sim_rows(project, index, t, "tasks")}
        episodes = sim_rows(project, index, t, "episodes")
        check(sorted(r["episode_index"] for r in episodes) == list(range(config["counts"]["new"][j])),
              "simulation membership")
        for row in episodes:
            i = row["episode_index"]
            [label] = row["tasks"]
            seg = "early" if i < config["cut"][t] else "late"
            cells[t, "new", seg, labels[label]].append(i)
            sizes[t, i] = row["length"]-22
    tag, windows = [], defaultdict(list)
    for (t, d, _, _), ids in sorted(cells.items()):
        ranks = sorted(ids, key=lambda i: hashlib.sha256(f"{config['seed']}/{t}/{d}/{i}".encode()).digest())
        for rank, i in enumerate(ranks, 1):
            fold = "check" if rank % config["check_every"] == 0 else "fit"
            tag.append((t, d, i, fold))
            windows[f"{t}_{d}_{fold}"].append(sizes.get((t, i)) if d == "new" else None)
    signature = hashlib.sha256(json.dumps(tag).encode()).hexdigest()
    check(len(tag) == len({v[:3] for v in tag}) == 3206 and
          signature == scope["partition_sha256"] == info["partition"], "whole trajectory assignment")
    check(windows.keys() == scope["counts"].keys() == info["sets"].keys(), "subset inventory")
    for name, counts in windows.items():
        n, frames = scope["counts"][name]
        tags = info["sets"][name]
        check(len(counts) == tags["episodes"] == n and
              frames-22*n == tags["windows"], "episode or window count")
    return windows, norm["state"]


def check_scales(z, block_reference):
    # All values except the original 14 block channels come from simulation fit.
    floor = np.array([.001]*3+[.002]*3+[.05])
    absolute = np.tile(floor, 2)
    limits = np.r_[absolute, np.full(12, .01), absolute, np.full(12, .002)]
    for key, a, bound in (("x", z["x"], limits), ("y", z["y"], np.tile(absolute, 4)),
                          ("r", z["x"][:, [6, 13]]-z["start"], .05)):
        mean = np.mean(a, axis=0, dtype=np.float64)
        std = np.maximum(np.std(a, axis=0, dtype=np.float64), bound)
        if block_reference is not None and key == "x":
            mean[:14], std[:14] = block_reference["mean"], block_reference["std"]
        for suffix, value in (("m", mean), ("s", std)):
            check(np.array_equal(value.astype("f"), z[key+suffix]), "fit-only normalization")


def causal_probe(build):
    """Intervene on future values and the present joint separately in synthetic data."""
    states = np.random.default_rng(10).normal(0., .1, (55, 28))
    t = 18
    for domain, lag in (("real", 0), ("new", 1)):
        x = build(states, domain)
        shifted = states.copy()
        shifted[t+1:] += .05
        y = build(shifted, domain)
        check(np.array_equal(x["x"][:t-1], y["x"][:t-1]) and
              np.array_equal(x["start"], y["start"]) and
              not np.array_equal(x["y"][t-2], y["y"][t-2]), "future or missing label")
        close(x["x"][t-2, 14:26], states[t-lag, np.r_[14:20, 21:27]],
              "joint lag", 1e-7)


def references(z, obs, previous, seed):
    """Reconstruct both schedules and independently convert 20 Hz to 30 Hz."""
    n = z["sizes"]
    first = n.cumsum()-n
    main = first+np.random.default_rng(261279).integers(n-20)
    check(hashlib.sha256(main.tobytes()).hexdigest() == previous["schedule"], "baseline start")
    rng = np.random.default_rng([seed, len(n)])
    signs = rng.choice([-1, 1], len(n))
    check(len(obs) == len(n) and [o["sign"] for o in obs] == signs.tolist(), "disturbance schedule")
    other = []
    for start, length, row in zip(first, n, main):
        rows = np.arange(start, start+length-20)
        other.append(rng.choice(rows[abs(rows-row) >= 21]))
    refs = []
    for key, starts in (("main", main), ("other", other)):
        for i, row in enumerate(starts):
            q = obs[i][key]
            check(set(q) == {"row", "x", "start"} and row == q["row"] and
                  all(np.array_equal(z[k][row], q[k]) for k in ("x", "start")),
                  "observation boundary")
        at = np.arange(1, 31)*2/3
        lo, hi = at.astype(int), np.ceil(at).astype(int)
        p = z["x"][np.asarray(starts)[:, None]+np.arange(21)][:, :, XYZ].astype(float)
        xyz = p[:, lo] + (p[:, hi]-p[:, lo])*(at-lo)[None, :, None]
        refs.append(xyz.reshape(len(obs), 30, 2, 3))
    return refs, signs


def norm(delta):
    return np.linalg.norm(delta, axis=-1).max(axis=-1)*1000


def replay(traces, modes, refs, signs):
    check(traces.shape == (len(signs)*len(modes), 2, 30, 2, 3) and
          np.isfinite(traces).all(), "trace grid")
    out, clean = {}, {}
    for j, (case, method) in enumerate(modes):
        pair = traces[j::len(modes)]
        pos, cmd = pair[:, 0], pair[:, 1]
        error = norm(pos-refs[int(case == "alternate")])
        values = dict(mean=error.mean(1), half=error[:, 14], end=error[:, -1],
                      late=error[:, 20:].mean(1), follow=norm(pos-cmd).mean(1))
        if case == "clean":
            clean[method] = pair
        if case == "pulse":
            base = clean[method]
            check(np.array_equal(cmd[:, :8], base[:, 1, :8]) and
                  np.array_equal(pos[:, :4], base[:, 0, :4]), "pre-pulse or early feedback")
            delta = pos-base[:, 0]
            check(np.all(np.median(delta[:, 7, :, 1]*signs[:, None]*[1, -1], axis=0) > 0),
                  "disturbance direction")
            values.update(residual=norm(delta[:, 20:]).mean(1), arrival=norm(delta[:, 7]))
        out[case, method] = values
    return out


def weights(n, seed, repeats):
    """One row of multinomial counts per replicate for each independent axis."""
    draws = np.random.default_rng(seed).integers(n, size=(repeats, n))
    bins = np.bincount((draws+np.arange(repeats)[:, None]*n).ravel(), minlength=n*repeats)
    return bins.reshape(repeats, n)/n


def contrasts(a, b, seed_w, episode_w):
    check(a.ndim == 2 and a.shape == b.shape and min(a.shape) > 1, "paired grid")
    delta = a-b
    per, trajectory = delta.mean(1), delta.mean(0)
    joint = ((seed_w@delta)*episode_w).sum(1)
    margins = episode_w@trajectory
    omitted = [np.delete(per, i).mean() for i in range(len(per))]
    return dict(a=a.mean(), b=b.mean(), diff=delta.mean(), seeds=per,
                ci=np.quantile(joint, [.025, .975]), episode_ci=np.quantile(margins, [.025, .975]),
                loo=[min(omitted), max(omitted)], seed_win=sum(per < 0),
                better=sum(trajectory < 0), worse=sum(trajectory > 0),
                equal=sum(trajectory == 0), win=100*np.mean(trajectory < 0))


def verify_task(task, cfg, data, old, refs, signs, summary):
    modes = [(k, m) for k, names in cfg["cases"].items() for m in names]
    scores = defaultdict(list)
    for seed in cfg["seeds"]:
        path = data/f"{task}_{seed}.npz"
        with np.load(path, allow_pickle=False) as f:
            metrics = replay(f["traces"], modes, refs, signs)
        for (case, mode), row in metrics.items():
            for field, values in row.items():
                scores[case, mode, field].append(values)
    for (case, mode, field), grid in scores.items():
        value = np.mean(grid)
        close(value, summary["sets"][case][mode][field], field+" definition")
        if case == "clean" and mode in ("one", "smooth") and field != "late":
            close(value, old["methods"][mode][field], "V0.9 baseline", 1e-7)
    axes = [weights(n, s, cfg["bootstrap"]) for n, s in zip(
        (len(cfg["seeds"]), len(signs)), np.random.SeedSequence(cfg["bootstrap_seed"]).spawn(2))]
    expected, contrasts_count = {}, 0
    for case, names in cfg["cases"].items():
        for field in (("mean", "end", "residual") if case == "pulse" else ("mean", "end")):
            pairs = summary["paired"][case][field]
            check(set(pairs) == set(names)-{"guided"}, "missing contrast")
            for name, item in pairs.items():
                a, b = (np.asarray(scores[case, m, field]) for m in ("guided", name))
                values = contrasts(a, b, *axes)
                check(values.keys() == item.keys(), "paired fields")
                for key, v in values.items():
                    close(v, item[key], "paired "+key)
                contrasts_count += 1
                if name == "blind" and (case, field) in (("clean", "mean"), ("pulse", "residual")):
                    expected[field] = dict(diff_mm=float(values["diff"]), ci_mm=values["ci"].tolist())
    return dict(episodes=len(signs), contrasts=contrasts_count,
                tracking=expected["mean"], recovery=expected["residual"])


def audit(root, project):
    base = root/"experiments/v1.0"
    data = base/"data"
    cfg = read(verified(base/"configs/v10.json",
                        "3ee741ec0f0713e8f2a7339b5c0f25eacfd6944fdaeb243284e621544ab7a019"))
    for f, h in cfg["frozen"].items():
        verified(project/f, h)
    for script, h in (("control", "1163579c24e9137a01f9f20012de631b5a1051f791942822088a72a2f3c8e879"),
                      ("run", "ba6b870f45711e93b736410f64f3dbe89d4dd3f2e85a61af1a8a4b6281c2ba43"),
                      ("head", "40ad265e544f09f9469b01147ddb38dadb6218694001834d303ee13482e82cb3")):
        verified(base/"src"/(script+"10.py"), h)
    info = read(project/"v05/data/inputs.json")
    windows, norm_state = population(project, info)
    feature_source = verified(project/"v05/src/features05.py", info["source"]["features05.py"])
    causal_probe(runpy.run_path(str(feature_source))["build"])
    old = read(project/"v09/data/loop.json")["sets"]
    summary = read(data/"summary.json")["tasks"]
    raw = [json.loads(line) for line in (data/"input.jsonl").read_text().splitlines()]
    check(len(raw) == sum(cfg["tasks"].values()), "episode count")
    results = {}
    for task, n in cfg["tasks"].items():
        obs = [o for o in raw if o["task"] == task]
        check(len(obs) == n and all(set(o) == {"id", "index", "task", "sign", "main", "other"}
              and o["index"] == i and o["id"] == f"{task}_{i:03d}" for i, o in enumerate(obs)),
              "unexpected input slots")
        for subset in ("new_fit", "real_check"):
            tag = task+"_"+subset
            path = verified(project/"v05/cache"/(tag+".npz"), info["sets"][tag]["sha256"])
            with np.load(path, allow_pickle=False) as f:
                if subset == "new_fit":
                    close(f["sizes"], windows[tag], "simulation episode windows", 0)
                    check_scales({k: f[k] for k in f.files},
                                 norm_state if task == "blocks" else None)
                else:
                    refs, signs = references({k: f[k] for k in ("x", "sizes", "start")},
                                             obs, old[task], cfg["other_seed"])
        results[task] = verify_task(task, cfg, data, old[task], refs, signs, summary[task])
    return dict(tracking_supported=all(q["tracking"]["ci_mm"][1] < 0 for q in results.values()),
                recovery_supported=all(q["recovery"]["ci_mm"][1] < 0 for q in results.values()),
                tasks=results, partition_sha256=info["partition"], release=RELEASE,
                original_split_sizes=[361, 45, 45], raw_demonstrations_opened=0,
                domain="independent_mujoco", unit="mm", ticks=30, bootstrap=cfg["bootstrap"])


if __name__ == "__main__":
    print(json.dumps(audit(*(Path(a).resolve() for a in sys.argv[1:])), allow_nan=False))
