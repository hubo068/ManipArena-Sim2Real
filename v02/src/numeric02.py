"""Audit all 1,662 trajectory tables, independent of the slower video download.

Default mode reads the complete release under raw. An optional local ZIP contains
exactly 12 metadata files and the 1,662 pinned tables. It is never extracted.
Only a preview is written when using that archive. The full run reproduces it.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
import csv
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_STORED, ZipFile

from download02 import base, cfg, in_scope, index, rev, root, valid
from metadata02 import COLUMNS, MOMENTS, TASKS, check, summarize
from profile02 import META, table_path

BUNDLE = root / "cache" / "sim_tables02.zip"
NAMES = [f"{side}_{field}" for side in ("left", "right")
         for field in ("pos_x", "pos_y", "pos_z", "rot_x", "rot_y", "rot_z", "gripper")]
NAMES += [f"{side}_arm_{field}" for side in ("left", "right")
          for field in ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper")]


def manifest():
    entries = {p: (n, h) for items in index["tasks"].values() for p, n, h in items
               if "/meta/" in p or p.endswith(".parquet")}
    expected = {f"sim/{name}/{part}" for name in TASKS for part in
                (["meta/" + f for f in META] + [table_path(i) for i in range(cfg["tasks"][name][1])])}
    check(len(entries) == 1674 and entries.keys() == expected and all(map(in_scope, expected)),
          "wrong table manifest")
    return entries


def content(archive, rel, specs):
    n, oid = specs[rel]
    if archive is None:
        path = base / rel
        check(path.resolve() == path and path.stat().st_size == n, rel)
        data = path.read_bytes()
    else:
        check(archive.getinfo(rel).file_size == n, rel)
        data = archive.read(rel)
    check(valid(data, n, oid), "wrong object " + rel)
    return data


def pack():
    entries = manifest()
    check(BUNDLE.resolve() == BUNDLE and not BUNDLE.exists(), "bundle already present or linked")
    BUNDLE.parent.mkdir(exist_ok=True)
    # Publish only a complete local archive. Never replace a previous one.
    with tempfile.TemporaryDirectory(dir=BUNDLE.parent) as tmp:
        stage = Path(tmp) / BUNDLE.name
        with ZipFile(stage, "x", compression=ZIP_STORED) as z:
            for rel in entries:
                z.writestr(rel, content(None, rel, entries))
        if os.name == "nt":
            os.rename(stage, BUNDLE)
        else:
            os.link(stage, BUNDLE)
    print("OK", len(entries), "files in", BUNDLE.name)


def advance(s):
    """As in Sim V0.1: maximum over arms of XYZ offset at tick five of 30 Hz."""
    p = 5
    i = np.arange(0, len(s)-p, p)
    check(i.size > 0, "short episode")
    idx = p*20/30
    j = int(idx)
    arms = []
    for first in (0, 7):
        xyz = s[:, first:first+3].astype(float)
        ref = (1-idx+j)*xyz[i+j] + (idx-j)*xyz[i+j+1]
        arms.append(np.linalg.norm(xyz[i+p]-ref, axis=1)*1000)
    return np.maximum(*arms)


def moment_deltas(x, stored):
    # Test the prefix hypothesis, do not silently pad absent joint statistics.
    a = x[:, :14].astype(float)
    errors = []
    for k in MOMENTS:
        target = np.asarray(stored[k], dtype=float)
        check(target.shape == (14,) and np.isfinite(target).all(), "wrong summary width")
        errors.append(float(np.max(abs(getattr(np, k)(a, axis=0)-target))))
    return errors


def inspect(name, read, old_root, old_manifest):
    import pyarrow.parquet as pq
    from overlap02 import scan, fingerprint, compare
    import profile02 as profile

    profile.np = np
    meta = {f: read(f"sim/{name}/meta/{f}") for f in META}
    summary = summarize(name, meta)
    info = json.loads(meta["info.json"])
    check(info["fps"] == 20 and all(info["features"][k]["names"] == NAMES for k in COLUMNS),
          "unknown timing or column declaration")
    labels = {r["task_index"]: r for r in map(json.loads, meta["tasks.jsonl"].splitlines())}
    episodes = list(map(json.loads, meta["episodes.jsonl"].splitlines()))
    stats = list(map(json.loads, meta["episodes_stats.jsonl"].splitlines()))
    n = info["total_episodes"]
    counts, instructions, transitions = Counter(), Counter(), Counter()
    errors, hashes, offsets, steps, spans, times = [], [], [], [], [], []
    frames, max_grid, max_jaw, max_next = 0, 0., 0., 0.
    for i in range(n):
        payload = read(f"sim/{name}/{table_path(i)}")
        tbl = pq.read_table(BytesIO(payload), use_threads=False)
        key, t, s, a = profile.check_table(tbl, i, episodes[i], labels)
        check(np.array_equal(tbl["index"].to_numpy(), np.arange(frames, frames+len(t))), "global index")
        check([key] == stats[i]["stats"]["task_index"]["min"], "stats task ID")
        instructions[key] += 1
        frames += len(t)
        spans.append(t[-1]-t[0])
        times.append(np.diff(t))
        max_grid = max(max_grid, float(abs(t-np.arange(len(t))/20).max()))
        max_next = max(max_next, float(abs(a[:-1]-s[1:]).max()))
        counts["zero14_first"] += int((s[0, :14] == 0).all())
        counts["last_state_eq_action"] += int(np.array_equal(s[-1], a[-1]))
        transitions.update(profile.transitions(s, a))
        for col, x in zip(COLUMNS, (s, a)):
            errors.append(moment_deltas(x, stats[i]["stats"][col]))
            max_jaw = max(max_jaw, float(abs(x[:, [6, 13]]-x[:, [20, 27]]).max()))
        hashes.append(fingerprint(s, a))
        offsets.append(advance(s))
        steps.append(profile.motion(s)[1])
    check(frames == summary["all"]["frames"] and instructions == summary["all"]["instruction_counts"],
          "metadata and tables disagree")
    check(max_grid < .025, "20 Hz grid error reaches half a sample")
    a = scan(old_root, "old", name, cfg["tasks"][name][0], old_manifest)
    repeated = {k: compare(x, y) for k, x, y in zip(("ee", "state", "state_action"), a, zip(*hashes))}
    off = np.concatenate(offsets)
    err = np.asarray(errors)
    return dict(n=n, frames=frames, task_counts=instructions, median_s=summary["all"]["median_s"],
                median_span_s=float(np.median(spans)), max_grid_error_s=max_grid,
                dt_s=profile.pct(np.concatenate(times)), edges=counts, transitions=transitions,
                max_jaw_diff=max_jaw, max_next_error=max_next,
                max_prefix_error=dict(zip(MOMENTS, err.max(0).tolist())),
                prefix_checks=err.size, prefix_errors_over_1e_6=int(np.sum(err > 1e-6)),
                packets=len(off), advance_mm=profile.pct(off), above10mm=float((off > 10).mean()),
                step_mm_degree_jaw_joint=profile.pct(np.concatenate(steps)), overlap=repeated)


def audit(use_archive):
    specs = manifest()
    old_root = Path(os.environ.get("MANIPARENA_DATA") or cfg["raw"]).resolve()
    with (root / "data/manifest.csv").open(encoding="utf8") as f:
        old_manifest = {(r["version"], r["path"]): (int(r["bytes"]), r["git_oid"])
                        for r in csv.DictReader(f) if r["group"] == "table" and r["version"] == "old"}
    check(len(old_manifest) == 160, "wrong historical coverage")
    check(not use_archive or BUNDLE.resolve() == BUNDLE, "linked archive")
    output = dict(new=rev, old=cfg["old"], verified_inputs=len(specs), tasks={})
    with (ZipFile(BUNDLE) if use_archive else nullcontext()) as archive:
        if archive is not None:
            names = archive.namelist()
            check(len(names) == len(specs) and set(names) == specs.keys(), "wrong archive entries")
        for name in TASKS:
            out = inspect(name, lambda rel: content(archive, rel, specs), old_root, old_manifest)
            output["tasks"][name] = out
            print(name, out["n"], out["frames"], "max next", out["max_next_error"],
                  "prefix stats", out["max_prefix_error"], "packets", out["packets"], flush=True)
    preview = root / "data/numeric_preview02.json"
    target = preview if use_archive else root / "data/numeric02.json"
    body = json.dumps(output, indent=2, allow_nan=False) + "\n"
    if not use_archive and preview.is_file():
        check(json.loads(body) == json.loads(preview.read_bytes()), "preview differed from full release")
        print("All table measurements reproduced")
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=target.parent, delete=False) as out:
        out.write(body)
    Path(out.name).replace(target)
    print("OK", target.name)


def self_test():
    x = np.zeros((12, 28))
    x[:, 0] = np.arange(12)*.01
    check(np.allclose(advance(x), 1000*.01*5/3), "clock example")
    stats = {k: getattr(np, k)(x[:, :14], axis=0).tolist() for k in MOMENTS}
    x[:, 14:] = 3.
    check(max(moment_deltas(x, stats)) == 0., "joint prefix isolation")
    stats["mean"][0] += .1
    check(moment_deltas(x, stats)[2] > .09, "corrupt summary")
    print("OK synthetic timing and summary checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pack", action="store_true")
    mode.add_argument("--from-bundle", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    opt = parser.parse_args()
    if opt.pack:
        pack()
    else:
        import numpy as np
        if opt.self_test:
            self_test()
        else:
            audit(opt.from_bundle)
