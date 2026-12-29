"""Audit the pinned sim metadata only. No network, raw tables, video, or robot data.

--check-only prints aggregates without writing anything. The default additionally
writes data/metadata02.json, with no per-episode rows or instruction text.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import median
import tempfile

from download02 import base, cfg, in_scope, index, rev, root, valid

TASKS = ("put_blocks_to_color", "pick_fruits_into_basket", "press_button_in_order")
FILES = ("info.json", "episodes.jsonl", "episodes_stats.jsonl", "tasks.jsonl")
MOMENTS = ("min", "max", "mean", "std")
COLUMNS = ("observation.state", "action")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def verified_metadata():
    """Verify all twelve byte strings against Git or LFS OIDs before parsing any."""
    check(set(TASKS) == set(index["tasks"]) == set(cfg["tasks"]), "unexpected task set")
    data = {}
    for name in TASKS:
        prefix = f"sim/{name}/meta/"
        entries = [(p, n, oid) for p, n, oid in index["tasks"][name] if p.startswith(prefix)]
        check(len(entries) == 4 and {p for p, _, _ in entries} == {prefix+f for f in FILES},
              f"{name} metadata list")
        data[name] = {}
        for rel, size, oid in entries:
            path = base / rel
            check(in_scope(rel) and path.resolve() == path and path.is_file(), rel)
            content = path.read_bytes()
            check(valid(content, size, oid), f"{rel} integrity")
            data[name][path.name] = content
    return data


def volumes(name, n):
    """Sum the four public index sizes for each ID without opening any payload."""
    lookup = {p: size for p, size, _ in index["tasks"][name]}
    v = []
    for i in range(n):
        stem = f"episode_{i:06d}"
        parts = [f"data/chunk-000/{stem}.parquet"]
        parts += [f"videos/chunk-000/observation.images.{c}Img/{stem}.mp4"
                  for c in ("face", "left", "right")]
        v.append(sum(lookup[f"sim/{name}/{part}"] for part in parts))
    return v


def scores(x):
    """One least-squares changepoint, same minimum group sizes as strata02.py."""
    n, total = len(x), sum(x)
    denom = n*sum(v*v for v in x) - total*total
    check(n >= 60 and denom > 0, "insufficient length variation")
    prefix, out = 0, {}
    for i, v in enumerate(x, 1):
        prefix += v
        if 30 <= i <= n-30:
            out[i] = (n*prefix-i*total)**2 / (i*(n-i)*denom)
    return out


def best(score):
    return max(score, key=lambda i: (score[i], i))


def summarize(name, data):
    def indexed(file, key, n):
        rows = [json.loads(line) for line in data[file].splitlines() if line.strip()]
        check(len(rows) == n and all(row[key] == i for i, row in enumerate(rows)), file)
        return rows

    info = json.loads(data["info.json"])
    n, hz = info["total_episodes"], info["fps"]
    check(n == cfg["tasks"][name][1] and info["total_videos"] == n*3 and hz > 0, name)
    episodes = indexed("episodes.jsonl", "episode_index", n)
    stats = indexed("episodes_stats.jsonl", "episode_index", n)
    labels = indexed("tasks.jsonl", "task_index", info["total_tasks"])
    lengths = [r["length"] for r in episodes]
    check(sum(lengths) == info["total_frames"] and min(lengths) > 0, "frame count")
    declared = {c: info["features"][c]["shape"][0] for c in COLUMNS}
    widths = {c: {m: Counter() for m in MOMENTS} for c in COLUMNS}
    ids, offset, max_err = [], 0, 0.
    for i, (ep, row, length) in enumerate(zip(episodes, stats, lengths)):
        s = row["stats"]
        task = s["task_index"]["min"][0]
        check(0 <= task < len(labels) and ep["tasks"] == [labels[task]["task"]], "task mismatch")
        ids.append(task)
        for c, low, high in (("episode_index", i, i), ("frame_index", 0, length-1),
                             ("index", offset, offset+length-1), ("task_index", task, task)):
            check(s[c]["min"] == [low] and s[c]["max"] == [high], f"index mismatch {c}")
        offset += length
        for c, summary in s.items():
            check(summary["count"] == [length], f"row count {c}")
            for m in MOMENTS:
                check(all(math.isfinite(x) for x in summary[m]), f"nonfinite {c}.{m}")
        for c in COLUMNS:
            for m in MOMENTS:
                widths[c][m][len(s[c][m])] += 1
        ts = s["timestamp"]
        check(ts["min"] == [0.0], "nonzero timestamp origin")
        max_err = max(max_err, abs(ts["max"][0]-(length-1)/hz))

    def group(indices):
        size = [lengths[i] for i in indices]
        check(size, "empty group")
        return dict(n=len(size), frames=sum(size), min_s=min(size)/hz, median_s=median(size)/hz,
                    max_s=max(size)/hz, instruction_counts=dict(sorted(Counter(ids[i] for i in indices).items())))

    volume_score, duration_score = scores(volumes(name, n)), scores(lengths)
    cut, optimum = best(volume_score), best(duration_score)

    def split(i):
        return dict(first_later_index=i, duration_variance_fraction=duration_score[i],
                    file_bytes_variance_fraction=volume_score[i],
                    before=group(range(i)), after=group(range(i, n)))

    fields = info["features"]
    out = dict(record_hz=hz, robot_type=info["robot_type"], declared_widths=declared,
               declared_camera_hwc={c: fields[f"observation.images.{c}Img"]["shape"]
                                    for c in ("face", "left", "right")},
               summary_width_counts=widths, checked_episode_indices=n,
               max_abs_end_timestamp_error_s=max_err, all=group(range(n)),
               file_size_cut=split(cut), duration_cut=split(optimum))
    if name == "press_button_in_order":
        yellow = {r["task_index"] for r in labels if re.search(r"\byellow\b", r["task"], re.I)}
        for key, indices in (("all", range(n)), ("before", range(cut)), ("after", range(cut, n))):
            target = out if key == "all" else out["file_size_cut"][key]
            by_color = {}
            for label, flag in (("with_yellow", True), ("without_yellow", False)):
                subset = [i for i in indices if (ids[i] in yellow) == flag]
                by_color[label] = group(subset) if subset else {"n": 0}
            target["instruction_color_groups"] = by_color
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    raw = verified_metadata()
    result = dict(revision=rev, verified_metadata_files=12,
                  scope="Metadata and index only. Durations are rows/fps. No per-frame checks.",
                  minimum_segment_episodes=30, tasks={k: summarize(k, raw[k]) for k in TASKS})
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    print(f"OK {rev}, 12 verified metadata files. No trajectory or video content read.")
    for name, r in result["tasks"].items():
        g, a, b = r["all"], r["file_size_cut"], r["duration_cut"]
        print(f"{name}: n={g['n']} frames={g['frames']} median={g['median_s']:.3f}s "
              f"max_end_error={1e6*r['max_abs_end_timestamp_error_s']:.3f}us")
        print(f"  file cut {a['first_later_index']} median {a['before']['median_s']:.3f} -> "
              f"{a['after']['median_s']:.3f}s, duration R2={a['duration_variance_fraction']:.5f}. "
              f"Best duration cut {b['first_later_index']} R2={b['duration_variance_fraction']:.5f}")
        print("  declared", r["declared_widths"], "summary widths",
              {c: sorted({w for counts in values.values() for w in counts})
               for c, values in r["summary_width_counts"].items()})
        if "instruction_color_groups" in r:
            print("  instructions before/after", a["before"]["instruction_counts"],
                  a["after"]["instruction_counts"], "yellow",
                  r["instruction_color_groups"]["with_yellow"]["n"])
    if not args.check_only:
        target = root / "data/metadata02.json"
        check(target.resolve() == target, "linked output")
        with tempfile.NamedTemporaryFile("wb", dir=target.parent, delete=False) as f:
            f.write(text.encode("utf8"))
        Path(f.name).replace(target)
        print("OK data/metadata02.json")


if __name__ == "__main__":
    main()
