"""CPU-only profile of the complete pinned simulation release, after download02 --check.

Run via run02.sh profile [--self-test | --check-only]. Neither option publishes
results. The only historical input is the aggregate Sim V0.1 metrics.json.
"""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
NEW = "2bbd124d4554bccbf12a2ec115176cca09612c55"
TASKS = {"put_blocks_to_color": "blocks", "pick_fruits_into_basket": "fruit",
         "press_button_in_order": "buttons"}
CAMS = ("faceImg", "leftImg", "rightImg")
META = ("info.json", "tasks.jsonl", "episodes.jsonl", "episodes_stats.jsonl")
FRACTIONS = (0., .33, .66, .90)
PCT = [0, 5, 50, 95, 99, 100]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(p):
    check(p.resolve() == p, f"unexpected link: {p}")
    return json.loads(p.read_text(encoding="utf8"))


def video_path(cam, ep):
    return f"videos/chunk-000/observation.images.{cam}/episode_{ep:06d}.mp4"


def table_path(ep):
    return f"data/chunk-000/episode_{ep:06d}.parquet"


def paths(config, index):
    """Enumerate an exact allowlist, never use metadata to choose a filesystem path."""
    check(config["new"] == index["sha"] == NEW, "wrong release")
    check(set(config["tasks"]) == set(index["tasks"]) == set(TASKS), "unexpected task")
    expected = {}
    for name in TASKS:
        n = config["tasks"][name][1]
        local = ["meta/" + part for part in META] + [table_path(i) for i in range(n)]
        local.extend(video_path(c, i) for i in range(n) for c in CAMS)
        entries = index["tasks"][name]
        valid = {f"sim/{name}/{p}" for p in local}
        check(len(entries) == len(valid) and {p for p, _, _ in entries} == valid, name)
        for p, size, _ in entries:
            check(type(size) is int and size > 0, p)
            expected[ROOT / "raw" / NEW / p] = size
    check(len(expected) == 6660, "wrong file count")
    return expected


def inventory(expected):
    observed = {}
    for p, size in expected.items():
        check(p.resolve() == p and p.is_file(), f"missing or linked simulation file: {p}")
        st = p.stat()
        check(st.st_size == size, f"unexpected size: {p}")
        observed[p] = (st.st_ino, st.st_mtime_ns)
    return observed


def metadata(base, n):
    def by_id(name, key, count):
        lines = (base / "meta" / name).read_text(encoding="utf8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        out = {x[key]: x for x in rows}
        check(len(rows) == count and set(out) == set(range(count)), name)
        return out

    info = load(base / "meta/info.json")
    check(n == info["total_episodes"] and info["fps"] > 0, base)
    check(all(info["features"][k]["shape"] == [28] for k in ("observation.state", "action")), base)
    tasks = by_id("tasks.jsonl", "task_index", info["total_tasks"])
    eps = by_id("episodes.jsonl", "episode_index", n)
    stats = by_id("episodes_stats.jsonl", "episode_index", n)
    check(sum(e["length"] for e in eps.values()) == info["total_frames"], base)
    for i, e in eps.items():
        s = stats[i]["stats"]
        for col in ("observation.state", "action"):
            summary = s[col]
            check(isinstance(summary, dict) and summary, (i, col))
            if "count" in summary:
                check(summary["count"] in (e["length"], [e["length"]]), (i, col, summary["count"]))
    return info, tasks, eps


def check_table(tbl, i, episode, tasks):
    n = episode["length"]
    check(len(tbl) == n and n > 1, ("row count", i))
    check(np.all(tbl["episode_index"].to_numpy() == i) and
          np.array_equal(tbl["frame_index"].to_numpy(), np.arange(n)), ("frame IDs", i))
    ids = np.unique(tbl["task_index"].to_numpy())
    check(len(ids) == 1 and ids[0] in tasks, ("task IDs", i))
    key = int(ids[0])
    check(tasks[key]["task"] in episode["tasks"], ("instruction", i))
    t = tbl["timestamp"].to_numpy().astype(float)
    s, a = [np.stack(tbl[k].to_numpy()) for k in ("observation.state", "action")]
    check(np.isfinite(t).all() and (np.diff(t) > 0).all(), ("timestamps", i))
    check(s.shape == a.shape == (n, 28) and np.isfinite(s).all() and np.isfinite(a).all(),
          ("invalid pose table", i))
    return key, t, s, a


def pct(x):
    return np.percentile(x, PCT, axis=0).round(8).tolist()


def transitions(s, a):
    """Lag of the action label relative to a state row, excluding episode edges."""
    counts = Counter(total=len(s)-1)
    for label, delta in (("past", a[1:]-s[:-1]), ("same", a[:-1]-s[:-1]), ("next", a[:-1]-s[1:])):
        counts[label + "_exact_all"] = int((delta == 0).all(1).sum())
        counts[label + "_exact_ee"] = int((delta[:, :14] == 0).all(1).sum())
        counts[label + "_ee_sum_abs"] = float(np.abs(delta[:, :14]).sum(dtype=float))
    return counts


def jaw_direction(x, side):
    """Count changes in native recorded units. Algebraic sign does not identify opening."""
    ee, joint = ((6, 20), (13, 27))[side]
    d, q = np.diff(x[:, [ee, joint]], axis=0).T
    threshold = 1e-5
    active = (abs(d) > threshold) & (abs(q) > threshold)
    return Counter(rows_equal=int((x[:, ee] == x[:, joint]).sum()),
                   end_increase=int((d > threshold).sum()), end_decrease=int((d < -threshold).sum()),
                   both_change_same_sign=int((active & (d*q > 0)).sum()),
                   both_change_opposite_sign=int((active & (d*q < 0)).sum()))


def motion(s):
    from scipy.spatial.transform import Rotation
    xyz = s[:, [0, 1, 2, 7, 8, 9]].astype(float).reshape(-1, 2, 3)
    disp = np.linalg.norm(np.diff(xyz, axis=0), axis=-1)
    angles = []
    for arm in (3, 10):
        rot = Rotation.from_euler("xyz", s[:, arm:arm+3])
        angles.append(np.rad2deg((rot[1:] * rot[:-1].inv()).magnitude()))
    dq = np.diff(np.column_stack([s[:, 14:20], s[:, 21:27]]), axis=0)
    joint = abs((dq+np.pi) % (2*np.pi)-np.pi).max(axis=1)
    jaw = abs(np.diff(s[:, [6, 13]], axis=0)).max(axis=1)
    return disp.sum(axis=0), np.column_stack((disp.max(1)*1000, np.maximum(*angles), jaw, joint))


def visual(rgb):
    import cv2
    image = cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)
    y = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    sat = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[:, :, 1]
    return [float(y.mean()), float(y.std()), float(sat.mean()),
            float((cv2.Canny(y, 50, 150) > 0).mean()*100)]


def pts_summary(ticks, time_base, t):
    """Compare presentation order against the original clock, as in Sim V0.1."""
    overlap = min(len(ticks), len(t))
    check(overlap > 0, "no overlapping presentation timestamps")
    ordered = np.sort(np.asarray(ticks, dtype=np.int64))
    pts = ordered[:overlap].astype(float) * float(time_base)
    duplicates = int(np.count_nonzero(ordered[1:] == ordered[:-1]))
    return len(ticks), float(np.max(np.abs(pts - t[:overlap]))), duplicates


def video(source, t, sample):
    import av
    # Open a binary handle so a file is never interpreted as a URL or playlist.
    with av.open(source, format="mp4") as f:
        stream = f.streams.video[0]
        stream.thread_count = 1
        fps = float(stream.average_rate)
        check(stream.width > 0 and stream.height > 0 and fps > 0, "invalid camera stream")
        profile = f"{stream.width}x{stream.height}@{stream.average_rate}:{stream.codec_context.name}"
        # Use absolute display timestamps, as for V0.1. Do not hide a camera start offset.
        targets = [t[round((len(t)-1)*r)] for r in FRACTIONS] if sample else []
        values, ticks = [], []
        # Demux to EOF for every stream, including the tail after the last image.
        # Decode only the selected videos, using the same relative targets as before.
        for packet in f.demux(stream):
            if packet.pts is not None:
                ticks.append(packet.pts)
            if len(values) == len(targets):
                continue
            for frame in packet.decode():
                if frame.pts is None:
                    continue
                err = frame.time - targets[len(values)]
                if err < -.5/fps:
                    continue
                check(abs(err) < .5/fps, ("missing sampled frame", getattr(source, "name", "memory"), err))
                values.append(visual(frame.to_ndarray(format="rgb24")))
                if len(values) == len(targets):
                    break
        check(len(values) == len(targets), "incomplete sampled video")
        n, err, duplicates = pts_summary(ticks, stream.time_base, t)
        return profile, n, values if sample else None, err, duplicates


def reference(old, hz, key, current):
    """Select only the aggregate old simulation and real training reference."""
    r = old[key]
    same_hz = (hz == 20)
    return {
        "group": key, "n": r["n"], "median_s": r["seconds"][2],
        "new_minus_reference_median_s": current["seconds"][2]-r["seconds"][2],
        "median_path_m": r["path_m"][2],
        "state_jaw_p05_p95": [[r["state"][i][a] for i in (1, 3)] for a in (6, 13)],
        "step_p95_at_20hz": r["step_mm_degree_jaw_joint"][3],
        "new_minus_reference_p95_mm_if_20hz":
            current["step_mm_degree_jaw_joint"][3][0] - r["step_mm_degree_jaw_joint"][3][0]
            if same_hz else None,
    }


def summarize(name, meta, rng, old):
    import pyarrow.parquet as pq
    base = ROOT / "raw" / NEW / "sim" / name
    info, tasks, eps = meta
    fps = info["fps"]
    sample = sorted(rng.choice(len(eps), 24, replace=False).tolist())
    cameras = {c: dict(formats=Counter(), frames_minus_rows=Counter(), observations=[],
                       max_pts_error_s=0., duplicate_pts=0) for c in CAMS}
    episode_task_ids = []
    counts, task_counts, sample_counts = Counter(), Counter(), Counter()
    jaws = {k: [Counter(), Counter()] for k in ("state", "action")}
    starts, ends, paths_m, state_jaws, action_jaws, steps, durations, dt = [], [], [], [], [], [], [], []
    max_clock_err, max_next_err = 0., 0.
    for i in range(len(eps)):
        table = pq.read_table(base / table_path(i), use_threads=False)
        tid, t, s, a = check_table(table, i, eps[i], tasks)
        episode_task_ids.append(tid)
        task_counts[tid] += 1
        if i in sample:
            sample_counts[tid] += 1
        durations.append(len(s)/fps)
        dt.append(np.diff(t))
        max_clock_err = max(max_clock_err, float(abs(t - np.arange(len(s))/fps).max()))
        max_next_err = max(max_next_err, float(abs(a[:-1]-s[1:]).max()))
        counts.update(transitions(s, a))
        for k, arr in (("state", s), ("action", a)):
            for side in (0, 1):
                jaws[k][side].update(jaw_direction(arr, side))
        starts.append(s[0, :14].copy())
        ends.append(s[-1, :14].copy())
        state_jaws.append(s[:, [6, 13]])
        action_jaws.append(a[:, [6, 13]])
        distance, step = motion(s)
        paths_m.append(distance)
        steps.append(step)
        for cam, camstat in cameras.items():
            with (base / video_path(cam, i)).open("rb") as handle:
                fmt, n, images, err, duplicates = video(handle, t, i in sample)
            camstat["formats"][fmt] += 1
            camstat["frames_minus_rows"][n-len(t)] += 1
            camstat["max_pts_error_s"] = max(camstat["max_pts_error_s"], err)
            camstat["duplicate_pts"] += duplicates
            if images is not None:
                camstat["observations"].append(images)
    for camstat in cameras.values():
        frames = np.asarray(camstat.pop("observations"))
        check(frames.shape == (24, len(FRACTIONS), 4), "sample incomplete")
        camstat["mean_by_progress"] = frames.mean(axis=0).tolist()
        sample_means = frames.mean(axis=1)  # Same order as sorted sampled_episodes.
        camstat["sample_means"] = sample_means.tolist()
        camstat["episode_weighted_mean"] = sample_means.mean(axis=0).tolist()
    for label in ("past", "same", "next"):
        counts[label+"_ee_mae"] = counts.pop(label+"_ee_sum_abs")/(14*counts["total"])
    report = dict(n=len(eps), frames=info["total_frames"], fps=fps, task_counts=task_counts,
                  durations_s=durations, episode_task_ids=episode_task_ids,
                  instructions={k: v["task"] for k, v in tasks.items()},
                  seconds=pct(durations), dt_s=pct(np.concatenate(dt)), max_clock_err_s=max_clock_err,
                  transitions=counts, next_state_max_abs_error=max_next_err, path_m=pct(paths_m),
                  step_mm_degree_jaw_joint=pct(np.concatenate(steps)), initial_ee=pct(starts),
                  final_ee=pct(ends), jaw_sign=jaws, state_jaw=pct(np.concatenate(state_jaws)),
                  action_jaw=pct(np.concatenate(action_jaws)), cameras=cameras,
                  sampled_episodes=sample, sampled_task_counts=sample_counts)
    alias = TASKS[name]
    real = alias + ("_real_train" if alias == "blocks" else "_real_official_train")
    report["reference"] = [reference(old, fps, key, report)
                           for key in (alias+"_sim_official_train", real)]
    return report


def self_test():
    # In-memory fixtures only. No input folders, network access or published artifacts.
    s = np.zeros((20, 28))
    s[:, 0] = np.arange(20) * .01
    s[:, 6] = s[:, 20] = np.arange(20)
    s[:, 13] = -np.arange(20)
    s[:, 27] = np.arange(20)
    a = np.vstack((s[1:], s[-1]))
    check(transitions(s, a)["next_exact_all"] == 19, "lag")
    check(jaw_direction(s, 0)["both_change_same_sign"] == 19, "same sign")
    check(jaw_direction(s, 1)["both_change_opposite_sign"] == 19, "opposite sign")
    n, err, dup = pts_summary([110, 10, 60, 110], .001, np.array([0., .05, .1]))
    check(n == 4 and abs(err-.01) < 1e-9 and dup == 1, "reordered PTS with offset and duplicate tail")
    check(pts_summary([50, 0], .001, np.array([0., .05, .1])) == (2, 0., 0), "short video")
    print("OK synthetic time lag, jaw direction, PTS order, duplicates and tails")
    import av, cv2, pyarrow as pa, pyarrow.parquet as pq
    cv2.setNumThreads(1)
    table = pa.table({"episode_index": [0]*20, "task_index": [0]*20,
                      "frame_index": list(range(20)), "timestamp": np.arange(20)/20,
                      "observation.state": s.tolist(), "action": a.tolist()})
    buf = BytesIO()
    pq.write_table(table, buf)
    buf.seek(0)
    read = pq.read_table(buf, use_threads=False)
    _, t, x, _ = check_table(read, 0, {"length": 20, "tasks": ["sample"]}, {0: {"task": "sample"}})
    distance, step = motion(x)
    check(np.allclose(distance, [.19, 0.]) and np.allclose(step[:, 0], 10.), "synthetic motion")
    movie = BytesIO()
    with av.open(movie, mode="w", format="mp4") as out:
        stream = out.add_stream("mpeg4", rate=20)
        stream.width, stream.height, stream.pix_fmt = 128, 96, "yuv420p"
        stream.thread_count = 1
        for i in range(20):
            f = av.VideoFrame.from_ndarray(np.full((96, 128, 3), 12*i, np.uint8), format="rgb24")
            for packet in stream.encode(f):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    content = movie.getvalue()
    _, n, v, err, dup = video(BytesIO(content), t, True)
    check(n == 20 and err < 1e-6 and dup == 0 and len(v) == 4 and abs(v[-1][0] - 204) < 6.,
          "synthetic video")
    _, n, v, err, dup = video(BytesIO(content), t[:-1], False)
    check(n == 20 and err < 1e-6 and dup == 0 and v is None, "demux without decoding")
    try:
        video(BytesIO(content), t-.05, True)
    except ValueError as e:
        check("missing sampled frame" in str(e), "unexpected sampling error")
    else:
        raise AssertionError("fixed clock offset went undetected")
    print("OK in-memory Parquet, trajectory, demux, presentation clock and sampled images")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--check-only", action="store_true")
    flags.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    global np
    if args.self_test:
        import numpy as np
        self_test()
        return
    cfg = load(ROOT / "configs/v02.json")
    expected = paths(cfg, load(DATA / "official_index.json"))
    before = inventory(expected)
    meta = {name: metadata(ROOT / "raw" / NEW / "sim" / name, cfg["tasks"][name][1]) for name in TASKS}
    if args.check_only:
        print("OK complete paths, byte sizes and episode metadata:", len(expected))
        return
    import numpy as np
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    refpath = ROOT.parent / "data/v01/metrics.json"
    if not refpath.is_file():
        refpath = ROOT.parent / "sim01/data/v01/metrics.json"
    old = load(refpath)
    rng = np.random.default_rng(cfg["seed"])
    out = dict(revision=NEW, files=len(expected), bytes=sum(expected.values()),
               source="offline simulation demonstrations", quantile_percent=PCT,
               lag="action row versus past, same or next state, N-1 rows each",
               jaw_sign_rule="left then right, native changes >1e-5; physical direction unknown",
               visual_columns=["gray", "contrast", "sat", "edges_percent"],
               visual_resize="320x240 INTER_AREA", progress=FRACTIONS, seed=cfg["seed"], tasks={})
    for name in TASKS:
        out["tasks"][name] = summarize(name, meta[name], rng, old)
        print("validated", name, out["tasks"][name]["n"], flush=True)
    check(inventory(expected) == before, "input changed during analysis")
    body = json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=DATA, delete=False) as f:
        f.write(body)
    Path(f.name).replace(DATA / "profile02.json")
    print("OK published data/profile02.json")


if __name__ == "__main__":
    main()
