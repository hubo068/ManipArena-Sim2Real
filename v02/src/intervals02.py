"""Compute paired-reference bootstrap contrasts, only on verified V0.2 inputs."""
import argparse
from collections import Counter
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from baseline02 import CAMS, TASKS, group, read_v01
from profile02 import TASKS as aliases, check
from tables02 import DATA, ROOT, V01, inputs, validate, read

REPS = 2000
CUTS = {"blocks": 153, "fruit": 150, "buttons": 180}


def contrasts(domains, rng, statistic):
    """Resample whole episodes independently by domain, preserving all within-episode columns."""
    def estimates(x):
        x = np.asarray(x, dtype=float)
        check(len(x) > 1 and np.isfinite(x).all(), "empty or non-finite sample")
        n = len(x)
        draws = rng.integers(n, size=(REPS, n))
        return statistic(x, axis=0), statistic(x[draws], axis=1)

    real, old, new = [estimates(x) for x in domains]
    def diff(a, b):
        lo, hi = np.percentile(a[1]-b[1], [2.5, 97.5], axis=0)
        return np.stack([a[0]-b[0], lo, hi], axis=-1)
    return np.stack([diff(old, real), diff(new, real), diff(new, old)], axis=-2)


def cells(rows):
    return " | ".join(f"{v:+.2f} [{lo:+.2f}, {hi:+.2f}]" for v, lo, hi in rows)


def make_report():
    p, old, rows = inputs()
    validate(p, old, rows)
    episodes, _, vision, _ = read_v01(V01)
    cuts = json.loads(read(DATA / "ordering.json"))
    files = list(csv.DictReader(read(DATA / "episode_sizes.csv").decode("utf8").splitlines()))
    rng = np.random.default_rng(p["seed"])
    durations, visuals, strata, timestamps = [], [], [], []

    for name, alias in aliases.items():
        label, z = TASKS[alias], p["tasks"][name]
        ids = [group(alias, d) for d in ("real", "sim")]
        sec = np.array(z["durations_s"], dtype=float)
        tids = z["episode_task_ids"]
        check(sec.shape == (z["n"],) and (sec > 0).all() and len(tids) == len(sec)
              and Counter(map(str, tids)) == z["task_counts"]
              and np.isclose(np.median(sec), z["seconds"][2])
              and np.isclose(sec.sum()*z["fps"], z["frames"], atol=.001, rtol=0),
              "duration or task mismatch")
        refs = [[int(r["frames"])/20 for r in episodes[key].values()] for key in ids]
        durations.append(f"| {label} | {cells(contrasts([*refs, sec], rng, np.median))} |")
        cut = cuts[name]["new"]["episode"]["first_later_index"]
        check(cut == CUTS[alias], "unverified segment boundary")
        volumes = [r for r in files if r["task"] == name and r["version"] == "new"]
        check([int(x["id"]) for x in volumes] == list(range(len(sec))), "unexpected file order")
        video_bytes = [sum(int(x[c]) for c in ("face", "left", "right")) for x in volumes]
        mbps = np.array(video_bytes) * 8e-6 / sec
        for part, start, end in (("前", 0, cut), ("后", cut, len(sec))):
            n = sum(start <= i < end for i in z["sampled_episodes"])
            check(n > 0, "segment not sampled")
            strata.append(f"| {label}{part} | {end-start} | {n} | {len(set(tids[start:end]))} | "
                          f"{np.median(sec[start:end]):.2f} | {np.median(mbps[start:end]):.2f} |")
        # Draw one list of episode indices per domain for all camera columns together.
        raw = []
        for key in ids:
            raw.append(np.stack([[[f[v] for v in ("gray", "sat")] for ep in vision[key, c]
                                  for f in ep] for c in CAMS], axis=1).reshape(24, 4, 3, 2).mean(1))
        samples = []
        for c, camera in CAMS.items():
            data = z["cameras"][c]
            a = np.asarray(data["sample_means"])
            check(a.shape == (24, 4) and np.allclose(a.mean(axis=0), data["episode_weighted_mean"]),
                  "visual sampling mismatch")
            samples.append(a[:, [0, 2]])
            err, dup = data["max_pts_error_s"], data["duplicate_pts"]
            check(np.isfinite(err) and err >= 0 and isinstance(dup, int) and dup >= 0, "invalid PTS")
            timestamps.append(f"| {label}{camera} | {err*1000:.4f} | {dup} |")
        ci = contrasts([*raw, np.stack(samples, axis=1)], rng, np.mean)
        for j, camera in enumerate(CAMS.values()):
            for k, metric in enumerate(("灰度", "饱和度")):
                visuals.append(f"| {label}{camera} {metric} | {cells(ci[j, k])} |")

    hdr = ["| 指标 | 旧减真 | 新减真 | 新减旧 |", "|---|---:|---:|---:|"]
    return "\n".join([
        "# Sim V0.2　整轨差值和时间戳核查", "",
        f"按任务、来源分别对整条轨迹有放回抽样 {REPS:,} 次，随机种子 {p['seed']}。"
        "每次新旧仿真共用同一批真机参照。新旧轨迹独立抽取，不按编号配对。"
        "括号为差值的 2.5% 和 97.5% 分位数，未校正多项比较。差值的正负不代表性能高低。",
        "", "## 时长中位数差，秒", "", *hdr, *durations,
        "", "## 新版文件分段", "",
        "积木、水果、按钮后段从零基编号 153、150、180 开始。"
        "三路视频总文件量除以示范记录时长，再换算为 Mbit/s。该值包含封装开销。"
        "分段由文件量确定，属于探索性对照，不能证明采集批次或控制策略改变。", "",
        "| 段 | 条数 | 视觉抽样数 | 指令数 | 时长中位 s | 三路视频每秒文件量中位 Mbit/s |",
        "|---|---:|---:|---:|---:|---:|", *strata,
        "", "## 新版视频时间戳", "",
        "按显示顺序比较视频时间戳与状态时间戳的重叠前缀。尾帧差另列于主对照表。", "",
        "| 视角 | 最大绝对误差 ms | 重复显示戳数 |", "|---|---:|---:|", *timestamps,
        "", "## 视觉均值差，范围 0–255", "",
        "每任务每域 24 条，每轨四个相对进度点先取均值，同一轨迹的三路相机一起重采样。"
        "样本较小，亮度和饱和度变化也可能来自物体构成、视场或编码。", "",
        *hdr, *visuals, ""])


def self_test():
    q = np.arange(8.)
    z = contrasts([q, np.ones(3)*5, np.ones(4)*8], np.random.default_rng(1), np.median)
    check(z.shape == (3, 3) and np.allclose(z[1]-z[0], 3) and np.allclose(z[2], 3),
          "shared reference")
    m = np.stack([q, 2*q], axis=1)
    x = contrasts([m, m+1, m+3], np.random.default_rng(2), np.mean)
    check(x.shape == (2, 3, 3) and np.allclose(x[:, :, 0], [[1, 3, 2]]*2),
          "joint camera sampling")
    print("OK shared-reference contrasts and whole-episode sampling")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--self-test", action="store_true")
    opt.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        report = make_report()
        if args.write:
            target = ROOT / "reports/intervals02.md"
            check(target.resolve() == target, "linked report")
            with tempfile.NamedTemporaryFile("wb", dir=target.parent, delete=False) as f:
                f.write(report.encode("utf8"))

            Path(f.name).replace(target)
            print("OK reports/intervals02.md")
        else:
            print(report)
