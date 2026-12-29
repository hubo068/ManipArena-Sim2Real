"""Render Chinese comparison tables from verified offline summaries, never raw files.

Run from v02 after download --check, profile, compare and verify. Default is
Markdown on stdout. --write atomically publishes reports/tables02.md.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path

from baseline02 import CAMS, NORM, REV, SPLIT, TASKS as LABEL, group
from profile02 import NEW, TASKS, PCT, FRACTIONS, check, reference

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
V01 = ROOT.parent / "data/v01"
FILES, BYTES = 6660, 8548678463
REPO = "ManipArena/maniparena-dataset"
# Real training, old simulation, new simulation.
SIZE = {"blocks": (361, 50, 501), "fruit": (645, 50, 501), "buttons": (538, 60, 660)}
VIS = ["gray", "contrast", "sat", "edges_percent"]


def read(path):
    check(path.resolve() == path, f"unexpected symlink {path.name}")
    return path.read_bytes()


def inputs():
    cfg = json.loads(read(ROOT / "configs/v02.json"))
    check(cfg["repo"] == REPO and cfg["new"] == NEW and cfg["old"] == REV and
          cfg["tasks"] == {k: list(SIZE[v][1:]) for k, v in TASKS.items()}, "release config")
    disk = json.loads(read(DATA / "on_disk.json"))
    check(disk["mode"] == "on_disk" and disk["repo"] == REPO and disk["revision"] == NEW and
          disk["requested"] == FILES and disk["verified_bytes"] == BYTES and
          disk["counts"] == {"verified_existing": FILES} and disk["results"] == {},
          "incomplete or wrong release, run download --check first")
    p = json.loads(read(DATA / "profile02.json"))
    cmp = json.loads(read(DATA / "comparison.json"))
    check(p["seed"] == cfg["seed"] and cmp["new_files"] == cmp["unique_new_objects"] == FILES
          and cmp["all_new_bytes"] == BYTES and cmp["shared_objects_any_path"] == 0
          and cmp["hashes"] == {"split": SPLIT, "norm": NORM}, "comparison provenance")
    for task, alias in TASKS.items():
        check(tuple(cmp["tasks"][task][d]["episode"]["n"] for d in ("real", "old", "new"))
              == SIZE[alias], f"reference coverage {alias}")

    def archive(filename):
        body = read(V01 / filename)
        check(hashlib.sha256(body).hexdigest() == cmp["reference_hashes"][filename], filename)
        return body

    return p, json.loads(archive("metrics.json")), list(csv.DictReader(
        archive("vision_gap.csv").decode("utf8").splitlines()))


def numeric(x, minimum=0, maximum=math.inf):
    return type(x) in (int, float) and math.isfinite(x) and minimum <= x <= maximum


def counts(x, total):
    return sum(x.values()) == total and all(type(v) is int and v >= 0 for v in x.values())


def validate(p, old, rows):
    check((p["revision"], p["files"], p["bytes"]) == (NEW, FILES, BYTES)
          and p["source"] == "offline simulation demonstrations"
          and p["quantile_percent"] == PCT and tuple(p["progress"]) == FRACTIONS
          and p["visual_columns"] == VIS and p["visual_resize"] == "320x240 INTER_AREA"
          and set(p["tasks"]) == set(TASKS), "profile version or scope")
    gaps = {(r["task"], r["camera"]): r for r in rows}
    check(len(gaps) == len(rows) == 9, "V0.1 camera groups")
    for k, alias in TASKS.items():
        z = p["tasks"][k]
        n, f, hz = z["n"], z["frames"], z["fps"]
        check(n == SIZE[alias][2] and type(f) is int and f >= 2*n and numeric(hz) and hz > 0
              and numeric(z["max_clock_err_s"]) and numeric(z["next_state_max_abs_error"]), k)
        for field, width in (("seconds", 1), ("dt_s", 1), ("path_m", 2),
                             ("step_mm_degree_jaw_joint", 4), ("state_jaw", 2),
                             ("action_jaw", 2), ("initial_ee", 14), ("final_ee", 14)):
            q = z[field]
            mat = [[v] for v in q] if width == 1 else q
            check(len(mat) == len(PCT) and all(len(r) == width for r in mat)
                  and all(numeric(x, -math.inf) for r in mat for x in r)
                  and all(list(c) == sorted(c) for c in zip(*mat)), f"{k} {field}")
        check(z["dt_s"][2] > 0 and z["seconds"][0] > 0 and min(z["path_m"][0]) >= 0
              and min(z["step_mm_degree_jaw_joint"][0]) >= 0, f"{k} physical quantities")
        tc, sc, labels = z["task_counts"], z["sampled_task_counts"], z["instructions"]
        sample = z["sampled_episodes"]
        check(counts(tc, n) and counts(sc, 24) and set(sc) <= set(tc) <= set(labels)
              and all(sc[i] <= tc[i] for i in sc) and all(v.strip() for v in labels.values())
              and len(set(sample)) == len(sample) == 24 and all(type(i) is int and 0 <= i < n for i in sample),
              f"{k} tasks or visual sample")
        t = z["transitions"]
        check(t["total"] == f-n, "transition count")
        for lag in ("past", "same", "next"):
            a, b = t[lag+"_exact_all"], t[lag+"_exact_ee"]
            check(type(a) is type(b) is int and 0 <= a <= b <= f-n and numeric(t[lag+"_ee_mae"]),
                  f"{k} {lag}")
        check((t["next_exact_all"] == f-n) == (z["next_state_max_abs_error"] == 0), "next-state error")
        for channel in ("state", "action"):
            signs = z["jaw_sign"][channel]
            check(len(signs) == 2, channel)
            for a in signs:
                check(all(type(v) is int and v >= 0 for v in a.values()) and a["rows_equal"] <= f and
                      a["both_change_same_sign"] + a["both_change_opposite_sign"]
                      <= a["end_increase"] + a["end_decrease"] <= f-n, f"{channel} jaw counts")
        real, sim = group(alias, "real"), group(alias, "sim")
        check((old[real]["n"], old[sim]["n"]) == SIZE[alias][:2]
              and z["reference"] == [reference(old, hz, a, z) for a in (sim, real)], "baseline mismatch")
        check(set(z["cameras"]) == set(CAMS), f"{k} cameras")
        for c, cam in z["cameras"].items():
            check(counts(cam["formats"], n) and counts(cam["frames_minus_rows"], n)
                  and all(re.fullmatch(r"[0-9]+x[0-9]+@[0-9./]+:[a-zA-Z0-9_.-]+", s)
                          for s in cam["formats"])
                  and all(re.fullmatch(r"-?[0-9]+", s) for s in cam["frames_minus_rows"]), c)
            mat = cam["mean_by_progress"]
            avg = cam["episode_weighted_mean"]
            check(len(mat) == 4 and len(avg) == 4 and all(len(r) == 4 for r in mat), c)
            r = gaps[alias, c]
            check(int(r["n_per_domain"]) == 24, c)
            for j, v in enumerate(("gray", "contrast", "sat", "edges")):
                a, b = (float(r[v+"_"+d]) for d in ("real", "sim"))
                check(all(numeric(x, 0, 100 if j == 3 else 255)
                          for x in [a, b, avg[j]] + [y[j] for y in mat])
                      and math.isclose(avg[j], sum(y[j] for y in mat)/4, abs_tol=1e-7)
                      and abs(b-a-float(r[v+"_delta"])) < 2e-5, f"{c} {v}")
    return gaps



def generate(p, old, rows):
    gaps = validate(p, old, rows)
    out = ["# Sim V0.2　新版仿真示范与训练参考对照", "",
           f"新版仿真 `{NEW[:12]}`，旧版 `{REV[:12]}`。使用 1,662 条新版仿真轨迹、"
           "160 条旧版仿真轨迹和 1,544 条真机训练范围内轨迹的离线统计。"
           "真机积木仅使用 361 条训练轨迹。未评测仿真闭环或真机得分。", "",
           "时长按行数除以记录频率计算。单步位移、旋转与夹爪变化取双臂较大值，"
           "关节变化取 12 个轴的最大绝对短角差。P95 按相邻帧汇总，长轨迹占比更高。"
           "若记录频率不同，应先对齐物理时间再比较单步幅度。", "",
           "每项任务每域各抽 24 条示范，每条三路图像，取轨迹进度 0%、33%、66%、90%。"
           "图像缩至 320×240，按轨迹等权。图像表中三列数值依次为真机、旧仿真、新仿真。"
           "差值共用同一真机参考。归一化进度没有按物理事件对齐。"]

    def table(header, records):
        out.extend(["", "| " + header + " |", "|" + "---|" * (header.count("|")+1)])
        out.extend("| " + " | ".join(map(str, r)) + " |" for r in records)

    def pair(vals, fmt=".2f"):
        return " / ".join(format(x, fmt) for x in vals)

    for name, alias in TASKS.items():
        z = p["tasks"][name]
        real, sim = old[group(alias, "real")], old[group(alias, "sim")]
        t = z["transitions"]
        out += ["", "## " + LABEL[alias], "",
                f"新版 {z['n']:,} 条轨迹，共 {z['frames']:,} 行状态。"
                f"相邻时间中位数 {1000*z['dt_s'][2]:.3f} ms，"
                f"相对名义时间网格的最大偏差 {1e3*z['max_clock_err_s']:.4f} ms。"]
        motion_rows = []
        for label, r, hz in (("真机", real, 20), ("旧仿真", sim, 20), ("新仿真", z, z["fps"])):
            xyz, deg, jaw, joint = r["step_mm_degree_jaw_joint"][3]
            seconds = r["seconds"][2]
            motion_rows.append([label, r["n"], hz, f"{seconds:.2f}", f"{seconds-real['seconds'][2]:+.2f}",
                                pair(r["path_m"][2]), f"{xyz:.2f}", f"{deg:.2f}",
                                f"{joint:.4f}", f"{jaw:.5f}"])
        table("来源 | 轨迹 | Hz | 时长中位 s | 减真机 s | 左右路程中位 m | 位移 P95 mm | "
              "旋转 P95 ° | 关节 P95 rad | 夹爪 P95 原值", motion_rows)
        out += ["", f"新版每种时序分别核对 {t['total']:,} 对。动作与下一状态的全列最大绝对误差为 "
                f"{z['next_state_max_abs_error']:.6g}。末端 14 列混合位置、角度和夹爪读数，"
                "原值误差仅用于检查时序。"]
        table("动作对照 | 28 列全等对数 | 末端 14 列全等对数 | 末端原值 MAE",
              ((label, f"{t[k+'_exact_all']:,}", f"{t[k+'_exact_ee']:,}", f"{t[k+'_ee_mae']:.6g}")
               for k, label in (("past", "前一状态"), ("same", "同一状态"), ("next", "下一状态"))))
        jaw_rows = []
        for label, kind in (("状态", "state"), ("动作", "action")):
            for j, a in enumerate(z["jaw_sign"][kind]):
                q = z[kind+"_jaw"]
                jaw_rows.append([label+"左右"[j], pair((q[1][j], q[3][j]), ".5f"),
                                 f"{a['rows_equal']:,}", f"{a['both_change_same_sign']:,}",
                                 f"{a['both_change_opposite_sign']:,}"])
        table("新版夹爪 | P05 / P95 原值 | 末端与关节列相等行 | 同号变化 | 反号变化", jaw_rows)
        out += ["", "符号比较只计两列变化绝对值都超过 0.00001 的步。不能由同号或反号判断实体开合方向。"]
        streams, visual = [], []
        for c, label in CAMS.items():
            cam, g = z["cameras"][c], gaps[alias, c]
            fmt, tail = ("、".join(f"{v} × {n}" for v, n in cam[key].items())
                         for key in ("formats", "frames_minus_rows"))
            streams.append([label, fmt, tail])
            vals = cam["episode_weighted_mean"]

            def triple(v, j):
                return pair([float(g[v+"_real"]), float(g[v+"_sim"]), vals[j]])

            gray = float(g["gray_real"])
            visual.append([label, triple("gray", 0), triple("sat", 2), triple("edges", 3),
                           f"{float(g['gray_delta']):+.2f}", f"{vals[0]-gray:+.2f}"])
        table("新版视角 | 分辨率、频率、编码 × 视频数 | 视频帧数减状态行数 × 视频数", streams)
        table("视角 | 灰度 真 / 旧 / 新 | 饱和度 真 / 旧 / 新 | 边缘 % 真 / 旧 / 新 | "
              "灰度 旧减真 | 灰度 新减真", visual)
        table("新版视角 | 灰度 0 / 33 / 66 / 90% | 饱和度 0 / 33 / 66 / 90%",
              ((label, *(pair([x[j] for x in z["cameras"][c]["mean_by_progress"]], ".1f")
                         for j in (0, 2))) for c, label in CAMS.items()))
        if alias == "buttons":
            # Restrict the public summary to aggregate counts and recognized color words.
            colors = dict(green="绿", pink="粉", blue="蓝", red="红", orange="橙", yellow="黄",
                          white="白", black="黑", purple="紫", cyan="青", gray="灰", grey="灰")

            def color_order(text):
                tokens = re.findall(r"[a-z]+", text.lower())
                matched = [colors[token] for token in tokens if token in colors]
                return " → ".join(matched) if len(matched) == 3 else "需复核"

            table("按钮指令索引 | 指令中的三种颜色词序 | 轨迹数 | 抽样数",
                  ((int(i), color_order(z["instructions"][i]),
                    z["task_counts"].get(i, 0), z["sampled_task_counts"].get(i, 0))
                   for i in sorted(z["instructions"], key=int)))
            out.extend(["", "按任务说明中出现的英文颜色词排列，仅用于核对标签构成。"
                        "指令词序无法证明实际按键顺序或判分。"])
    out += ["", "## 解读范围", "",
            "两版仿真没有逐布局配对。整轨区间见[重采样附录](intervals02.md)。本表沿用 V0.1 保留五位小数的视觉汇总，"
            "附录直接从逐轨记录计算，个别差值在保留两位小数后相差 0.01。"
            "跨域夹爪量程、相机标定、真实控制时延及任务评分需分别核实。"]
    return "\n".join(out) + "\n"


def self_test():
    # Generate and discard a complete in-memory report. Never save synthetic rows.
    import copy
    p = dict(revision=NEW, files=FILES, bytes=BYTES, source="offline simulation demonstrations",
             quantile_percent=PCT, progress=FRACTIONS, visual_columns=VIS,
             visual_resize="320x240 INTER_AREA", tasks={})
    old, rows = {}, []
    for task, alias in TASKS.items():
        nr, ns, n = SIZE[alias]
        real, sim = group(alias, "real"), group(alias, "sim")
        for k, size in ((real, nr), (sim, ns)):
            old[k] = dict(n=size, seconds=[1.]*6, path_m=[[1., 1.]]*6,
                          state=[[0.]*14]*6, step_mm_degree_jaw_joint=[[1.]*4]*6)
        sign = dict(rows_equal=20*n, end_increase=0, end_decrease=0,
                    both_change_same_sign=0, both_change_opposite_sign=0)
        z = dict(n=n, frames=n*20, fps=20, max_clock_err_s=0, next_state_max_abs_error=0,
                 dt_s=[.05]*6, seconds=[1.]*6, state_jaw=[[0., 0.]]*6,
                 action_jaw=[[0., 0.]]*6, initial_ee=[[0.]*14]*6, final_ee=[[0.]*14]*6,
                 path_m=[[1., 1.]]*6, step_mm_degree_jaw_joint=[[1.]*4]*6,
                 jaw_sign={"state": [sign, sign], "action": [sign, sign]},
                 task_counts={"0": n}, sampled_task_counts={"0": 24}, instructions={"0": "sample"},
                 sampled_episodes=list(range(24)), transitions={"total": n*19}, cameras={})
        z["reference"] = [reference(old, 20, k, z) for k in (sim, real)]
        for lag in ("past", "same", "next"):
            for col in ("_exact_all", "_exact_ee", "_ee_mae"):
                z["transitions"][lag+col] = 0 if col == "_ee_mae" else n*19
        for cam in CAMS:
            z["cameras"][cam] = dict(formats={"640x480@20:h264": n}, frames_minus_rows={"0": n},
                                     mean_by_progress=[[0.]*4]*4, episode_weighted_mean=[0.]*4)
            rows.append(dict(task=alias, camera=cam, n_per_domain=24,
                             **{m+"_"+d: 0. for m in ("gray", "contrast", "sat", "edges")
                                for d in ("real", "sim", "delta")}))
        p["tasks"][task] = z
    body = generate(p, old, rows)
    check(all("## "+label in body for label in LABEL.values()), "missing section")
    for key, bad in (("n", 123), ("cameras", {}), ("sampled_episodes", [0]*24),
                     ("max_clock_err_s", math.nan), ("reference", [])):
        broken = copy.deepcopy(p)
        broken["tasks"][task][key] = bad
        try:
            generate(broken, old, rows)
        except ValueError:
            continue
        raise ValueError(f"accepted invalid field {key}")
    print("OK synthetic three-task report and five rejection checks, nothing published")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--self-test", action="store_true")
    flags.add_argument("--check-only", action="store_true")
    flags.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    body = generate(*inputs())
    if args.check_only:
        print("OK verified inputs and rendered all three tasks in memory")
    elif args.write:
        target = ROOT / "reports/tables02.md"
        check(target.resolve() == target, "linked output path")
        with tempfile.NamedTemporaryFile("wb", dir=target.parent, delete=False) as f:
            f.write(body.encode("utf8"))
        Path(f.name).replace(target)
        print("OK reports/tables02.md")
    else:
        sys.stdout.buffer.write(body.encode("utf8"))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, IndexError, OSError, OverflowError) as e:
        raise SystemExit(f"Cannot publish comparison: {e}") from None
