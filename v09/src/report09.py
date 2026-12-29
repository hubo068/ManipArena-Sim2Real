"""Rebuild the public aggregate appendix and local illustrated study."""
import argparse
import re
from markdown_it import MarkdownIt
from base09 import CFG, ROOT, check, tag, publish
from verify09 import audit
from report02 import style
from report03 import bars

DIR = ROOT/"reports"
T = dict(blocks="积木", fruit="水果", buttons="按钮")
D = dict(new_check="仿真复核", real_check="真机复核", real_fit="真机补充")
KEYS = [(t+"_"+d, n+g) for d, g in D.items() for t, n in T.items()]
B = dict(clean="无注入", step="短偏移", chatter="交替", near="偏移残留")
A = dict(normal="仅过滤", mask="恒遮蔽", hard="硬切换", smooth="滞回渐变")
S = dict(tail="角差尾部", core="常规", onset="尾部起点", sustained="尾部延续", first="前半尾部",
         second="后半尾部", tail_slow="慢速尾部", tail_mid="中速尾部", tail_fast="快速尾部",
         core_slow="慢速常规", core_mid="中速常规", core_fast="快速常规")
L = dict(unlimited="不限", cap5="五次", cap1="一次")
G = dict(all="全部", still="静止", moving="运动", fast="快速", hit="命中", miss="未命中",
         moving_hit="运动命中", moving_miss="运动未命中", still_hit="静止命中",
         still_miss="静止未命中", unique_hit="一次命中", unique_miss="一次未命中",
         cap5_hit="五次命中", cap5_miss="五次未命中")
H = dict(logged="示范刷新 D", one="单包 D", ee="反馈 E", dq="反馈 D",
         smooth="反馈接续", burst="丢包", repair="丢包接续", limit="接续限速")
C = dict(dq_ee="D−E", rare_dq="R−D", placebo_dq="P−D", rare_placebo="R−P")


def num(v, d=3):
    return "—" if v is None else f"{v:.{d}f}"


def nums(values, d=3):
    return " / ".join(num(v, d) for v in values)


def tables(meta, run, out):
    z, b, r = (out[k] for k in ("results", "buttons", "loop"))
    body = ["# Sim V0.9　种子、补样、执行反馈与恢复明细",
            "单位为 mm、mm/s 或 ms。七个新种子依次为 261270–261276。横线表示无适用样本或未计算。"]
    def part(title, note, head, rows):
        width = head.count("|")+1
        data = ["| "+head+" |", "|"+"---|"*width]
        for row in rows:
            check(len(row) == width, title)
            data.append("| "+" | ".join(map(str, row))+" |")
        body.extend(["## "+title, note, "\n".join(data)])

    def cols(c):
        return [num(c["b"]), num(c["a"]), num(c["diff"]), nums(c["ci"]),
                c["seed_win"], num(c["win"], 2), nums(c["seeds"])]

    header = "基准 | 比较组 | 均值差 | 95% 区间 | 胜出种子 | 胜出轨迹 % | 逐种子差"
    rows = []
    for t, label in T.items():
        for mode in CFG["tasks"][t]:
            ms = [run["models"][tag(t, s, mode)] for s in CFG["seeds"]]
            rows.append([label, mode, meta["sets"][t+"_new_fit"]["windows"],
                         nums([m["distinct"] for m in ms], 0),
                         nums([m["loss"][-1] for m in ms], 5)])
    part("训练预算", "每组各 7 个模型。损失为最后 400 次更新的训练均值，采样分布不同的损失不用于排序。",
         "任务 | 输入 | 合法起点 | 各种子实际覆盖起点 | 末段损失", rows)
    rows = []
    for seed in CFG["seeds"]:
        for mode in ("dq", "rare", "placebo"):
            a = run["models"][tag("fruit", seed, mode)]["sampling"]
            rows.append([seed, mode, a["cells"], a["cut"], num(a["rare_pct"]),
                         num(a["median"], 1), nums(a["speed"], 0)])
    part("水果采样", "低频格诊断以每个训练起点所在格的样本数 P10 为界，含边界。抽样概率按格内样本数的负二分之一次方计算。",
         "种子 | 方案 | 非空格 | P10 | 低频占比 % | 命中格大小中位数 | 静止 / 中速 / 快速", rows)
    rows = []
    for k, label in KEYS:
        a = z[k]
        for j, x in a["horizons"].items():
            rows.append([label, a["n"], a["windows"], int(j)*50, *cols(x)])
    part("全窗口 D 减 E", "双臂位置误差取较大侧，先轨内再轨间等权，下同。4,000 次配对重采样种子和整轨。",
         "组 | 轨迹 | 起点 | ms | "+header, rows)
    rows = []
    for d, label in D.items():
        for name, group in S.items():
            a = z["blocks_"+d]["layers"][name]
            if a["n"]:
                rows.append([label, group, a["n"], a["windows"], *cols(a["dq_ee"])])
    part("积木尾部 D 减 E", "半秒预测。按各层内有样本的轨迹等权。起点指上一窗口不属于尾部或该轨首个合法窗口。",
         "组 | 分层 | 轨迹 | 起点 | "+header, rows)
    rows = []
    for d, label in D.items():
        c = z["fruit_"+d]["coverage"]
        for cap, name in L.items():
            for g in ("all", "still", "moving", "fast"):
                a = c[cap][g]
                rows.append([label, name, G[g], a["total"], a["n"], num(a["pct"], 2), a["distinct"], a["max_reuse"]])
    part("水果右臂邻居复用", "容量限制施加于整个查询组。每个分组的结果来自同一次整体匹配，快速属于运动。",
         "组 | 容量 | 运动 | 查询 | 命中 | 覆盖 % | 不同邻居 | 最大复用", rows)
    for d, label in D.items():
        rows = []
        a = z["fruit_"+d]
        for name, group in [("全窗口", a["full"])]+[(g, a["samples"][i]) for i, g in G.items()]:
            if not group["n"]:
                continue
            for key, title in C.items():
                rows.append([name, group["n"], group["windows"], title, *cols(group[key])])
        part(label+"水果半秒对照", "首组是全窗口，其余使用每轨 32 点。R 为定向补样，P 为打乱权重，同速度档替换。",
             "层 | 轨迹 | 起点 | 比较 | "+header, rows)
    rows, motion, diffs = [], [], []
    for t, label in T.items():
        v = r[t]
        for m, name in H.items():
            y = v["methods"][m]
            rows.append([label, name, v["n"]]+[num(y[k]) for k in
                         ("mean", "half", "end", "p95", "follow", "d2")])
            motion.append([label, name, num(v["bound"])]+[num(y[k]) for k in
                          ("velocity", "above", "cmd_above", "ik", "capped")])
        for name, p in v["differences"].items():
            a, c = name.split("_")
            diffs.append([label, H[a]+"−"+H[c], *cols(p)])
    part("保持初始位姿", "同一起点的解析静止对照。零重力、零初速、关节目标保持初值。",
         "任务 | 均值 | 0.5 s | 1 s | P95",
         [[n]+[num(r[t]["hold"][j]) for j in ("mean", "half", "end", "p95")] for t, n in T.items()])
    part("独立 MuJoCo 跟踪", "每种子每轨同一起点，30 拍均值。P95 按拍计算再平均种子。跟随为执行位置相对指令的误差，二阶差分取指令。",
         "任务 | 方案 | 起点 | 均值 | 0.5 s | 1 s | P95 | 跟随 | 二阶 P95", rows)
    part("速度与限幅", "速度参考为仿真训练速度 P99。统计两侧中较大侧。IK 列为单拍任臂关节目标增量触限率。",
         "任务 | 方案 | 参考 | 执行速度 P95 | 执行超参考 % | 指令超参考 % | IK % | 指令裁剪 %", motion)
    part("独立闭环差值", "每条轨迹只取一个片段，不把相邻控制拍当作独立样本。",
         "任务 | 比较 | "+header, diffs)
    rows, fault = [], []
    for d, label in D.items():
        for k, case in B.items():
            for m, name in A.items():
                y = b[d][k][m]
                rows.append([label, case, name, num(y["mean"]), num(y["p95"]), y["post_n"],
                             num(y["post_xyz"]), num(y["active"]), y["active_n"], y["active_episodes"]])
                if m in ("hard", "smooth"):
                    fault.append([label, case, name, y["switches"], num(y["trigger_pct"]), y["recovery_n"]]+
                                 [num(y[a]) for a in ("request_median_ms", "request_p95_ms",
                                  "weight_median_ms", "weight_p95_ms", "weight_unrecovered_pct")])
    part("按钮半秒预测", "撤销后取首 10 个起点。开合指任一侧半秒净变化至少 0.25，夹爪单位为原读数。",
         "组 | 注入 | 方法 | 位置 | P95 | 撤销后轨数 | 撤销后位置 | 开合夹爪误差 | 开合窗口 | 开合轨迹", rows)
    part("按钮恢复", "以撤销后的首个起点为零。分位只统计 450 ms 内首次恢复者，未复原比例以触发且有完整后续的轨迹为分母。",
         "组 | 注入 | 方法 | 切换 | 请求 % | 分母 | 请求解除中位 | 请求 P95 | 权重归零中位 | 权重 P95 | 权重未复原 %", fault)
    rows = [[label]+[b[d]["startup"][i] for i in ("episodes", "left_blocked", "right_blocked", "blocked")]
            for d, label in D.items()]
    part("启动故障", "前三帧连续缺失时的拒绝预测轨迹数。每个条件分别注入。",
         "组 | 轨数 | 左 | 右 | 双侧", rows)
    return "\n\n".join(body)+"\n"


def contrasts(z):
    group = z["blocks_real_check"]["layers"]
    fruit = z["fruit_real_check"]["samples"]
    rows = [("积木尾部", group["tail"]["dq_ee"]), ("积木常规", group["core"]["dq_ee"])]
    rows += [("水果"+name, fruit[k]["rare_dq"]) for name, k in
             (("未命中", "miss"), ("静止", "still"), ("运动", "moving"), ("快速", "fast"))]
    title = "真机示范 · 半秒位置误差变化与配对区间"
    h = [f'<svg viewBox="0 0 860 310" role="img" aria-label="{title}">']
    for j in range(-2, 3):
        x = 450+139*j
        col = "#4a5b70" if j == 0 else "#d9e0e0"
        h.append(f'<path d="M{x} 30V296" stroke="{col}"/>'
                 f'<text x="{x}" y="20" text-anchor="middle">{j}</text>')
    for j, (name, p) in enumerate(rows):
        left, right, center = (450+139*v for v in (*p["ci"], p["diff"]))
        y = 53+42*j
        col = "#08786e" if j < 2 else "#bc5827"
        h.append(f'<text x="7" y="{y+5}">{name}</text>'
                 f'<path d="M{left} {y}H{right} M{left} {y-6}v12 M{right} {y-6}v12" stroke="{col}" stroke-width="2"/>'
                 f'<circle cx="{center}" cy="{y}" r="5" fill="{col}"/>'
                 f'<text x="756" y="{y+5}">{p["diff"]:+.3f}</text>')
    return (f"<figure><figcaption>{title}</figcaption>"+"".join(h)+
            "</svg><small>单位 mm。积木为 D 减 E，水果为补样 R 减 D，负值为改善。线段为 95% 区间。</small></figure>")


def figures(out):
    z, b, r = (out[k] for k in ("results", "buttons", "loop"))
    charts = dict(contrast=contrasts(z))
    groups = [(name, [z["fruit_"+d]["coverage"][c]["all"]["pct"] for c in L]) for d, name in D.items()]
    charts["capacity"] = bars("水果右臂 · 限制邻居复用后的覆盖率", list(L.values()), groups,
                              "单位 %。同一仿真训练点的使用上限对整个查询组生效。")
    for token, title, methods in (("loop", "关节闭环 · 一秒平均位置误差", ["logged", "one", "ee", "dq"]),
                                   ("burst", "连续丢包 · 指令二阶差分 P95", ["dq", "burst", "repair", "limit"])):
        groups = [(name, [r[t]["methods"][m]["mean" if token == "loop" else "d2"] for m in methods])
                  for t, name in T.items()]
        charts[token] = bars(title, [H[m] for m in methods], groups,
                             "单位 mm。独立 MuJoCo 实验，示范刷新使用后续记录状态。")
    groups = [(B[k], [b["real_check"][k][m]["weight_median_ms"] for m in ("hard", "smooth")])
              for k in ("step", "chatter", "near")]
    charts["gate"] = bars("按钮 · 撤销偏移后遮蔽权重归零时间", ["硬切换", "滞回渐变"], groups,
                          "真机示范复核中位数，单位 ms。零表示首个未注入帧已经归零。")
    return charts


def render(z, appendix):
    source = (DIR/"Sim_V0.9.md").read_text(encoding="utf8")
    check(len(re.findall(r"^## [1-6]　", source, re.M)) == 6 and "(tables09.md)" in source, "sections")
    charts = figures(z)
    for key in charts:
        token = "<!-- fig:"+key+" -->"
        check(source.count(token) == 1, "figure "+key)
        source = source.replace(token, "CHART"+key)
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    main = md.render(source).replace('href="tables09.md"', 'href="#tables"')
    for key, svg in charts.items():
        main = main.replace("<p>CHART"+key+"</p>", svg)
    body = ('<nav id="top"><b>MANIPARENA　/　SIM V0.9</b><a href="#study">闭环与补样</a>'
            '<a href="#tables">配对明细</a></nav><main><article id="study">'+main+
            '<a href="#top">返回目录 ↑</a></article><article id="tables">'+md.render(appendix)+
            '<a href="#top">返回目录 ↑</a></article></main>')
    body = body.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
    check(body.count("<svg ") == 5 and body.count("<table>") >= 14 and "CHART" not in body, "render")
    for url in re.findall('href="([^"]+)"', body):
        check(url in ("#top", "#tables", "#study") or url.startswith("https://") or
              (url == "../README.md" and (ROOT/"README.md").is_file()), "broken link")
    return ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Sim V0.9 · 关节反馈与分层补样</title><style>'+style+
            'nav{flex-wrap:wrap}svg text{font-variant-numeric:tabular-nums}figcaption{margin-bottom:14px}'
            'td{min-width:65px}@media(max-width:700px){figure{overflow:auto}svg{min-width:700px}}'
            '</style></head><body>'+body+'</body></html>')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-tables", action="store_true")
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    meta, run, z = audit()
    appendix = tables(meta, run, z)
    path = DIR/"tables09.md"
    if opts.write_tables:
        publish(path, appendix)
    check(path.read_text(encoding="utf8") == appendix, "table mismatch")
    html = render(z, appendix)
    dest = DIR/"Sim_V0.9.html"
    if opts.check:
        check(html == dest.read_text(encoding="utf8"), "HTML mismatch")
    else:
        publish(dest, html)
    print("OK 5 figures,", html.count("<table>"), "tables, six sections and validated model pairs")
