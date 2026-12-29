"""Build all numerical supplements from validated checkpoints and aggregates."""
import argparse
import re
from markdown_it import MarkdownIt
from base05 import CFG, ROOT, DATA, check, checkpoint, publish, read, digest
from verify05 import audit
from report02 import style
from report03 import bars


DIR = ROOT/"reports"
T = {"blocks": "积木", "fruit": "水果", "buttons": "按钮"}
D = {"new_check": "仿真复核", "real_check": "真机复核", "real_fit": "真机补充"}
KEYS = [(task+"_"+dom, name+tag) for dom, tag in D.items() for task, name in T.items()]
J = {"raw": "原值", "relative": "相对初值", "mask": "遮蔽", "rebase": "冻结平移"}
M = {"ee": "末端", "aligned": "对齐"}
NAMES = {"velocity": "匀速", "hold": "保持"}
NAMES.update({j+"_"+m: label+tag for j, label in J.items() for m, tag in M.items()})


def nums(xs, d=3):
    return " / ".join(f"{x:.{d}f}" for x in xs)


def interval(p, i):
    return "{:+.3f} [{:+.3f}, {:+.3f}]".format(p["mean"][i], *p["ci"][i])


def table(head, rows):
    width = head.count("|")+1
    out = ["| "+head+" |", "|"+"---|"*width]
    for row in rows:
        check(len(row) == width, head)
        out.append("| "+" | ".join(map(str, row))+" |")
    return "\n".join(out)


def tables(meta, run, z):
    body = ["# Sim V0.5　训练、夹爪分布和四时域配对统计",
            "仅由本轮汇总结果生成。真机复核和真机补充均在原训练范围，分别沿用 V0.3 的 real_check 和 real_fit 成员。"]
    def part(title, note, head, rows):
        body.extend(["## "+title, note, table(head, rows)])

    rows = []
    for t, name in T.items():
        train = meta["sets"][t+"_new_fit"]
        exposure = [run["models"][checkpoint(t, "raw", s, "ee")]["distinct_windows"]
                    for s in CFG["seeds"]]
        rows.append([name, train["episodes"], train["windows"], nums(exposure, 0),
                     *(str(z[t+"_"+dom]["n"])+" / "+str(z[t+"_"+dom]["windows"]) for dom in D)])
    part("整轨和窗口", "每个模型有放回抽取 614,400 个窗口，六个条件逐批使用相同索引。复核列均按轨迹数 / 窗口数排列。",
         "任务 | 仿真训练轨迹 | 训练窗口 | 不同窗口数，按种子 | 仿真复核 | 真机复核 | 真机补充", rows)
    rows = []
    for t, name in T.items():
        for j in CFG["jaw"]:
            for m, method in M.items():
                values = [run["models"][checkpoint(t, j, s, m)]["loss"] for s in CFG["seeds"]]
                curve = [sum(v)/len(v) for v in zip(*values)]
                rows.append([name, J[j], method, *(f"{v:.6f}" for v in curve)])
    part("训练曲线", "标准化 Smooth L1 损失每 400 次更新取均值，再等权平均三个种子。固定最后一次更新。",
         "任务 | 夹爪 | 输入 | 400 | 800 | 1200 | 1600 | 2000 | 2400", rows)
    rows = []
    for t, name in T.items():
        n = sum(run["models"][checkpoint(t, "raw", s, m)]["terminal"] ==
                run["models"][checkpoint(t, "relative", s, m)]["terminal"]
                for s in CFG["seeds"] for m in M)
        for d in ("new_fit", *D):
            u = z[t+"_new_check"]["fit_initial"] if d == "new_fit" else z[t+"_"+d]["initial"]
            rows.append([name+D.get(d, "仿真训练"), nums(u["distinct"], 0),
                         *(nums(q, 5) for q in u["level"]), str(n)+"/6" if d == "new_fit" else "—"])
    part("每轨第零帧的夹爪读数", "每格为左 / 右。终点相同指同种子、同关节条件的原值及相对初值网络参数逐字节摘要相同。",
         "分组 | 取值种数 | 最小 | P05 | 中位数 | P95 | 最大 | 终点相同", rows)

    for kind, name in [("raw", "当帧夹爪"), ("relative", "相对初值"), ("delta", "上一帧到本帧的夹爪变化")]:
        rows = []
        for k, label in KEYS:
            p = z[k]["profile"][kind]
            rows.append([label, nums(p["fit"]["min"], 5), nums(p["fit"]["max"], 5),
                         *(nums(p["z"][q], 5) for q in ("p05", "p50", "p95")),
                         nums(p["w1"], 5), nums(p["side_pct"], 2),
                         f'{p["window_pct"]:.3f}', f'{p["episode_pct"]:.3f}'])
        part(name+"的域差异", "左 / 右。每个窗口等权，W1 使用读数单位。越界指超出同任务、同侧仿真训练最小至最大闭区间。最后两列为任一侧越界的窗口占比及逐轨占比的等权平均。",
             "来源 | 训练下界 | 训练上界 | P05 | P50 | P95 | W1 | 左右越界 % | 总体 % | 等轨 %", rows)
    for domain, tag in D.items():
        group = [(k, label) for k, label in KEYS if k.endswith(domain)]
        rows = []
        for k, label in group:
            for m, short in NAMES.items():
                p = z[k]["scores"][m]
                rows.append([label, short, *(nums(a, 5) for a in p["mean"]),
                             *(nums(a, 5) for a in p["p95"])])
        part(tag+"四时域误差", "每格为 XYZ mm / 旋转 ° / 夹爪原读数，均值先按整轨等权。P95 汇总窗口。模型指标均最后平均种子。冻结平移只改变原值网络的当前夹爪观测。",
             "任务 | 方法 | 1 步 | 5 步 | 10 步 | 20 步 | P95 一步 | P95 五步 | P95 十步 | P95 二十步", rows)
        rows = []
        for k, label in group:
            for contrast, p in z[k]["paired"].items():
                a, b = contrast.split("-")
                rows.append([label, NAMES[a]+"−"+NAMES[b], *(interval(p, i) for i in range(4)),
                             nums([a[2] for a in p["seeds"]]), f'{p["win_pct"][2]:.1f}'])
        part(tag+"配对差", "XYZ，单位 mm。负数表示前者更准。按轨迹配对重采样 2,000 次，95% 分位区间固定三个种子，未校正多重比较。胜率为三种子平均后前者误差更低的轨迹比例。",
             "任务 | 比较 | 1 步 | 5 步 | 10 步 | 20 步 | 十步分种子 | 十步胜率 %", rows)
        rows = []
        for k, label in group:
            for m, short in NAMES.items():
                if m.startswith("rebase_"):
                    continue
                v = z[k]["scores"][m]
                rows.append([label, short, nums(z[k]["active"], 0),
                             *("—" if a is None else nums((a[0], a[2]), 5) for a in v["active"])])
        part(tag+"夹爪明显变化的窗口", "任一侧夹爪末值相对当前的绝对变化达到 0.25。分母随时域变化，每窗口等权。每格为位置 mm / 夹爪读数误差。横线表示没有窗口。",
             "任务 | 方法 | 窗口数，1 / 5 / 10 / 20 步 | 1 步 | 5 步 | 10 步 | 20 步", rows)
    probe = read(DATA/"probe.json")
    check(probe["source"] == digest(ROOT/"src/probe05.py")
          and probe["results"] == digest(DATA/"results.json"), "changed probe")
    rows = []
    for t, name in T.items():
        p = probe["fit"][t]
        rows.append([name, f'{p["mean"]:.9f}', f'{p["maximum"]:.9f}'])
    part("补查仿真训练输入", "标准化后原值与相对初值两列之差的绝对值。双侧、所有训练窗口等权。积木原值采用冻结的真机训练统计。",
         "任务 | 平均差 | 最大差", rows)
    rows = []
    for k, label in KEYS:
        if k not in probe["sets"]:
            continue
        a = probe["sets"][k]
        check(a["windows"] == z[k]["active"][2], "active count")
        row = [label, a["episodes"], a["windows"], *(nums(a["scores"][j], 5) for j in CFG["jaw"])]
        for j in ("relative", "mask"):
            p = a["paired"][j]
            row.append("{:+.5f} [{:+.5f}, {:+.5f}]".format(p["delta"], *p["ci"]))
        rows.append(row)
    part("补查十步开合窗口的整轨权重", "仅末端，先平均每轨符合阈值的窗口，再对有窗口的轨迹等权。每格为位置 mm / 夹爪原始读数。末两列为夹爪误差减原值组及配对 95% 区间。按钮每组仅两条有开合记录，区间只描述这两条轨迹。",
         "来源 | 有窗口的轨迹 | 窗口 | 原值 | 相对初值 | 遮蔽 | 相对减原值 | 遮蔽减原值", rows)
    return "\n\n".join(body)+"\n"


def figures(z):
    def group(keys, subset, i):
        return [(name, [z[t+"_"+subset]["scores"][m]["mean"][i][0] for m in keys])
                for t, name in T.items()]
    result = {}
    result["gap"] = bars("真机复核中，任一侧夹爪超出仿真训练范围的窗口占比",
                         ["原值", "相对初值", "上一帧到当帧的差分"],
                         [(name, [z[t+"_real_check"]["profile"][kind]["window_pct"]
                                  for kind in ("raw", "relative", "delta")]) for t, name in T.items()],
                         "单位 %，按左右侧各自训练范围判定。超出很窄的区间也会计入。")
    for key in ("new_check", "real_check"):
        result[key] = bars(D[key]+"的十步位置误差", ["仅末端", "对齐关节", "匀速外推"],
                           group(("raw_ee", "raw_aligned", "velocity"), key, 2),
                           "保留原始夹爪读数，预测 500 ms 后的位置，单位 mm。三个任务分别训练。")
    result["offset"] = bars("改变夹爪输入后，真机复核的十步位置误差", list(J.values()),
                            group([j+"_ee" for j in J], "real_check", 2),
                            "仅末端，单位 mm。前三项各自训练，冻结平移沿用原值网络。")
    result["long"] = bars("真机补充组的一秒位置误差", ["相对初值末端", "相对初值对齐", "匀速外推"],
                          group(("relative_ee", "relative_aligned", "velocity"), "real_fit", 3),
                          "单位 mm。V0.4 未评估这部分轨迹，仍属于原真机训练范围。")
    return result


def render(z, appendix):
    source = (DIR/"Sim_V0.5.md").read_text(encoding="utf8")
    check(len(re.findall(r"^## [1-6]　", source, re.M)) == 6 and "(tables05.md)" in source, "sections")
    charts = figures(z)
    for key in charts:
        token = "<!-- fig:"+key+" -->"
        check(source.count(token) == 1, "figure "+key)
        source = source.replace(token, "CHART"+key)
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    main = md.render(source).replace('href="tables05.md"', 'href="#tables"')
    for key, svg in charts.items():
        main = main.replace("<p>CHART"+key+"</p>", svg)
    body = ('<nav id="top"><b>MANIPARENA　/　SIM V0.5</b><a href="#study">夹爪与多步预测</a>'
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
            '<title>Sim V0.5 · 夹爪域差异与多步预测</title><style>'+style+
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
    path = DIR/"tables05.md"
    if opts.write_tables:
        publish(path, appendix)
    check(path.read_text(encoding="utf8") == appendix, "table mismatch")
    html = render(z, appendix)
    dest = DIR/"Sim_V0.5.html"
    if opts.check:
        check(html == dest.read_text(encoding="utf8"), "HTML mismatch")
    else:
        publish(dest, html)
    print("OK 5 figures,", html.count("<table>"), "tables, six sections and validated model pairs")
