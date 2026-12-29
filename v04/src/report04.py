"""Generate reproducible aggregate tables, then check and combine the research note."""
import argparse
import re
from markdown_it import MarkdownIt
from base04 import CFG, DATA, ROOT, checkpoint, check, publish, digest, read
from verify04 import audit
from report02 import style
from report03 import bars

DIR = ROOT/"reports"
T = {"blocks": "积木", "fruit": "水果", "buttons": "按钮"}
D = {"new": "仿真", "real": "真机"}
H = {"delta": "含差分", "single": "单帧"}
M = {"ee": "仅末端", "aligned": "对齐", "raw": "未对齐"}
KEYS = [(task+"_"+dom, name+tag) for task, name in T.items() for dom, tag in D.items()]


def nums(xs, d=3):
    return " / ".join(f"{x:.{d}f}" for x in xs)


def interval(row):
    return "{:+.3f} [{:+.3f}, {:+.3f}]".format(row["mean"], *row["ci"])


def table(head, rows):
    width = head.count("|")+1
    out = ["| "+head+" |", "|"+"---|"*width]
    for row in rows:
        check(len(row) == width, head)
        out.append("| "+" | ".join(map(str, row))+" |")
    return "\n".join(out)


def tables(meta, run, z):
    body = ["# Sim V0.4　训练预算、轨迹配对和输入交换",
            "表格从固定终点的全部模型汇总重算。真机列为训练范围内的跨域离线复核。所有方法都用同一批轨迹。"]
    def part(title, note, head, rows):
        body.extend(["## "+title, note, table(head, rows)])

    rows = []
    for t, name in T.items():
        train = meta["sets"][t+"_new_fit"]
        exposure = [run["models"][checkpoint(t, "delta", s, "ee")]["distinct_windows"] for s in CFG["seeds"]]
        rows.append([name, train["episodes"], train["windows"], nums(exposure, 0),
                     *(str(z[t+"_"+dom]["n"])+" / "+str(z[t+"_"+dom]["windows"]) for dom in D)])
    part("整轨和窗口", "每个模型有放回抽取 614,400 个窗口。每个种子内所有组和两种历史条件的窗口编号序列逐项相同。",
         "任务 | 训练轨迹 | 合法训练窗口 | 实际不同窗口数，按种子 | 仿真复核轨迹 / 窗口 | 真机复核轨迹 / 窗口", rows)
    rows = []
    for t, name in T.items():
        for hist, label in H.items():
            for m, method in M.items():
                values = [run["models"][checkpoint(t, hist, s, m)]["loss"] for s in CFG["seeds"]]
                curve = [sum(v)/len(v) for v in zip(*values)]
                rows.append([name, label, method, *(f"{v:.5f}" for v in curve)])
    part("训练曲线", "每 400 次更新的平均标准化 Smooth L1 损失，再对三个种子取平均。没有按损失择优。",
         "任务 | 历史 | 输入 | 400 | 800 | 1200 | 1600 | 2000 | 2400", rows)
    for h, tag in H.items():
        rows = []
        for k, label in KEYS:
            for m, method in M.items():
                a = z[k][h]["scores"][m]
                rows.append([label, method, *(nums(j, 5) for j in a["mean"]),
                             *(nums(j, 5) for j in a["p95"])])
        part(tag+"的三类预测误差",
             "每格依次为位置 mm、旋转 °、夹爪原值，分别取双臂较大侧。均值先按整轨等权。P95 在各个种子内汇总全部窗口后取分位数，两者最后均对种子取平均。",
             "来源 | 训练输入 | 一步均值 | 五步均值 | 一步 P95 | 五步 P95", rows)
        rows = []
        for k, label in KEYS:
            for horizon in ("1", "5"):
                a = z[k][h]["paired"][horizon]["diffs"]
                raw = a["raw-aligned"]
                rows.append([label, horizon, interval(raw), nums(raw["seeds"]),
                             f"{raw['win_pct']:.1f}", interval(a["aligned-ee"]), interval(a["raw-ee"])])
        part(tag+"的配对差值",
             "位置均值差，单位 mm。负值表示前者误差小。括号为固定三种子的整轨配对重采样 95% 区间。占比为先平均种子后未对齐严格优于对齐的轨迹比例。",
             "来源 | 步 | 未对齐减对齐 | 三个种子差值 | 占比 % | 对齐减仅末端 | 未对齐减仅末端", rows)
    rows = []
    for t, name in T.items():
        for h, hist in H.items():
            for j in ("1", "5"):
                c = z[t+"_new"][h]["paired"][j]["diffs"]
                rows.append([name, hist, j, interval(c["switch-raw"]), interval(c["switch-aligned"]),
                             interval(c["inject-aligned"])])
    part("冻结权重后交换仿真输入",
         "U 表示未对齐，A 表示对齐，下标顺序为训练、复核。每格为位置均值差和整轨重采样区间，单位 mm。真机没有交换条件。",
         "任务 | 历史 | 步 | UA−UU | UA−AA | AU−AA", rows)
    rows = []
    for t, name in T.items():
        a = z[t+"_new"]["delta"]["scores"]
        for segment, label in (("early", "前段"), ("late", "后段")):
            rows.append([name+label, z[t+"_new"][segment], *(nums(a[m][segment]) for m in
                         ("ee", "aligned", "raw", "switch"))])
    part("仿真分段", "含差分，一步 / 五步位置误差，单位 mm。分段沿用 V0.2，按钮的段与色序相互混杂。",
         "分组 | 轨迹 | 仅末端 | 对齐 | 未对齐 | 未对齐训练后换对齐", rows)
    rows = []
    for k, label in KEYS:
        a = z[k]["delta"]["scores"]
        b = z[k]["baseline"]
        rows.append([label, *(nums([v["mean"][0][0], v["mean"][1][0]])
                             for v in (b["hold"], b["velocity"], a["ee"], a["aligned"], a["raw"]))])
    part("无训练参照", "整轨等权的一步 / 五步位置误差，单位 mm。保持使用零位移，匀速使用上一时间间隔的位移乘以步数。模型均含差分。",
         "来源 | 保持 | 匀速 | 仅末端 | 对齐 | 未对齐", rows)
    rows = []
    for k, label in KEYS:
        a = z[k]["delta"]["scores"]
        rows.append([label, z[k]["moving"], *(nums(a[m]["moving"]) for m in M)])
    part("运动窗口", "按真实一步位移较大侧超过 5 mm 事后分组。各格为一步 / 五步位置误差，单位 mm。仅本表按合格窗口直接平均，长轨迹权重更大。",
         "来源 | 窗口数 | 仅末端 | 对齐 | 未对齐", rows)
    rows = []
    for t, name in T.items():
        a = z[t+"_new"]["delta"]["scores"]
        rows.append([name, *(nums([p[0] for p in a[m]["mean"]]) for m in
                             ("raw", "q_only", "dq_only", "switch"))])
    part("未对齐训练的关节角与差分拆分", "权重保持不变。一步 / 五步位置误差，单位 mm。局部替换属于非物理干预。",
         "仿真任务 | 原输入 | 仅换关节角 | 仅换角差 | 同时更换", rows)
    diag = read(DATA/"jaw_sensitivity.json")
    check(diag["parent"] == digest(DATA/"results.json") and
          diag["code"] == digest(ROOT/"src/diagnose04.py"), "diagnostic parent changed")
    rows = []
    for dom, label in D.items():
        for hist, tag in H.items():
            for m, method in M.items():
                v = diag["sets"][dom]["groups"][hist+"_"+m]
                check(max(abs(a[0]-b) for a, b in zip(z["buttons_"+dom][hist]["scores"][m]["mean"],
                                                      v["before"])) < 1.e-9, "replay drift")
                rows.append([label, tag, method, nums(v["before"]), nums(v["masked"])])
    part("按钮读数的事后敏感性检查", "遮蔽当前两个夹爪绝对读数，保留所有其他输入。每格为一步 / 五步位置误差，单位 mm。",
         "来源 | 历史 | 训练输入 | 原观测 | 遮蔽夹爪绝对值", rows)
    return "\n\n".join(body)+"\n"


def figures(z):
    def grouped(dom, h, keys):
        return [(name, [z[t+"_"+dom][h]["scores"][m]["mean"][0][0] for m in keys])
                for t, name in T.items()]
    q = {}
    for d, label in D.items():
        q[d] = bars(label+"复核的一步位置误差", list(M.values()), grouped(d, "delta", M),
                    "含差分，单位 mm。每轨等权，三种种子平均。"+(
                    "仿真使用各自训练时的关节时间约定。" if d == "new" else
                    "真机均使用当前关节信息。图例区分训练方式。"))
    q["switch"] = bars("未对齐模型冻结后的仿真输入交换",
        ["原输入", "只换角度", "只换差分", "同时更换"],
        grouped("new", "delta", ("raw", "q_only", "dq_only", "switch")),
        "含差分，一步位置误差，单位 mm。单独换一列组会破坏当前量与历史量之间的对应，仅作诊断。")
    q["single"] = bars("去掉全部差分后的一步位置误差", list(M.values()),
                       grouped("new", "single", M), "仿真复核，单位 mm。保持同一网络和批次，重新训练。")
    return q


def render(z, appendix):
    source = (DIR/"Sim_V0.4.md").read_text(encoding="utf8")
    check(len(re.findall(r"^## [1-6]　", source, re.M)) == 6 and "(tables04.md)" in source, "sections")
    charts = figures(z)
    for key in charts:
        token = "<!-- fig:"+key+" -->"
        check(source.count(token) == 1, "figure "+key)
        source = source.replace(token, "CHART"+key)
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    main = md.render(source).replace('href="tables04.md"', 'href="#tables"')
    for key, svg in charts.items():
        main = main.replace("<p>CHART"+key+"</p>", svg)
    body = ('<nav id="top"><b>MANIPARENA　/　SIM V0.4</b><a href="#study">泄漏实验</a>'
            '<a href="#tables">配对明细</a></nav><main><article id="study">'+main+
            '<a href="#top">返回目录 ↑</a></article><article id="tables">'+md.render(appendix)+
            '<a href="#top">返回目录 ↑</a></article></main>')
    body = body.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
    check(body.count("<svg ") == 4 and body.count("<table>") >= 14 and "CHART" not in body, "render")
    for url in re.findall('href="([^"]+)"', body):
        check(url in ("#top", "#tables", "#study") or url.startswith("https://") or
              (url == "../README.md" and (ROOT/"README.md").is_file()), "broken link")
    return ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Sim V0.4 · 关节时序泄漏与跨域误差</title><style>'+style+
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
    path = DIR/"tables04.md"
    if opts.write_tables:
        publish(path, appendix)
    check(path.read_text(encoding="utf8") == appendix, "table mismatch")
    html = render(z, appendix)
    dest = DIR/"Sim_V0.4.html"
    if opts.check:
        check(html == dest.read_text(encoding="utf8"), "HTML mismatch")
    else:
        publish(dest, html)
    print("OK 4 figures,", html.count("<table>"), "tables, six sections and validated model pairs")
