"""Generate the aggregate-only numerical appendix and the local illustrated report."""
import argparse
import re
from markdown_it import MarkdownIt
from base06 import CFG, ROOT, DATA, read, digest, check, conditions, key, publish
from verify06 import audit
from report02 import style
from report03 import bars

DIR = ROOT/"reports"
T = {"blocks": "积木", "fruit": "水果", "buttons": "按钮"}
D = {"new_check": "仿真复核", "real_check": "真机复核", "real_fit": "真机补充"}
KEYS = [(t+"_"+d, name+tag) for d, tag in D.items() for t, name in T.items()]
LABEL = dict(raw="原值", relative="相对初值", mask="遮蔽", aligned="加对齐关节",
             q="只加角度", dq="只加角差", center="相对姿态及角差", left="只加左臂", right="只加右臂",
             model="分任务模型", cv="匀速", hard="一步切换", blend="五步混合")
STRATEGIES = ("model", "cv", "hard", "blend")


def num(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def nums(xs, d=3):
    return " / ".join(num(x, d) for x in xs)


def interval(p):
    return "{:+.4f} [{:+.4f}, {:+.4f}]".format(p["diff"], *p["ci"])


def tables(meta, run, z):
    body = ["# Sim V0.6　固定预算对照、逐步位置误差及水果关节诊断",
            "真机复核和补充均为训练范围内示范。XYZ 单位为 mm，旋转为度，夹爪使用原始读数。横线为无数据或无法定义。"]
    def part(title, note, head, rows):
        width = head.count("|")+1
        data = ["| "+head+" |", "|"+"---|"*width]
        for row in rows:
            check(len(row) == width, title)
            data.append("| "+" | ".join(map(str, row))+" |")
        body.extend(["## "+title, note, "\n".join(data)])

    rows = []
    for t, name in T.items():
        a = meta["sets"][t+"_new_fit"]
        seen = [run["models"][key(t, s, "raw")]["distinct"] for s in CFG["seeds"]]
        rows.append([name, a["episodes"], a["windows"], nums(seen, 0), 3*len(conditions(t))])
    part("训练规模", "每模型 2,400 批，每批 256。每一任务和种子的抽样序列按摘要逐一核验。",
         "任务 | 轨迹 | 合法起点 | 每种子不同起点数 | 模型数", rows)
    rows = []
    for t, name in T.items():
        for m in conditions(t):
            records = [run["models"][key(t, s, m)]["loss"] for s in CFG["seeds"]]
            rows.append([name, LABEL[m], *(num(sum(q)/3, 6) for q in zip(*records))])
    part("训练曲线", "标准化 Smooth L1 损失，每 400 次更新取均值，再等权平均三个种子。",
         "任务 | 条件 | 400 | 800 | 1200 | 1600 | 2000 | 2400", rows)
    rows = []
    for k, name in KEYS:
        a, b = z[k], z[k]["dense"]
        rows.append([name, a["n"], a["windows"], b["n"], b["windows"], b["skipped"],
                     a["event_episodes"], a["event_windows"]])
    part("评价规模", "每条轨迹的稠密评价比四个锚点少用最后 19 个起点。开合按十步内至少一侧净变化绝对值达到 0.25 统计。",
         "分组 | 轨迹 | 起点 | 稠密轨迹 | 稠密起点 | 短轨排除 | 有开合的轨迹 | 开合窗口", rows)
    for d, tag in D.items():
        rows = []
        for t, name in T.items():
            a = z[t+"_"+d]["scores"]
            for m in (*conditions(t), "cv", "hard", "blend"):
                rows.append([name, LABEL[m], *(nums(tup, 5) for tup in a[m]["mean"])])
        part(tag+"四个时域", "每格依次列出位置 / 旋转 / 夹爪。各指标独立取双臂较大侧，按轨迹等权。组合只替换 XYZ。",
             "任务 | 方法 | 50 ms | 250 ms | 500 ms | 1,000 ms", rows)
    rows = []
    for k, name in KEYS:
        for label, p in z[k]["pairs"].items():
            a, b = label.removesuffix("_active").split("-")
            rows.append([name, LABEL[a]+"−"+LABEL[b], "开合读数" if label.endswith("_active")
                         else "位置", interval(p), nums(p["seeds"], 4), num(p["win"], 2)])
    part("十步配对差", "前者减后者，负值有利于前者。整轨配对重采样 2,000 次，固定三个种子，95% 边际区间。开合读数只看有明显变化的窗口，每轨等权。按钮的非静态样本极少。",
         "分组 | 比较 | 指标 | 均差及区间 | 各种子均差 | 前者胜率 %", rows)
    rows = []
    for k, name in KEYS:
        for m in ("raw", "relative", "mask", "aligned", "cv"):
            r = z[k]["scores"][m]
            e = r["events"]
            rows.append([name, LABEL[m], num(r["active"], 5), e["active"],
                         *(num(e[c], 4) for c in ("precision", "recall", "f1", "wrong_direction"))])
    part("十步夹爪净变化方向", "开合误差为符合条件的窗口内两臂较大读数误差，轨迹等权。方向分类按窗口和手臂分别计数。三种子分别计算再平均，任一种子未定义时记横线。",
         "分组 | 方案 | 开合误差 | 非静态臂次数 | 精确率 | 召回率 | F1 | 方向相反次数", rows)
    rows = []
    for d, label in D.items():
        s = z["buttons_"+d]
        for m in ("raw", "relative", "mask"):
            for j, tag in (("bias", "共同偏移"), ("reference", "仅初值")):
                a, b = (s["stress"][f"{m}_{j}_{level}"] for level in CFG["stress"])
                rows.append([label, LABEL[m], tag, num(s["scores"][m]["mean"][2][0]), num(a["mean"]),
                             interval(a["pair"]), num(b["mean"]), interval(b["pair"])])
    part("按钮初值压力测试", "两侧同时加偏移，标签保持不变。每格为十步位置误差或相对同模型无扰动的差值。压力测试单独解释。",
         "来源 | 方法 | 扰动 | 无扰动 | −0.10 | 均差及区间 | +0.10 | 均差及区间", rows)
    rows = []
    for k, name in KEYS:
        for m in STRATEGIES:
            e = z[k]["dense"]["scores"][m]
            rows.append([name, LABEL[m], num(e["mean"], 5), num(e["near"], 5),
                         num(e["far"], 5), nums(e["kink"], 5)])
    part("轨迹内逐步评价", "同一时刻发出预测，按每个 50 ms 网格等权平均位置误差。拐点误差为预测与真值的二阶位置差分之差，先算向量再取距离。",
         "分组 | 方法 | 1–20 步 | 1–5 步 | 6–20 步 | 拐点 1 / 5", rows)
    rows = []
    for k, name in KEYS:
        for methods, p in z[k]["dense"]["pairs"].items():
            a, b = methods.split("-")
            rows.append([name, LABEL[a]+"−"+LABEL[b], *(interval(p[i]) for i in
                         ("mean", "near", "k1", "k5")), num(p["mean"]["win"], 2)])
    part("组合的配对差", "单位 mm。预测误差差值及整轨重采样区间，负值有利于前者。",
         "分组 | 方法 | 全段 | 近段 | 第一步拐点 | 第五步拐点 | 全段胜率 %", rows)
    for lo in (0, 10):
        rows = []
        for k, name in KEYS:
            for m in STRATEGIES:
                c = z[k]["dense"]["scores"][m]["curve"]
                rows.append([name, LABEL[m], *(num(x, 4) for x in c[lo:lo+10])])
        part(f"位置误差，第 {lo+1} 到 {lo+10} 步", "仅稠密评价的共同起点。列名为距当前时刻的毫秒数。",
             "分组 | 方法 | "+" | ".join(str(i*50) for i in range(lo+1, lo+11)), rows)
    rows = []
    for d, label in D.items():
        s = z["fruit_"+d]
        for m, title in (("zero_q", "角度置零"), ("zero_dq", "角差置零")):
            a = s["stress"][m]
            rows.append([label, title, num(s["scores"]["aligned"]["mean"][2][0]), num(a["mean"]),
                         interval(a["pair"]), nums(a["pair"]["seeds"])])
    part("冻结水果对齐模型", "置零在标准化后进行，代表用仿真训练均值替代。窗口和权重固定，差值为干预后减干预前。",
         "分组 | 改变通道 | 原始 | 干预 | 均差及区间 | 各种子差", rows)
    for j, typ in (("q", "关节角"), ("dq", "关节角差")):
        rows = []
        for d, label in D.items():
            s = z["fruit_"+d]["shift"][j]
            for r in s["axes"]:
                rows.append([label, r["name"], *(num(r[c], 6) for c in
                             ("fit_mean", "fit_sd", "scale", "p01", "p99", "mean", "sd")),
                             num(r["shift"]), num(r["outside_pct"], 2)])
        part("水果逐轴分布，"+typ, "角度单位 rad。均值偏移按仿真训练尺度计算。越界按训练第 1 到第 99 百分位闭区间计算。",
             "分组 | 轴 | 训练均值 | 训练标准差 | 归一化尺度 | P01 | P99 | 当前均值 | 当前标准差 | 偏移 | 越界 %", rows)
    rows, mix = [], []
    for d, label in D.items():
        s = z["fruit_"+d]["shift"]
        v = s["speed"]
        for tag, a in [("全部", s["overall"]), ("都在范围内", s["joint"]["none"]),
                       ("仅角度高", s["joint"]["q"]), ("仅角差高", s["joint"]["dq"]),
                       ("两者都高", s["joint"]["both"]), ("慢", v["low"]),
                       ("中", v["mid"]), ("快", v["high"])]:
            rows.append([label, tag, a["n"], *(num(a[c]) for c in
                         ("fit_pct", "pct", "ee", "aligned", "q", "dq", "gap", "contribution"))])
        mix.append([label, nums(v["cut"]), num(v["fit_coverage_pct"]), num(v["coverage_pct"]),
                    num(s["overall"]["gap"]), num(v["standardized_gap"]),
                    nums([s[j]["cut"] for j in ("q", "dq")])])
    part("水果关节与运动分层", "仅本表和速度重加权按窗口等权。角度与角差的 12 维标准化均方根分别超过仿真训练 P95 视为高。四个关节分层互斥，速度另分三层。贡献为层内均差乘窗口比例。",
         "来源 | 层 | 窗口 | 训练 % | 当前 % | 末端 | 对齐 | 只加角度 | 只加角差 | 对齐减末端 | 贡献", rows)
    part("水果速度重加权", "速度用过去 50 ms 两侧较大位移 mm 表示。按训练三分位分箱，在两组均有样本的档内按仿真训练比例重加权。保留覆盖率。",
         "来源 | 两个切点 | 训练覆盖 % | 当前覆盖 % | 窗口均差 | 重加权后 | 角度 / 角差 P95", mix)
    probe = read(DATA/"probe.json")
    check(probe["source"] == digest(ROOT/"src/probe06.py") and
          probe["results"] == digest(DATA/"results.json"), "offset probe snapshot")
    rows = []
    for d, result in probe["domains"].items():
        for m, trials in result.items():
            for tag, label in (("all", "全部"), ("r2", "R2"), ("r6", "R6"),
                               ("both", "R2 与 R6"), ("rest", "其余十轴")):
                v = trials["trials"][tag]
                rows.append([D[d], LABEL[m], label, num(trials["base"]), num(v["mean"]),
                             interval(v["pair"]), nums(v["pair"]["seeds"])])
    part("事后补查水果关节均值偏移", "在仿真复核加入均值差，在真机复核减去均值差。差值由水果真机补充组与仿真训练组的均值计算。只改变指定的当前角度列，结果为十步位置误差，配对差为改变后减改变前。用于诊断，未纳入主方案。",
         "分组 | 冻结网络 | 改变列 | 原始 | 改变后 | 均差及区间 | 各种子差", rows)
    return "\n\n".join(body)+"\n"


def trajectory(z):
    # Small multiples on a common time grid for the first 10 steps.
    colors = dict(hard="#07776c", blend="#ba5422", model="#445577")
    svg = ['<svg viewBox="0 0 860 286" role="img" aria-label="组合与单独模型的位置误差差值">']
    for i, m in enumerate(("hard", "blend")):
        svg.append(f'<path d="M{35+i*235} 13h25" stroke="{colors[m]}" stroke-width="3"/>'
                   f'<text x="{68+i*235}" y="18">{LABEL[m]}减模型</text>')
    for i, (t, name) in enumerate(T.items()):
        u = z[t+"_real_check"]["dense"]["scores"]
        seq = {m: [x-y for x, y in zip(u[m]["curve"][:10], u["model"]["curve"][:10])]
               for m in ("blend", "hard")}
        x0 = 43+284*i
        top = max(.1, max(abs(v) for g in seq.values() for v in g))*1.14
        svg.append(f'<text x="{x0+108}" y="50" text-anchor="middle" class="name">{name}</text>')
        for j in (-1, 0, 1):
            y = 150-78*j
            svg.append(f'<path d="M{x0} {y}h216" stroke="#adbfbe"/>'
                       f'<text x="{x0-4}" y="{y+4}" text-anchor="end" style="font-size:12px">{j*top:.2f}</text>')
        for j in (0, 2, 4, 6, 9):
            svg.append(f'<text x="{x0+j*24}" y="257" text-anchor="middle">{(j+1)*50}</text>')
        for m, curve in seq.items():
            pts = [(x0+j*24, 150-v*78/top) for j, v in enumerate(curve)]
            path = " ".join(f"{x},{y:.2f}" for x, y in pts)
            svg.append(f'<polyline points="{path}" stroke="{colors[m]}" stroke-width="2.3" fill="none"/>')
            for j, (x, y) in enumerate(pts):
                svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="3" fill="{colors[m]}">'
                           f'<title>{name} {LABEL[m]} / {(j+1)*50} ms / {curve[j]:+.4f} mm</title></circle>')
    return ('<figure><figcaption>切换前后的增益 · 真机复核</figcaption>'+"".join(svg)+
            '</svg><small>横轴为 ms，纵轴为差值 mm，各面板量程不同。零线下方代表优于模型。第十步起两种组合均与模型相同。</small></figure>')


def figures(z):
    def pos(k, m):
        return z[k]["scores"][m]["mean"][2][0]
    f = {"curve": trajectory(z)}
    f["jaw"] = bars("当前夹爪处理与十步位置误差", ["原值", "相对初值", "遮蔽"],
                    [(name, [pos(t+"_real_check", m) for m in ("raw", "relative", "mask")])
                     for t, name in T.items()], "真机复核，仅末端输入，单位 mm。")
    f["stress"] = bars("按钮首帧参考出错时的十步位置误差", ["−0.10", "原始", "+0.10"],
        [(LABEL[m], [z["buttons_real_check"]["stress"][m+"_reference_-0.1"]["mean"],
                     pos("buttons_real_check", m),
                     z["buttons_real_check"]["stress"][m+"_reference_0.1"]["mean"]])
         for m in ("raw", "relative", "mask")], "仅改变首帧夹爪参考值，两侧同方向。合成扰动，真机复核，单位 mm。")
    f["near"] = bars("前五步平均位置误差", [LABEL[m] for m in STRATEGIES],
        [(name, [z[t+"_real_check"]["dense"]["scores"][m]["near"] for m in STRATEGIES])
         for t, name in T.items()], "稠密评价的真机复核起点，50–250 ms 每步等权，单位 mm。")
    f["fruit"] = bars("水果任务 · 关节通道拆分", ["仅末端", "加角度", "加角差", "角度与角差"],
        [(name, [pos("fruit_"+d, m) for m in ("raw", "q", "dq", "aligned")])
         for d, name in D.items()], "均保持当前夹爪原值，分别从头训练。十步位置误差，单位 mm。")
    return f


def render(z, appendix):
    source = (DIR/"Sim_V0.6.md").read_text(encoding="utf8")
    check(len(re.findall(r"^## [1-6]　", source, re.M)) == 6 and "(tables06.md)" in source, "sections")
    charts = figures(z)
    for key in charts:
        token = "<!-- fig:"+key+" -->"
        check(source.count(token) == 1, "figure "+key)
        source = source.replace(token, "CHART"+key)
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    main = md.render(source).replace('href="tables06.md"', 'href="#tables"')
    for key, svg in charts.items():
        main = main.replace("<p>CHART"+key+"</p>", svg)
    body = ('<nav id="top"><b>MANIPARENA　/　SIM V0.6</b><a href="#study">分任务预测</a>'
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
            '<title>Sim V0.6 · 分任务适配与时域组合</title><style>'+style+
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
    path = DIR/"tables06.md"
    if opts.write_tables:
        publish(path, appendix)
    check(path.read_text(encoding="utf8") == appendix, "table mismatch")
    html = render(z, appendix)
    dest = DIR/"Sim_V0.6.html"
    if opts.check:
        check(html == dest.read_text(encoding="utf8"), "HTML mismatch")
    else:
        publish(dest, html)
    print("OK 5 figures,", html.count("<table>"), "tables, six sections and validated model pairs")
