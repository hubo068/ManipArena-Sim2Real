"""Rebuild aggregate tables and the standalone, internally linked V0.3 HTML report."""
from pathlib import Path
from xml.etree import ElementTree
import argparse
import json
import math
import re
from markdown_it import MarkdownIt
from report02 import style

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "reports"
TASK = {"blocks": "积木", "fruit": "水果", "buttons": "按钮"}
DOM = {"real": "真机", "new": "新版"}
SIDE = {"left": "左", "right": "右"}
JAW = {"raw": "原值", "fixed": "定比", "robust": "双锚点", "quantile": "分位数", "reverse": "反向"}
METHOD = {"window": "窗口", "episode": "整轨", "segment_order": "分段后色序", "order": "色序"}


def check(v, reason):
    if not v:
        raise ValueError(reason)


def data():
    def read(name):
        path = ROOT / "data" / (name+".json")
        check(path.resolve() == path, "linked results")
        z = json.loads(path.read_text(encoding="utf8"))
        json.dumps(z, allow_nan=False)
        return z
    scope = read("scope")
    result = {"scope": scope}
    check(sum(v[0] for v in scope["counts"].values()) == 3206 and
          sum(v[1] for v in scope["counts"].values()) == 1767177, "scope")
    for key in ("coords", "aperture", "jaw", "clock", "sampling", "wrist"):
        d = read(key)
        check(d["partition_sha256"] == scope["partition_sha256"], key)
        result[key] = d["result"]
    for t in TASK:
        for dom in DOM:
            k = t+"_"+dom
            n, frames = scope["counts"][k+"_check"]
            time = result["clock"]["groups"][k]
            check(n == time["episodes"] and frames == time["packets"]*5+n+time["tail_steps"], "clock")
            check(result["jaw"]["tasks"][t]["n_"+dom] == n, "jaw")
            for arm in SIDE:
                name = k+"_"+arm
                c = result["coords"]
                check(c["checks"][name]["episodes"] == n, "coordinate count")
                a = c["all_rows"][name]
                nf, ff = scope["counts"][k+"_fit"]
                check(a["n"] == frames+ff-((n+nf) if dom == "new" else 0), "rows")
                if dom == "new":
                    check(a["below_10um_and_millideg"] == a["n"], "timing result changed")
        samp = result["sampling"]["tasks"][t]
        for key, col in (("new_fit", "fit"), ("real_check", "real_check")):
            n, frames = scope["counts"][t+"_"+key]
            check(samp[col+"_windows"] == frames-5*n, "sampling")
    return result


def fmt(vals, digits=2):
    return " / ".join(f"{v:.{digits}f}" for v in vals)


def tables(d):
    lines = ["# Sim V0.3　标定、时钟与采样复核表", "",
             "所有表由本轮离线汇总重建。每项分位数的统计单位以表前说明为准。"]
    def table(title, note, head, rows):
        lines.extend(["", "## "+title, "", note, "", "| "+head+" |", "|"+"---|"*(1+head.count("|"))])
        for row in rows:
            check(len(row) == 1+head.count("|"), "table width")
            lines.append("| "+" | ".join(map(str, row))+" |")
    keys = [(t+"_"+dom, name+label) for t, name in TASK.items() for dom, label in DOM.items()]
    arms = [(k+"_"+side, name+arm) for k, name in keys for side, arm in SIDE.items()]
    s, c = d["scope"]["counts"], d["coords"]
    table("训练范围内的整轨分组", "每格为轨迹数与状态行数。未使用原验证或盲测轨迹。",
          "任务与来源 | 拟合 | 复核",
          [[name, *(fmt(s[k+"_"+f], 0) for f in ("fit", "check"))] for k, name in keys])
    table("时移扫描", "位置残差 P95，单位 mm。列号为关节行号减末端行号。复核组每轨取 24 个共同内点。",
          "来源与手臂 | −2 | −1 | 0 | +1 | +2",
          [[name, *(f"{c['scan_check'][k][str(i)]['p95'][0]:.6f}" for i in range(-2, 3))]
           for k, name in arms])
    table("原点、旋转与工具偏移", "采用拟合组确定的关节行号，复核组每轨等距取 24 点。前三列和末列均为位置 mm / 旋转 ° 的 P95。反序列为左乘参考姿态逆的旋转误差 P95。",
          "来源与手臂 | 零关节 | 轨迹起点 | 仅工具偏移 | 反序 ° | 轴向加工具偏移",
          [[name, *(fmt(c["checks"][k][j]["p95"], 5) for j in ("zero", "start", "offset_only")),
            f"{c['checks'][k]['body']['p95'][1]:.5f}", fmt(c["checks"][k]["calibrated"]["p95"], 5)]
           for k, name in arms])
    rows = []
    for k, name in arms:
        v = c["all_rows"][k]
        rows.append([name, v["n"], fmt(v["p95"], 6), fmt(v["max"], 6),
                     v["rows_above_1deg"], v["episodes_above_1deg"], v["rows_above_90deg"]])
    table("全量异常核查", "名义几何及对应参考原点，未施加拟合校正。每臂单独统计，左右臂的轨迹数可能重合。每格单位为 mm / °。",
          "来源与手臂 | 行数 | P95 | 最大值 | >1° 行 | 涉及轨迹 | >90° 行", rows)
    rows, triple = [], []
    for k, v in d["wrist"]["results"].items():
        dom, side = k.split("_")
        qc, a = v["check_qc"], v["aligned"]
        name = DOM[dom]+SIDE[side]
        rows.append([name, v["shift"], *(f"{qc['lag_px'][str(i)][0]:.2f}" for i in range(-2, 3))])
        triple.append([name, f"{a['n']} / {qc['tracks']}", *(fmt(z) for z in a["third"]),
                       "是" if v["correction"]["bound_hit"] else "否"])
    table("腕视几何时间差", "列为 q 行号减视频帧号。以拟合组极线残差中位数选偏移，各偏移的复核组中位数用像素表示。",
          "来源 | 选定偏移 | −2 | −1 | 0 | +1 | +2", rows)
    table("第三视图重投影", "并列三种方法在共同可三角化的复核特征轨迹上统计。误差为中位数 / P95，单位像素。触界表示校正量至少一维达到约束的 99.9%。",
          "来源 | 共同可用 / 全部 | 原始 | 只调时间 | 时间与外参 | 触界", triple)
    jaw, ap = d["jaw"], d["aperture"]
    rows, motion = [], []
    for t, name in TASK.items():
        row = jaw["tasks"][t]
        for mode, label in JAW.items():
            m = row["mean"][mode]
            rows.append([name, label, *(f"{m[x]:.4f}" for x in ("w1", "clipped_pct", "outside_real_pct"))])
        for side, arm in SIDE.items():
            v = row["arms"][side]
            for method, tag in (("real", "真机"), ("raw", "新版原值"), ("quantile", "新版分位数")):
                m = v["real_motion"] if method == "real" else v["methods"][method]["motion"]
                motion.append([name+arm, tag, *(f"{x['n']} / {x['median_ms']:.0f}" if x["n"] else "0 / —"
                                             for x in (m["rising"], m["falling"]))])
    table("夹爪读数分布", "真机为目标域。W1 为原始读数单位。超界比例只统计严格越界的值。左右臂分别计算后取均值。",
          "任务 | 映射 | W1 | 输入截断 % | 输出超出真机锚点 %", rows)
    table("双向穿越", "格内为穿越事件数 / 中位耗时 ms。上升下降按数值定义，20% 和 80% 阈值取自同侧真机拟合锚点。",
          "任务与手臂 | 方法 | 上升 | 下降", motion)
    rows = []
    for side, arm in SIDE.items():
        for dom, label in DOM.items():
            for fold, f in (("fit", "拟合"), ("check", "复核")):
                v = ap[side]["quality"][dom+"_"+fold]
                rows.append([label+arm, f, v["videos"], f"{v['n']} / {v['attempted']}",
                             f"{v['spearman']:.3f}", fmt(v["residual"].values())])
    table("腕视指间距", "两指需同时可见。Spearman 秩相关和本域稳健直线绝对残差基于可用帧，按帧汇总。",
          "来源 | 组别 | 视频 | 可用帧 / 抽取帧 | 秩相关 | 中位 / P95 px", rows)
    table("以真机像素关系检验各映射", "将仿真复核帧的夹爪读数经映射后代入真机拟合线，与仿真实测像素间距作差。中位数 / P95，单位像素。",
          "映射 | 左腕 | 右腕",
          [[tag, *(fmt(ap[side]["residual_px"][m].values()) for side in SIDE)] for m, tag in JAW.items()])
    clk = d["clock"]["groups"]
    expanded = keys + [(t+"_new_"+j, name+label) for t, name in TASK.items()
                       for j, label in (("early", "新版前段"), ("late", "新版后段"))]
    table("动作包与插值", "每格为较大侧位置 mm / 相对转角 ° / 夹爪原值的 P95。各指标独立取较大侧。后六行为新版子组。",
          "来源 | 完整包 | 30 Hz 点 | 尾步 | 直接五步 | 往返 | 遮挡奇数帧插值 | 遮挡后保持",
          [[name, *(clk[k][j] for j in ("packets", "ticks", "tail_steps")),
            *(fmt(clk[k][j]["p95"], 5) for j in ("direct5", "roundtrip", "midpoint", "midpoint_hold"))]
           for k, name in expanded])
    table("延迟与夹爪插值", "前三列为插值路径滞后指定时长的位置差 P95，单位 mm。末两列为夹爪往返误差 P95，保持只用于升采样。",
          "来源 | 33.3 ms | 66.7 ms | 100 ms | 线性 | 保持",
          [[name, *(f"{clk[k]['stale'+str(i)]['p95'][0]:.2f}" for i in range(1, 4)),
            *(f"{clk[k][j]['p95'][2]:.6f}" for j in ("roundtrip", "roundtrip_hold_jaw"))]
           for k, name in expanded])
    rows = []
    for t, name in TASK.items():
        for mode, label in METHOD.items():
            z = d["sampling"]["tasks"][t]["methods"][mode]
            rows.append([name, label, *(f"{z[j]:.2f}" for j in
                         ("early_pct", "episode_ess", "expected_episodes", "p95_mm", "w1_mm",
                          "w1_window_ref_mm")), fmt(z["draws"]["w1_mm"])])
    table("分层采样", "有效轨迹数为轨迹概率平方和的倒数。预计覆盖为 1,024 抽的不同轨迹数期望。距离单位均为 mm。最后一列为 32 次抽样的 P05 / P50 / P95。",
          "任务 | 策略 | 前段 % | 有效轨迹 | 预计覆盖 | 位移 P95 | W1 整轨参照 | W1 窗口参照 | 随机抽样 W1", rows)
    return "\n".join(lines)+"\n"

def bars(title, headers, groups, note):
    colors = ["#446287", "#08786e", "#bc5827", "#815395"]
    stride = 25*len(headers)+18
    limit = max(max(vals) for _, vals in groups)
    top = math.ceil(limit*1.05)
    height = 55+len(groups)*stride
    svg = [f'<svg viewBox="0 0 860 {height}" role="img" aria-label="{title}">']
    for j, label in enumerate(headers):
        x = 13+j*(840//len(headers))
        svg.append(f'<rect x="{x}" y="4" width="14" height="14" rx="2" fill="{colors[j]}"/>'
                   f'<text x="{x+22}" y="17">{label}</text>')
    for i in range(5):
        x = 124+155*i
        svg.append(f'<path d="M{x} 51V{height-8}" stroke="#d2dddc"/>'
                   f'<text x="{x}" y="43" text-anchor="middle">{top*i/4:g}</text>')
    for i, (name, values) in enumerate(groups):
        y = 60+i*stride
        svg.append(f'<text x="9" y="{y+12*len(headers)+3}" class="name">{name}</text>')
        for j, val in enumerate(values):
            w = val/top*620
            label = f"{val:.2f}" if val > .01 else f"{val:.5f}"
            svg.append(f'<rect x="124" y="{y+25*j}" width="{max(.4,w):.3f}" height="16" rx="2" '
                       f'fill="{colors[j]}"><title>{name} · {headers[j]} {label}</title></rect>'
                       f'<text x="{132+w:.2f}" y="{y+25*j+13}">{label}</text>')
    raw = "".join(svg)+"</svg>"
    ElementTree.fromstring(raw)
    return f"<figure><figcaption>{title}</figcaption>{raw}<small>{note}</small></figure>"


def figures(d):
    c = d["coords"]["scan_check"]
    a = d["aperture"]
    h = d["clock"]["groups"]
    s = d["sampling"]["tasks"]
    return {
        "lag": bars("同一末端时刻，哪一行关节角更吻合？", ["关节同一行", "关节前一行"],
                    [(tag+dom, [max(c[k+"_"+source+"_"+arm][i]["p95"][0] for arm in SIDE)
                                for i in ("0", "-1")])
                     for k, tag in TASK.items() for source, dom in DOM.items()],
                    "各臂分别计算复核位置残差 P95 后取较大值，单位 mm。极小值用细线显示，精确量级见数字。"),
        "jaw": bars("真机拟合线对仿真指间距的预测误差", ["原值", "定比", "双锚点", "分位数"],
                    [(arm+"腕", [a[side]["residual_px"][m]["median"]
                                for m in ("raw", "fixed", "robust", "quantile")]) for side, arm in SIDE.items()],
                    "复核帧绝对误差中位数，单位像素。预测依赖相机几何，未换算实体间距。"),
        "time": bars("新版示范对 30 Hz 控制延迟的敏感性", ["落后 1 步", "落后 2 步", "落后 3 步"],
                     [(tag, [h[k+"_new"]["stale"+str(i)]["p95"][0] for i in range(1, 4)])
                      for k, tag in TASK.items()], "固定参考轨迹，比较同一时刻的位置差 P95，单位 mm。"),
        "sample": bars("采样策略对五步位移分布的影响", list(METHOD.values()),
                       [(tag, [s[k]["methods"][m]["w1_mm"] for m in METHOD]) for k, tag in TASK.items()],
                       "与真机整轨等权参照的 W1 距离，单位 mm。值小表示五步位移分布更接近。")}


def put(path, body):
    part = path.with_suffix(".part")
    check(path.resolve() == path and part.resolve() == part, "linked output")
    part.write_text(body, encoding="utf8")
    part.replace(path)


def render(d, appendix):
    main = (P/"Sim_V0.3.md").read_text(encoding="utf8")
    check(len(re.findall(r"^## [1-6]　", main, re.M)) == 6 and "(tables03.md)" in main,
          "report sections")
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    for key in figures_keys:
        loc = "<!-- fig:"+key+" -->"
        check(main.count(loc) == 1, "figure location")
        main = main.replace(loc, "FIGURE"+key)
    chart = figures(d)
    article = md.render(main)
    for key, view in chart.items():
        article = article.replace("<p>FIGURE"+key+"</p>", view)
    article = article.replace('href="tables03.md"', 'href="#tables"')
    body = ('<nav id="top"><b>MANIPARENA　/　SIM V0.3</b><a href="#study">四项实验</a>'
            '<a href="#tables">复核表</a></nav><main><article id="study">'+article+
            '<a href="#top">返回目录 ↑</a></article><article id="tables">'+md.render(appendix)+
            '<a href="#top">返回目录 ↑</a></article></main>')
    body = body.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
    check(body.count("<svg ") == 4 and body.count("<table>") >= 17 and "FIGURE" not in body, "render")
    for url in re.findall('href="([^"]+)"', body):
        check(url in ("#top", "#tables", "#study") or url.startswith("https://") or
              (url == "../README.md" and (ROOT/"README.md").is_file()), "report link")
    return ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Sim V0.3 · 坐标、夹爪、时钟与采样</title><style>'+style+
            'nav{flex-wrap:wrap}svg text{font-variant-numeric:tabular-nums}figcaption{margin-bottom:14px}'
            '@media(max-width:700px){figure{overflow:auto}svg{min-width:700px}}'
            '</style></head><body>'+body+'</body></html>')

figures_keys = ("lag", "jaw", "time", "sample")
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-tables", action="store_true")
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    d = data()
    app = tables(d)
    if options.write_tables:
        put(P/"tables03.md", app)
    check(app == (P/"tables03.md").read_text(encoding="utf8"), "appendix differs")
    doc = render(d, app)
    target = P/"Sim_V0.3.html"
    if options.check:
        check(doc == target.read_text(encoding="utf8"), "HTML differs")
    else:
        put(target, doc)
    print("OK", doc.count("<table>"), "tables, four figures, six sections, consistent partition")
