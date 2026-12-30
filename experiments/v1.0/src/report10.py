"""Render aggregate tables and an offline illustrated copy after trace verification."""
import argparse
import re
import numpy as np
from markdown_it import MarkdownIt
from base10 import CFG, CONFIG, DATA, TOP, check, digest, read, publish, stamp, training
from freeze10 import frozen
from report02 import style
from report03 import bars

DIR = TOP/"reports/v1.0"
T = dict(blocks="积木", fruit="水果", buttons="按钮")
C = dict(clean="主起点", pulse="人工扰动", alternate="第二起点", warm="初速回填")
M = dict(one="单包", smooth="接续", linear_goal="线性引导", blind="去目标",
         guided="目标头", reflect="反向目标")
K = dict(mean="整秒均值", end="末点", residual="恢复残差")


def n(x):
    return f"{x:.3f}"


def nums(v):
    return " / ".join(n(x) for x in v)


def inspect():
    frozen()
    a = read(DATA/"summary.json")
    check(a["src"] == stamp("run", "control", "freeze", "verify", "train") and
          a["scores"] == digest(DATA/"scored.jsonl") and a["config"] == digest(CONFIG)
          and a["manifest"] == digest(DATA/"frozen.json"), "outdated scores")
    for q in a["tasks"].values():
        for p, h in q["shards"].items():
            check(digest(DATA/p) == h, "changed record")
    return a["tasks"]


def tables(z):
    out = ["# Sim V1.0　执行、对照与复核明细",
           "位置与误差单位 mm。主起点与补充起点来自同一批整轨，条件间保持配对。每组使用 7 个种子，依次为 261270–261276。"]
    def add(name, note, header, rows):
        grid = ["| "+header+" |", "|"+"---|"*(header.count("|")+1)]
        for row in rows:
            check(len(row) == header.count("|")+1, name)
            grid.append("| "+" | ".join(map(str, row))+" |")
        out.extend(["## "+name, note, "\n".join(grid)])
    rows = []
    for t, name in T.items():
        for m in CFG["heads"]:
            vals = [training(t, s)["models"][m] for s in CFG["seeds"]]
            rows.append([name, M[m], z[t]["fit_n"], vals[0]["parameters"],
                         nums([v["loss"][-1] for v in vals])])
    add("训练", "每模型 2,400 步、每批 256。末段损失为最后 400 步的平均值，无量纲。",
        "任务 | 模型 | 每种子训练窗口 | 参数 | 逐种子末段损失", rows)
    for case, label in C.items():
        rows = []
        for t, task in T.items():
            for m in CFG["cases"][case]:
                q = z[t]["sets"][case][m]
                rows.append([task, M[m], q["count"]]+[n(q[i]) for i in
                    ("mean", "half", "end", "late", "follow", "goal", "to_goal", "d2")])
        add(label+"执行结果", "均值为 30 拍平均。末段取末十拍。跟随是执行相对名义指令的误差。目标偏差为初始预测目标与示范终点的距离。距目标为执行末点与初始目标的距离。二阶差分先取片段内 P95 再等权平均。",
            "任务 | 方案 | 运行数 | 均值 | 半秒 | 末点 | 末段 | 跟随 | 目标偏差 | 距目标 | 指令二阶差分", rows)
    rows = []
    for t, task in T.items():
        for m in M:
            q = z[t]["sets"]["pulse"][m]
            clean = z[t]["sets"]["clean"][m]
            rows.append([task, M[m], q["count"], n(q["arrival"]), n(q["residual"]),
                         n(q["mean"]-clean["mean"]), n(q["end"]-clean["end"])])
    add("人工扰动与同条件无扰动对照", "拍 8 和末十拍比较受扰与无扰动执行位置。最后两列相对示范的误差均取受扰减无扰。",
        "任务 | 方法 | 配对数 | 第 8 拍 | 末十拍残差 | 均值变化 | 末点变化", rows)
    for c, label in C.items():
        rows = []
        for t, task in T.items():
            for k, pairs in z[t]["paired"][c].items():
                for m, v in pairs.items():
                    rows.append([task, K[k], M[m], n(v["b"]), n(v["a"]), n(v["diff"]), nums(v["ci"]),
                                 v["seed_win"], f'{v["better"]}/{v["equal"]}/{v["worse"]}', nums(v["seeds"])])
        add(label+"配对差", "目标头减各基准，负值有利。用 4,000 次重采样计算 95% 区间。逐轨先平均种子。改善、持平、退化以未舍入差值计。",
            "任务 | 指标 | 基准 | 基准值 | 目标头 | 差 | 95% 区间 | 改善种子 | 轨迹好/平/差 | 逐种子差", rows)
    rows = []
    for t, task in T.items():
        for c, label in C.items():
            for m in CFG["cases"][c]:
                v = z[t]["sets"][c][m]
                rows.append([task, label, M[m], v["calls"], n(v["median_ms"]), n(v["p95_ms"]),
                             f'{v["ik"]}/{30*v["count"]}', f'{v["caps"]}/{v["calls"]-v["count"]}'
                             if m in ("blind", "guided", "reflect", "linear_goal") else "—"])
    add("CPU 时间与规则干预", "仅计 Python 策略回调，含归一化和模型计算。逆运动学触限按控制拍计，残差达限按后续更新次数计。单次更新任一侧超过 49.999 mm 即计一次。横线为该方法无纠偏头或引导规则。",
        "任务 | 工况 | 方案 | 回调次数 | 中位 ms | P95 ms | IK 触限/拍 | 残差达限/更新", rows)
    rows = []
    for t, task in T.items():
        d = z[t]["diagnosis"]
        rows.append([task, z[t]["n"], n(d["median"]), d["low_n"], n(d["low"]), n(d["high"]),
                     n(d["best"]), n(d["worst"])])
    add("事后目标质量诊断", "按每轨七种子平均初始目标误差的任务内中位数切分，低组含边界。各列为目标头减去屏蔽目标的对照的整秒位置误差差值。分层使用评分真值，仅供事后解释。",
        "任务 | 轨迹 | 中位数 | 低组轨迹 | 低组差 | 高组差 | 最佳轨迹差 | 最差轨迹差", rows)
    return "\n\n".join(out)+"\n\n[返回主报告](V10.md)\n"


def forest(z):
    rows = [(t, m, z[t]["paired"]["clean"]["mean"][m]) for t in T for m in ("blind", "smooth", "one")]
    unit = np.ceil(max(abs(v) for _, _, a in rows for v in a["ci"])*.55)
    title = "整秒误差差值与 95% 配对区间"
    s = [f'<svg viewBox="0 0 900 398" role="img" aria-label="{title}">']
    for i in range(-2, 3):
        x = 465+133*i
        color = "#415765" if i == 0 else "#cce0dc"
        s.append(f'<text x="{x}" y="25" text-anchor="middle">{i*unit:g}</text>'
                 f'<path d="M{x} 35V390" stroke="{color}"/>')
    for i, (t, m, a) in enumerate(rows):
        left, right, mid = [465+133*v/unit for v in (*a["ci"], a["diff"])]
        y = 54+38*i+10*(i//3)
        color = ("#08786e", "#455D83", "#a64e28")[i % 3]
        s.append(f'<text x="4" y="{y+5}">{T[t]} · 对{M[m]}</text>'
                 f'<path d="M{left} {y}H{right} M{left} {y-5}v10 M{right} {y-5}v10" stroke="{color}" stroke-width="2.5"/>'
                 f'<circle cx="{mid}" cy="{y}" r="5" fill="{color}"/>'
                 f'<text x="777" y="{y+5}">{a["diff"]:+.3f}</text>')
    return (f"<figure><figcaption>{title}</figcaption>"+"".join(s)+
            "</svg><small>单位 mm。左侧表示目标头误差较低。每项均使用相同起点和配对种子。</small></figure>")


def figures(z):
    charts = {"effects": forest(z)}
    for k, title, case, metric, methods in (
            ("clean", "主起点 · 一秒平均位置误差", "clean", "mean", ["linear_goal", "smooth", "blind", "guided"]),
            ("endpoint", "主起点 · 末拍位置误差", "clean", "end", ["linear_goal", "reflect", "blind", "guided"]),
            ("pulse", "人工扰动 · 末十拍恢复残差", "pulse", "residual", ["linear_goal", "smooth", "blind", "guided"]),
            ("alternate", "第二起点 · 一秒平均位置误差", "alternate", "mean", ["smooth", "blind", "guided"])):
        groups = [(task, [z[t]["sets"][case][m][metric] for m in methods]) for t, task in T.items()]
        note = "单位 mm，双臂取较大侧。"
        note += "与各自无扰动轨迹比较。" if case == "pulse" else "与示范位置比较。"
        charts[k] = bars(title, [M[m] for m in methods], groups, note)
    return charts


def render(z, appendix):
    s = (DIR/"V10.md").read_text(encoding="utf8")
    check(len(re.findall("^## [一二三四五六七八]、", s, re.M)) == 8 and "(V10_tables.md)" in s, "sections")
    charts = figures(z)
    for k in charts:
        token = "<!-- fig:"+k+" -->"
        check(s.count(token) == 1, "chart "+k)
        s = s.replace(token, "FIGURE"+k)
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    body = md.render(s).replace('href="V10_tables.md"', 'href="#tables"')
    for k, v in charts.items():
        body = body.replace("<p>FIGURE"+k+"</p>", v)
    extra = md.render(appendix).replace('href="V10.md"', 'href="#study"')
    result = ('<nav id="top"><b>MANIPARENA　/　SIM V1.0</b><a href="#study">目标与纠偏</a>'
              '<a href="#tables">完整明细</a></nav><main><article id="study">'+body+
              '<a href="#top">返回目录 ↑</a></article><article id="tables">'+extra+'</article></main>')
    result = result.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
    for url in re.findall('href="([^"]+)"', result):
        check(url.startswith("#") or (DIR/url).exists(), "link "+url)
    check(result.count("<svg ") == 5 and "FIGURE" not in result, "figures")
    return ('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Sim V1.0 · 目标条件引导与闭环轨迹纠偏</title><style>'+style+
            'nav{flex-wrap:wrap}figure{break-inside:avoid}figcaption{margin-bottom:12px}'
            'td{min-width:66px}svg text{font-variant-numeric:tabular-nums}'
            '@media(max-width:760px){figure{overflow:auto}svg{min-width:700px}}'
            '</style></head><body>'+result+'</body></html>')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    z = inspect()
    detail = tables(z)
    html = render(z, detail)
    for path, body in ((DIR/"V10_tables.md", detail), (DIR/"V10.html", html)):
        if not args.check:
            publish(path, body)
        check(path.read_text(encoding="utf8") == body, "stale "+path.name)
    print("OK", html.count("<svg "), "figures", html.count("<table>"), "tables")
