"""Rebuild the public aggregate appendix and local illustrated study."""
import argparse
import re
from markdown_it import MarkdownIt
from base08 import CFG, ROOT, check, conditions, key, publish
from verify08 import audit
from report02 import style
from report03 import bars

DIR = ROOT/"reports"
T = dict(blocks="积木", fruit="水果", buttons="按钮")
D = dict(new_check="仿真复核", real_check="真机复核", real_fit="真机补充")
KEYS = [(t+"_"+d, n+g) for d, g in D.items() for t, n in T.items()]
B = dict(clean="无注入", spike="单帧尖峰", step="持续偏移", chatter="阈值波动", burst="连续缺失")
P = dict(ideal="准时", late="晚一拍", loss="缺包", mixed="混合")
M = {"0": "线性", "2": "接续 100", "5": "接续 250"}
A = dict(normal="过滤", mask="恒遮蔽", hard="硬切换", smooth="滞回渐变")
S = dict(slow="慢", mid="中", fast="快", core="角差常规", tail="角差尾部")
L = dict(xyz="位置", pose="位姿", motion="位姿与运动")
G = dict(all="全部", still="静止", moving="运动", fast="快速")


def num(v, d=3):
    return "—" if v is None else f"{v:.{d}f}"


def nums(values, d=3):
    return " / ".join(num(v, d) for v in values)


def tables(meta, run, out):
    z, r, b = (out[k] for k in ("results", "replay", "buttons"))
    body = ["# Sim V0.8　种子复核、时延回放与覆盖明细",
            "位置 mm，速度 mm/s，关节 rad，夹爪用原读数。横线表示无可用样本。"]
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
        seen = [run["models"][key(t, s, "ee")]["distinct"] for s in CFG["seeds"]]
        rows.append([name, a["episodes"], a["windows"], nums(seen, 0), 7*len(conditions(t)),
                     nums(z[t+"_real_check"]["cuts"])])
    part("训练与分层", "种子 261260 至 261266，分界依次为过去 50 ms 位移的两处分位点和标准化角差 RMS 的 P95。",
         "任务 | 训练轨迹 | 起点 | 各种子抽到的不同起点 | 模型数 | 分界", rows)
    rows = []
    for k, n in KEYS:
        x = z[k]
        for h, a in x["horizons"].items():
            rows.append([n, x["n"], x["windows"], int(h)*50, num(a["b"]), num(a["a"]),
                         num(a["diff"]), nums(a["ci"]), nums(a["episode_ci"]),
                         a["seed_win"], num(a["win"], 2)])
    part("七个新种子", "配对差为 D 减 E。双维度区间重采样种子与整轨，单维度固定种子仅重采样整轨。均为 4,000 次配对自助法的 95% 分位区间。",
         "任务与组 | 轨迹 | 窗口 | ms | E | D | 差 | 双维度 | 单维度 | 胜出种子 | 胜出轨迹 %", rows)
    rows = []
    for k, n in KEYS:
        a = z[k]["horizons"]["10"]
        q = z[k]["pooled"]
        rows.append([n, nums(a["seeds"]), nums(a["loo"]), nums(z[k]["p95"][m] for m in ("ee", "dq")),
                     nums(q["seeds"][-3:]), num(q["diff"]), nums(q["ci"]), q["seed_win"]])
    part("种子敏感性", "半秒位置差。留一范围为七个新种子每次去掉一个后所得均值的最小与最大值。P95 按窗口统计后对新种子等权。旧种子 261250 至 261252。",
         "任务与组 | 新种子逐项 | 留一范围 | E / D P95 | 旧种子逐项 | 十种子均值差 | 双维度 95% | 十种子胜数", rows)
    rows = []
    for k, n in KEYS:
        for s, title in S.items():
            a = z[k]["strata"][s]
            rows.append([n, title, a["n"], a["windows"], num(a["b"]), num(a["a"]),
                         num(a["diff"]), nums(a["ci"]), a["seed_win"]])
    part("半秒分层", "两种独立分层。慢中快按过去位移划分，常规与尾部按角差划分。各层保留有窗口的轨迹。",
         "任务与组 | 层 | 轨迹 | 窗口 | E | D | 差 | 双维度 95% | 胜出种子", rows)
    rows = []
    for k, n in KEYS:
        a = r[k]
        for j, title in P.items():
            h = a["profiles"][j]
            rows.append([n, title, a["packets"], a["ticks"], a["omitted"], h["dropped"],
                         h["joins"], h["stale"], num(h["max_ms"], 2), num(a["limit"])])
    part("送达时钟", "旧包拍数指当前标称包没有生效的控制拍。最大预测年龄从包的观测时刻起算。速度参考为各任务仿真训练位移折算速度的 P99。",
         "任务与组 | 工况 | 发包 | 控制拍 | 尾部余步 | 丢包 | 接续 | 旧包拍数 | 最大年龄 ms | 速度参考", rows)
    for d, label in D.items():
        rows = []
        for t, name in T.items():
            for j, title in P.items():
                for m, method in M.items():
                    a = r[t+"_"+d]["profiles"][j]["methods"][m]
                    rows.append([name, title, method]+[num(a[i]) for i in
                                 ("mean", "p95", "d2", "speed", "above", "lag", "pos", "vel")])
        part(label+"的 30 Hz 回放", "D 模型。均值按整轨等权，分位数按控制拍或接续点计算，再平均七个种子。二阶差分单位 mm，速度单位 mm/s。跟随列为简化一阶响应的平均误差。",
             "任务 | 工况 | 方法 | 均值 | P95 | 二阶 P95 | 速度 P95 | 超参考 % | 跟随 | 接续位置 P95 | 接续速度 P95", rows)
    rows, switch = [], []
    for d, label in D.items():
        for j, title in B.items():
            for m, method in A.items():
                a = b[d][j][m]
                rows.append([label, title, method, num(a["mean"]), num(a["p95"]), a["active_episodes"],
                             a["active_n"], num(a["active"], 5), num(a["active_xyz"]), num(a["jump_p95"])])
                if m in ("hard", "smooth"):
                    switch.append([label, title, method, num(a["trigger_pct"]), num(a["off_pct"]),
                                   num(a["weight"]), a["switches"], num(a["switch_per_k"]),
                                   a["changes"], num(a["gate_p95"])])
    part("按钮夹爪扰动", "四组都做因果过滤。开合指任一侧半秒净变化至少 0.25，按该层有样本的轨迹等权。跳变按同轨相邻预测的绝对位置计算。",
         "数据 | 扰动 | 方式 | 位置 | P95 | 开合轨迹 | 开合窗口 | 开合夹爪误差 | 开合位置 | 跳变 P95", rows)
    part("切换代价", "请求为二值状态。未注入列只统计未注入的窗口。权重为遮蔽模型权重均值。切换项取实际权重变化幅度乘以同窗两模型的位置分歧，仅对变化时刻求 P95。",
         "数据 | 扰动 | 方式 | 请求 % | 未注入请求 % | 权重 | 请求切换 | 每千对 | 权重变化 | 切换项 P95", switch)
    rows, shifts = [], []
    for d, label in D.items():
        s = z["fruit_"+d]["support"]
        for level, title in L.items():
            for g, group in G.items():
                a = s[level][g]
                errors = [nums(a[p][k] for k in ("ee", "dq", "gap")) for p in ("hit", "miss")]
                rows.append([label, title, group, a["total"], a["n"], num(a["pct"], 2),
                             a["distinct"], nums(a["median"]), *errors])
                shifts.append([label, title, group]+[nums(a[m], 4) for m in ("before", "after", "abs_gap")])
    part("水果右臂覆盖", "每轨 32 点，按点等权。候选来自仿真训练池。快速属于运动。误差为双臂较大侧的半秒位置误差，顺序为 E、D、D 减 E。",
         "查询 | 条件 | 子组 | 总数 | 命中 | % | 不同邻居 | 中位 mm / ° | 命中误差 | 未命中误差", rows)
    part("水果匹配前后关节差", "仅在各行命中子集内，匹配前减全训练采样池均值，匹配后减对应邻居。最后一列按最短角回绕。单位 rad。",
         "查询 | 条件 | 子组 | 匹配前 R2 / R6 | 匹配后 R2 / R6 | 绝对差 R2 / R6", shifts)
    return "\n\n".join(body)+"\n"


def intervals(z):
    title = "半秒位置误差差值与 95% 配对区间"
    svg = [f'<svg viewBox="0 0 860 300" role="img" aria-label="{title}">']
    for i in range(-2, 3):
        x = 454+122*i
        color = "#576572" if i == 0 else "#d2dddc"
        svg.append(f'<path d="M{x} 35V288" stroke="{color}"/>'
                   f'<text x="{x}" y="23" text-anchor="middle">{i/2:g}</text>')
    for i, (key, label) in enumerate(KEYS[:6]):
        y = 56+42*i
        a = z[key]["horizons"]["10"]
        lo, hi, mid = [454+244*x for x in (*a["ci"], a["diff"])]
        col = "#08786e" if i < 3 else "#446287"
        svg.append(f'<text x="9" y="{y+5}">{label}</text>'
                   f'<path d="M{lo} {y}H{hi} M{lo} {y-6}v12 M{hi} {y-6}v12" stroke="{col}" stroke-width="2"/>'
                   f'<circle cx="{mid}" cy="{y}" r="5" fill="{col}"/>'
                   f'<text x="749" y="{y+5}">{a["diff"]:+.3f}</text>')
    return (f"<figure><figcaption>{title}</figcaption>"+"".join(svg)+
            "</svg><small>单位 mm，负数表示加入角差后误差下降。对七个新种子与整轨同时重采样。</small></figure>")


def figures(out):
    z, r, b = (out[k] for k in ("results", "replay", "buttons"))
    charts = {"joint": intervals(z)}
    for field, title in (("mean", "混合延迟和缺包下的平均位置误差"), ("d2", "混合工况的位置二阶差分 P95")):
        groups = [(name, [r[t+"_real_check"]["profiles"]["mixed"]["methods"][m][field] for m in M])
                  for t, name in T.items()]
        charts[field] = bars(title, list(M.values()), groups,
                             "真机示范，D 模型。位置以 mm 计，接续时长以 ms 计。")
    groups = [(B[j], [b["real_check"][j][m]["mean"] for m in A]) for j in ("clean", "step", "chatter")]
    charts["fault"] = bars("按钮半秒位置误差", list(A.values()), groups,
                           "真机复核，单位 mm。遮蔽保留近期夹爪变化量。")
    groups = [(name, [z["fruit_"+d]["support"][m]["all"]["pct"] for m in L]) for d, name in D.items()]
    charts["pose"] = bars("水果右臂的仿真训练样本覆盖率", list(L.values()), groups,
                          "单位 %。依次增加旋转角度和运动条件，允许重复匹配。")
    return charts


def render(z, appendix):
    source = (DIR/"Sim_V0.8.md").read_text(encoding="utf8")
    check(len(re.findall(r"^## [1-6]　", source, re.M)) == 6 and "(tables08.md)" in source, "sections")
    charts = figures(z)
    for key in charts:
        token = "<!-- fig:"+key+" -->"
        check(source.count(token) == 1, "figure "+key)
        source = source.replace(token, "CHART"+key)
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    main = md.render(source).replace('href="tables08.md"', 'href="#tables"')
    for key, svg in charts.items():
        main = main.replace("<p>CHART"+key+"</p>", svg)
    body = ('<nav id="top"><b>MANIPARENA　/　SIM V0.8</b><a href="#study">回放与稳定性</a>'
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
            '<title>Sim V0.8 · 角差复核与延迟回放</title><style>'+style+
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
    path = DIR/"tables08.md"
    if opts.write_tables:
        publish(path, appendix)
    check(path.read_text(encoding="utf8") == appendix, "table mismatch")
    html = render(z, appendix)
    dest = DIR/"Sim_V0.8.html"
    if opts.check:
        check(html == dest.read_text(encoding="utf8"), "HTML mismatch")
    else:
        publish(dest, html)
    print("OK 5 figures,", html.count("<table>"), "tables, six sections and validated model pairs")
