"""V1.3 paired estimates, tables and checked SVG graphics."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"v1.1/src"))
from report11 import TASK, CASE, audit_tables, check, interval, num, read, result_text, table

SOURCE = dict(d="原 D", visual="视觉残差", fused="置信度融合")
CTRL = dict(linear_goal="线性引导", blind="不读置信度", adaptive="自适应")
COUNTS = dict(blocks=(72,99,32), fruit=(129,100,56), buttons=(107,132,47))
DOMAINS = dict(real="真机示范", sim="仿真示范")
GOAL = dict(fusion=("fused","d"), visual=("fused","visual"), visual_d=("visual","d"))
CONTROL = dict(tracking=("clean","mean","linear_goal","无扰跟踪"),
               adaptation=("clean","mean","blind","无扰跟踪"),
               recovery=("pulse","residual","linear_goal","恢复残差"),
               adaptation_recovery=("pulse","residual","blind","恢复残差"),
               pulse=("pulse","mean","linear_goal","受扰跟踪"),
               adaptation_pulse=("pulse","mean","blind","受扰跟踪"))
PRIMARY = dict(reliability="Brier 分数 · 置信度−训练先验", fusion="目标误差 · 融合−原 D",
               visual="目标误差 · 融合−视觉残差", tracking="无扰跟踪 · 自适应−线性引导",
               recovery="恢复残差 · 自适应−线性引导", adaptation="无扰跟踪 · 自适应−不读置信度")
PAIRS = {}
for prefix, label in (("", "真机"), ("sim_", "仿真")):
    PAIRS[prefix+"reliability"] = label+" Brier · 置信度−训练先验"
    for key, (a,b) in GOAL.items():
        PAIRS[prefix+key] = label+"目标 · "+SOURCE[a]+"−"+SOURCE[b]
for s, name in SOURCE.items():
    for key, (_, _, base, label) in CONTROL.items():
        PAIRS[key+("" if s=="fused" else "_"+s)] = name+label+" · 自适应−"+CTRL[base]
for key, label in (("tracking","无扰跟踪"),("recovery","恢复残差")):
    for pair, (a,b) in GOAL.items():
        PAIRS["linear_"+key+"_"+pair] = "线性"+label+" · "+SOURCE[a]+"−"+SOURCE[b]


def branches():
    for s in SOURCE:
        for c in CTRL:
            yield s,c


def verify_calibration(z, n):
    bins = z["bins"]
    check(len(bins) == 5 and sum(b["n"] for b in bins) == n, "calibration denominator")
    for i, b in enumerate(bins):
        check(b["n"] >= 0, "negative bin")
        if b["n"]:
            check(0 <= b["rate"] <= 1 and 0 <= b["mean_p"] <= 1 and
                  i/5-1e-7 <= b["mean_p"] <= (i+1)/5+1e-7, "calibration range")
        else:
            check(b["mean_p"] is None and b["rate"] is None, "empty bin")
    for key in ("prior","mean_p","rate","brier","prior_brier","ece"):
        check(0 <= z[key] <= 1, "invalid probability or score")
    for key in ("mean_p","rate"):
        check(abs(sum(b["n"]*b[key] for b in bins if b["n"])/n-z[key]) < 1e-7,
              "calibration average")
    ece = sum(b["n"]*abs(b["mean_p"]-b["rate"]) for b in bins if b["n"])/n
    check(abs(ece-z["ece"]) < 1e-7, "calibration error")


def verify(doc):
    check(set(doc["tasks"]) == set(TASK) and set(doc["decisions"]) == set(PRIMARY), "coverage")
    for t, v in doc["tasks"].items():
        check(tuple(v[k] for k in ("real_n","sim_n","loop_n")) == COUNTS[t], "populations")
        for s, c in branches():
            for row in CASE:
                check(v["sets"][s][c][row]["count"] == v["loop_n"]*7, "branch denominator")
        p = v["paired"]
        check(set(p) == set(PAIRS), "contrast coverage")
        def confirm(k, expected, n):
            r = p[k]
            check(len(r["seeds"]) == 7 and sum(x < 0 for x in r["seeds"]) == r["seed_win"],
                  "seed count")
            check(r["better"]+r["equal"]+r["worse"] == n, "paired count")
            check(abs(expected-r["diff"]) < 1e-7, "paired sign or aggregation")
            interval(r)
        for dom, prefix in (("real",""),("sim","sim_")):
            n = v[dom+"_n"]
            z = v["calibration"][dom]
            verify_calibration(z, n*7)
            confirm(prefix+"reliability", z["brier"]-z["prior_brier"], n)
            for key,(a,b) in GOAL.items():
                confirm(prefix+key, v["goals"][dom][a]-v["goals"][dom][b], n)
        for s in SOURCE:
            for key, (case, metric, base, _) in CONTROL.items():
                d = v["sets"][s]
                confirm(key+("" if s=="fused" else "_"+s),
                        d["adaptive"][case][metric]-d[base][case][metric], v["loop_n"])
        for key in ("tracking","recovery"):
            case, metric, c, _ = CONTROL[key]
            for pair,(a,b) in GOAL.items():
                confirm("linear_"+key+"_"+pair,
                        v["sets"][a][c][case][metric]-v["sets"][b][c][case][metric], v["loop_n"])
    for k in PRIMARY:
        passed = all(v["paired"][k]["ci"][1] < 0 for v in doc["tasks"].values())
        check(doc["decisions"][k] is passed, k+" verdict")


def matrix(tasks, case):
    fields = ("mean", "end", "follow", "p95") if case == "clean" else (
        "mean", "follow", "arrival", "residual")
    header = ("相对示范均值|末拍|相对指令|轨迹 P95" if case == "clean" else
              "相对示范均值|相对指令|第 8 拍偏移|末十拍残差")
    rows = []
    for t, name in TASK.items():
        for s, c in branches():
            r = tasks[t]["sets"][s][c][case]
            rows.append([name, SOURCE[s], CTRL[c], r["count"], *(num(r[k]) for k in fields)])
    return table("任务|目标|控制|次数|"+header, rows)


def study(doc, training):
    verify(doc)
    tasks = doc["tasks"]
    verdict = {k: "支持" if passed else "未获支持" for k,passed in doc["decisions"].items()}
    pairs, goals, cal, controls, line = [], [], [], [], []
    for t,name in TASK.items():
        v = tasks[t]
        p = v["paired"]
        for k, label in PRIMARY.items():
            r = p[k]
            pairs.append([name, label, interval(r), f'{r["seed_win"]}/7',
                          f'{r["better"]}/{r["equal"]}/{r["worse"]}'])
        for d,label in DOMAINS.items():
            z = v["calibration"][d]
            cal.append([name,label,v[d+"_n"]*7,*(f'{z[k]:.5f}' for k in
                        ("mean_p","rate","brier","prior_brier","ece"))])
            goals.append([name,label,v[d+"_n"],*(num(v["goals"][d][s]) for s in SOURCE)])
        for s,label in SOURCE.items():
            tag = "" if s=="fused" else "_"+s
            controls.append([name,label,*(interval(p[k+tag]) for k in
                             ("tracking","recovery","adaptation","adaptation_recovery"))])
        for pair,(x,y) in GOAL.items():
            line.append([name,SOURCE[x]+"−"+SOURCE[y],
                         *(interval(p["linear_"+k+"_"+pair]) for k in ("tracking","recovery"))])

    def changes(k):
        return "、".join(num(tasks[t]["paired"][k]["diff"], True) for t in TASK)

    text = [
        "# Sim V1.3｜视觉目标可信度估计与自适应残差纠偏",
        "积木颜色匹配、水果入篮、顺序按钮　｜　A10 CPU　｜　离线示范与独立 MuJoCo",
        "## 摘要",
        "**视觉可信度**　置信度预测的是视觉目标比原 D 更接近一秒示范末点的概率。"
        "用真机示范复核预测，相对训练先验的 Brier 分数为"+result_text(tasks,"reliability")+"。"
        "置信度融合的目标误差相对原 D 为"+result_text(tasks,"fusion")+"，相对视觉残差为"+
        result_text(tasks,"visual")+"。",
        "**闭环纠偏**　固定融合目标，按积木、水果、按钮顺序，自适应纠偏相对线性引导的无扰跟踪误差变化为 "+
        changes("tracking")+" mm，扰动恢复残差变化为 "+changes("recovery")+
        " mm。负值表示误差降低。跟踪与恢复用不同参考轨迹，分别判定。",
        "**范围**　34,902 项评分，63 个新网络。真机示范提供起点和评分参考。"
        "仅在独立 MuJoCo 中执行一秒无接触片段。没有官方仿真整局或真机执行证据，不能推算任务成功率。",
        "[配对统计与置信度分箱](V13_tables.md) · [冻结协议](../../experiments/v1.3/PROTOCOL.md)"
        " · [复现说明](../../experiments/v1.3/README.md)",
        "## 一、实验目的",
        "[V1.2](../v1.2/V12.md) 中，物体候选在水果任务上优于单帧，但仍落后于原 D。"
        "本轮检验能否根据启动时的信息识别视觉有益的起点，按置信度缩放视觉修正。"
        "随后固定同一目标，检验把置信度交给纠偏器，能否改善示范跟踪和扰动恢复。",
        "## 二、整体结论",
        "三任务配对 95% 区间上界都严格小于零，才支持对应假设。各项单独判定。"
        "区间全负称改善，全正称退化。前三项使用真机示范，后三项固定融合目标，在独立闭环中比较。",
        table("问题与差值方向|跨三任务判定|分任务实测",
              [[label,verdict[k],result_text(tasks,k)] for k,label in PRIMARY.items()]),
        "## 三、实验方法",
        "### 1. 数据与预算",
        "沿用整轨分区。每个任务有 96 条仿真拟合轨迹，每轨 64 个起点。"
        "冻结在其中 64 轨上学得的 V1.2 视觉网络。另 32 轨按顺序交替分给可信度估计和控制训练，各 16 轨。"
        "原 45 条验证和 45 条盲测均封存。缺少独立根布局标识，不能据此判断未见布局表现。",
        "每任务七个种子 261270–261276。每种子训练可信度模型 800 步、两种纠偏器各 2,000 步。"
        "合计 100,800 次参数更新，批量 256，AdamW，学习率 0.001，权重衰减 0.0001。"
        "两种纠偏器共享初始化、批次、12 mm 标准差的平移扰动及监督标签。只用最终权重。",
        "### 2. 三种目标和置信度",
        "原 D 根据本体信息预测一秒后的双臂末端位置。视觉残差方案对单帧、多帧和物体候选的三组修正等权平均，"
        "得到视觉目标 V。置信度融合采用 D + p × (V − D)。三种方案只在起点确定目标，之后不读取未来示范。",
        "每臂计算 D 位移长度、视觉修正长度、候选分歧的均方根及位移和修正的方向余弦。"
        "加上三个视觉网络输入的截断比例与物体候选占比，共 12 个特征。按拟合统计标准化并截断到 ±3。"
        "用逻辑回归和二元交叉熵估计 p。仅当 V 相对示范的双臂最大末点误差严格小于 D 时，训练标签为 1。",
        "### 3. 控制与扰动",
        "第一包沿用 D，后三次更新读取实际执行状态。线性引导按剩余包数分配目标位移。"
        "两种纠偏器均为 68→64→64→6 的 SiLU 网络，以 Smooth L1 学习相对线性引导的五步位置残差。"
        "不读置信度的网络将末槽置零。自适应网络对视觉和融合目标输入 2p−1，对 D 也置零。"
        "两组独立训练，故即使给定 D 时末槽相同，两者参数也可能不同。叠加残差后保留每臂 50 mm 修正限幅。",
        "观测 20 Hz，控制 30 Hz，积分 300 Hz。第 5–8 拍给双臂施加沿世界 y 轴反向的 20 mm 指令扰动。"
        "每拍取两臂三维欧氏距离的较大值。无扰跟踪取相对示范的 30 拍均值。恢复取受扰执行相对自身无扰轨迹的末十拍平均距离。",
        "### 4. 分母与统计",
        "离线每轨一个起点，331 条仿真留出与 308 条真机训练范围内的复核轨迹，"
        "三种目标共 13,419 项末点误差，另计 4,473 项 Brier 分数。"
        "闭环沿用 V1.2 预选的积木 32 轨、水果 56 轨、按钮 47 轨。每轨三种目标 × 三种控制 × 两种工况 × 七种子，"
        "共 17,010 个分支。84 次历史复现和 4 次预试另计。"
        "整轨与种子等权，用 261283 独立重抽这两个维度 4,000 次，报告百分位区间。"
        "先算差再舍入，判定使用未舍入值。未校正多重比较。",
        "## 四、实验结果",
        "### 1. 主假设",
        "Brier 分数无量纲，其余为 mm。差值均为前者减后者。逐轨好、平、差取七种子平均差的符号。",
        table("任务|对照|配对差 [95% 区间]|改善种子|轨迹好/平/差", pairs),
        "<!-- plots -->",
        "### 2. 概率校准与目标估计",
        "每个起点、每个种子计一次。实际占优率为视觉目标比原 D 误差小的比例。"
        "Brier 分数为预测概率与二元标签之差的平方均值。先验列使用拟合时的标签比例作恒定预测。"
        "ECE 把七个种子的样本按概率等宽分成五箱，再按箱内样本数加权平均预测概率与实际占优率的绝对差。"
        "两种误差越低越好，详见附表。",
        table("任务|来源|样本数|平均 p|实际占优率|Brier|先验 Brier|ECE", cal),
        "下表为预测目标相对示范一秒末点的平均误差，单位 mm，每轨七个种子。两域轨迹没有一一配对。",
        table("任务|来源|整轨|原 D|视觉残差|置信度融合",goals),
        "### 3. 固定控制器或固定目标",
        "固定线性引导，比较三种目标。单位 mm，方括号为配对 95% 区间。"
        "分母为同任务的闭环子集与七种子，下同。",
        table("任务|目标差值方向|无扰跟踪|恢复残差",line),
        "固定每一种目标，比较自适应纠偏与两种基线。所有列均以自适应减去列出的基线。",
        table("任务|目标|跟踪减线性|恢复减线性|跟踪减不读置信度|恢复减不读置信度",controls),
        "### 4. 无扰动逐组结果",
        "示范和名义指令误差分别取 30 拍均值，末拍相对示范。轨迹 P95 先按轨平均七个种子再跨轨取分位数。单位 mm。",
        matrix(tasks,"clean"),
        "### 5. 受扰逐组结果",
        "前两项取 30 拍均值。第 8 拍偏移和恢复残差相对各自的无扰执行，单位 mm。"
        "残差更小表示更接近原轨迹，不能据此推算恢复时间。",
        matrix(tasks,"pulse"),
        "## 五、问题分析",
        "**实测**　相对训练先验，仿真示范的 Brier 分数为"+result_text(tasks,"sim_reliability")+
        "。在融合目标下，自适应纠偏相对不读置信度的控制器，无扰跟踪"+result_text(tasks,"adaptation")+
        "，恢复残差"+result_text(tasks,"adaptation_recovery")+"。",
        "**推断**　p 衡量视觉目标胜过 D 的概率。它没有描述两者误差差距的大小，"
        "因此概率校准良好也不能保证按 p 融合会减小末点误差。跟踪和恢复分别相对示范和自身无扰执行，两个指标可以呈现不同方向。",
        "**待验证假设**　图像分布变化可能改变置信度的校准。训练时平移扰动也可能不足以覆盖实际受扰状态。"
        "两项均需独立对照，当前结果无法确认因果关系。",
        "## 六、下一步计划",
        "保留原 D 和线性引导。先在仿真训练范围内分开建模视觉占优概率与误差差距，再用固定目标检验扰动幅度和方向的影响。"
        "继续将示范复核、局部反馈和整局评测分开报告。",
        "评分清单 SHA-256 为 "+doc["score_sha256"]+"。"
    ]
    return "\n\n".join(text)+"\n"


def appendix(doc, training, models):
    check(training["heads"] == 63 and training["steps"] == 100800, "budget")
    losses, pairs, timed, examples, bins = [], [], [], [], []
    for t, label in TASK.items():
        a = doc["tasks"][t]
        for k in ("confidence","blind","adaptive"):
            steps, n = (800,13) if k == "confidence" else (2000,8966)
            vals = [models[t,i]["models"][k] for i in doc["seeds"]]
            check(all(v["parameters"] == n and v["steps"] == steps and
                      len(v["loss"]) == steps//400 for v in vals), "training records")
            losses.append([label, "置信度" if k == "confidence" else CTRL[k], n, steps,
                           " / ".join(f'{v["loss"][-1]:.5f}' for v in vals)])
        for dom,name in DOMAINS.items():
            for j,b in enumerate(a["calibration"][dom]["bins"]):
                band = f"[{j/5:.1f}, {(j+1)/5:.1f}" + ("]" if j==4 else ")")
                bins.append([label, name, band, b["n"],
                             *(num(b[k]) if b["n"] else "—" for k in ("mean_p","rate"))])
        for k, title in PAIRS.items():
            z = a["paired"][k]
            pairs.append([label,title,interval(z),f'{z["seed_win"]}/7',
                          " / ".join(num(x,True) for x in z["seeds"]),
                          num(z["best"],True)+" / "+num(z["worst"],True)])
        for s,c in branches():
            ex = a["example"]
            examples.append([label,SOURCE[s],CTRL[c],num(ex["goals"][s]),
                             *(num(ex["sets"][s][c][k]) for k in ("clean","pulse","residual"))])
            for k in CASE:
                d = a["sets"][s][c][k]
                n = d["count"]
                timed.append([label,SOURCE[s],CTRL[c],CASE[k],num(d["p95_ms"]),
                              f'{d["ik"]}/{n*30}',f'{d["caps"]}/{n*3}'])
    return "\n\n".join([
        "# Sim V1.3｜配对统计与训练记录",
        "## 预算与训练",
        "七个种子依次为 261270–261276，末段为终点之前最后 400 步的平均损失，无量纲。",
        table("任务|网络|参数量|步数|逐种子末段损失",losses),
        "## 概率分箱",
        "置信度由低到高，空箱记为横线。样本数为轨迹数乘种子数。实际占优率按视觉目标严格优于原 D 计。",
        table("任务|来源|置信度区间|样本数|平均 p|实际占优率",bins),
        "## 配对差",
        "Brier 分数无量纲，其余单位 mm。积木、水果、按钮的仿真、真机示范及闭环分母依次为 99/72/32、100/129/56、132/107/47 轨，各七种子。"
        "目标与 Brier 分数用对应域全量示范，控制指标仅用闭环子集。"
        "极值取逐轨七种子平均差。负差表示前者误差更小。",
        table("任务|比较|配对差 [95% 区间]|改善种子|逐种子差|最小 / 最大单轨差",pairs),
        "## 同起点实例",
        "每任务按冻结顺序取首个闭环起点和首种子，每格一个执行结果，单位 mm。未按成绩筛选。"
        "跟踪相对示范，恢复相对自身无扰轨迹。",
        table("任务|目标|控制|估计误差|无扰跟踪|受扰跟踪|恢复残差",examples),
        "## 回调与干预",
        "每次执行四次策略回调，未计视觉、物理积分与传输。逆解和修正分别按 30 拍与三次更新计。",
        table("任务|目标|控制|工况|回调 P95，ms|逆解触限/拍|修正达限/更新",timed),
        "[返回主报告](V13.md)"
    ])+"\n"


def bounds(tasks, k):
    cap = max(abs(v) for t in TASK for v in (*tasks[t]["paired"][k]["ci"],tasks[t]["paired"][k]["diff"]))
    scale = 1000 if k=="reliability" else 10
    return max(1/scale, math.ceil(cap*scale)/scale)


def figure(tasks, k):
    cap = bounds(tasks, k)
    title = PRIMARY[k]
    svg = [f'<svg viewBox="0 0 940 213" role="img" aria-label="{title}">',
           '<path d="M125 43H635 M380 36V190" stroke="#647786"/>']
    for i in range(-2, 3):
        x = 380+127.5*i
        svg.append(f'<text x="{x}" y="27" text-anchor="middle">{cap*i/2:g}</text>')
    for i, (t, name) in enumerate(TASK.items()):
        d = tasks[t]["paired"][k]
        lo, hi, mid = (380+v/cap*255 for v in (*d["ci"], d["diff"]))
        y = 72+i*48
        svg.append(f'<g id="{k}-{t}"><text x="18" y="{y+5}">{name}</text>'
                   f'<line x1="{lo:.5f}" x2="{hi:.5f}" y1="{y}" y2="{y}" stroke="#157b75" stroke-width="4"/>'
                   f'<circle cx="{mid:.5f}" cy="{y}" r="6" fill="#103c54"/>'
                   f'<text x="656" y="{y+5}">{interval(d)}</text></g>')
    unit = "无量纲" if k=="reliability" else "单位 mm"
    return ('<figure><figcaption>'+title+'</figcaption>'+"".join(svg)+
            '</svg><small>'+unit+'。圆点为均值差，线段为配对 95% 区间，各图横轴范围独立。</small></figure>')


def render(main, extra, tasks):
    from markdown_it import MarkdownIt
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    body = parser.render(main.replace("<!-- plots -->", "PLOTS"))
    body = body.replace("<p>PLOTS</p>", "".join(figure(tasks, k) for k in PRIMARY))
    body = body.replace('href="V13_tables.md"', 'href="#extra"')
    body = re.sub(r'<a href="\.\./[^"]+">([^<]+)</a>', r'\1', body)
    other = parser.render(extra).replace('href="V13.md"', 'href="#study"')
    style = """body{background:#f5f6f2;color:#153242;margin:0;font:16px/1.8 system-ui,sans-serif}
nav{position:sticky;top:0;background:#113643;padding:12px;color:white;text-align:center}
nav a{margin:0 16px;color:white}main{max-width:1060px;margin:auto;padding:3vw;background:white}
h1,h2{line-height:1.35}h2{padding-top:26px;color:#075e66;border-top:1px solid #cee1df}
article{scroll-margin-top:80px}a{color:#00706f}table{border-collapse:collapse;min-width:100%;font-size:14px}
td,th{padding:7px;text-align:right;white-space:nowrap}td:first-child{text-align:left}
th{background:#164858;color:white}tr:nth-child(even){background:#eef4f3}
section,figure{overflow:auto;margin:20px 0}figure{background:#f2f7f6;padding:14px}
figcaption{font-weight:bold}svg{width:100%;min-width:840px;font-size:15px;display:block}
td,svg{font-variant-numeric:tabular-nums}code{overflow-wrap:anywhere}"""
    page = ('<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Sim V1.3 · 视觉置信度与自适应纠偏</title><style>'+style+'</style></head>'
            '<body><nav>MANIPARENA · SIM V1.3 <a href="#study">研究结果</a>'
            '<a href="#extra">配对明细</a></nav><main><article id="study">'+body+
            '</article><article id="extra">'+other+'</article></main></body></html>')
    return page.replace("<table>", "<section><table>").replace("</table>", "</table></section>")


def audit_figures(page, tasks):
    plots = re.findall(r"<svg .*?</svg>", page, re.S)
    check(len(plots) == len(PRIMARY), "figure count")
    for k, raw in zip(PRIMARY, plots):
        plot = ET.fromstring(raw)
        check(plot.get("aria-label") == PRIMARY[k], "plot title")
        groups = plot.findall("g")
        check(len(groups) == 3, "task count")
        for t, g in zip(TASK, groups):
            d = tasks[t]["paired"][k]
            line = g.find("line")
            points = (line.get("x1"), line.get("x2"), g.find("circle").get("cx"))
            check(g.get("id") == k+"-"+t and g.findall("text")[0].text == TASK[t]
                  and g.findall("text")[1].text == interval(d), "plot label")
            for x, v in zip(points, (*d["ci"], d["diff"])):
                check(abs((float(x)-380)/255*bounds(tasks, k) - v) < 1.e-6, "plot geometry")


def main(work):
    doc = read(work/"science.json")
    check(doc["seeds"] == list(range(261270, 261277)), "seeds")
    check(doc["bootstrap"] == 4000 and doc["bootstrap_seed"] == 261283, "paired bootstrap")
    read_all = lambda: (read(work/"training.json"),
                        {(t, s): read(work/f"train_{t}_{s}.json") for t in TASK for s in doc["seeds"]})
    md, detail = study(doc, read_all()[0]), appendix(doc, *read_all())
    page = render(md, detail, doc["tasks"])
    folder = work/"publish/reports/v1.3"
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder/"V13.md", folder/"V13_tables.md", work/"V13.html", work/"checks.json"]
    for p, data in zip(files, (md.encode(), detail.encode(), page.encode(), (work/"cohort.json").read_bytes())):
        check(p.resolve() == p, "linked output")
        with p.open("xb") as out:
            out.write(data)
    body, extra, final = [p.read_text(encoding="utf8") for p in files[:3]]
    fresh = read(work/"science.json")
    check(body == study(fresh, read_all()[0]) and extra == appendix(fresh, *read_all()), "source report drift")
    check(final == render(body, extra, fresh["tasks"]), "stale illustrated page")
    audit_figures(final, fresh["tasks"])
    cells = audit_tables(final, [body, extra])
    print(json.dumps(dict(cells=cells, figures=len(PRIMARY), tables=final.count("<table>"),
                          hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
