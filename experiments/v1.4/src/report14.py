"""V1.4 paired estimates, tables and checked SVG graphics."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"v1.1/src"))
from report11 import TASK, audit_tables, check, interval, num, read, result_text, table

SOURCE = dict(d="原 D", visual="视觉残差", fixed="固定权重", fused="置信度融合", gain="收益预测")
CTRL = dict(linear_goal="线性引导", track="跟踪头", recover="恢复头")
CASE = dict(clean="无扰", y20="Y 同向 20", yn20="Y 反向 20", y10="Y 同向 10",
            x20="X 同向 20", xn20="X 反向 20")
PULSES = tuple(CASE)[1:]
COUNTS = dict(blocks=(72,99,32), fruit=(129,100,56), buttons=(107,132,47))
DOMAINS = dict(real="真机示范", sim="仿真示范")
GOAL = dict(gain_d="d", gain_fixed="fixed", gain_fused="fused")
PRIMARY = {key:"目标误差 · 收益预测−"+SOURCE[base] for key,base in GOAL.items()}
PRIMARY.update(tracking="无扰跟踪 · 恢复头−线性引导",
               recovery="五种扰动恢复残差 · 恢复头−线性引导",
               loss="五种扰动恢复残差 · 恢复头−跟踪头")
PAIRS = {}
for prefix, label in (("", "真机"), ("sim_", "仿真")):
    for key in GOAL:
        PAIRS[prefix+key] = label+PRIMARY[key]
PAIRS.update(tracking=PRIMARY["tracking"], tracking_loss="无扰跟踪 · 恢复头−跟踪头")
for key, base in (("recovery","linear_goal"),("loss","track")):
    PAIRS[key] = PRIMARY[key]
    for case in PULSES:
        PAIRS[key+"_"+case] = CASE[case]+" 恢复残差 · 恢复头−"+CTRL[base]


def verify_gain(z, goals, n):
    hist = z["hist"]
    check(len(hist) == 5 and all(isinstance(x,int) and x >= 0 for x in hist)
          and sum(hist) == n, "gain histogram")
    check(z["chosen"] == n-hist[0] and 0 <= z["wins"] <= z["chosen"], "gain selections")
    check(abs(z["mean_true"]-(goals["d"]-goals["gain"])) < 1e-7, "gain sign")
    check(z["mean_pred"] >= 0 and z["mae"]+1.e-7 >= abs(z["mean_pred"]-z["mean_true"]),
          "predicted gain or absolute error")


def verify(doc):
    check(set(doc["tasks"]) == set(TASK) and set(doc["decisions"]) == set(PRIMARY), "coverage")
    for t,v in doc["tasks"].items():
        check(tuple(v[k] for k in ("real_n","sim_n","loop_n")) == COUNTS[t], "populations")
        sets = v["sets"]
        n = v["loop_n"]
        check(set(sets) == set(CTRL), "controllers")
        for c in CTRL:
            check(set(sets[c]) == set(CASE), "disturbances")
            for d in sets[c].values():
                check(d["count"] == n*7, "branch denominator")
                check(0 <= d["caps"] <= n*7*3 and 0 <= d["ik"] <= n*7*30, "interventions")
        p = v["paired"]
        check(set(p) == set(PAIRS), "contrast coverage")

        def confirm(k, expected, size):
            r = p[k]
            check(len(r["seeds"]) == 7 and sum(x < 0 for x in r["seeds"]) == r["seed_win"],
                  "seed count")
            check(r["better"]+r["equal"]+r["worse"] == size, "paired count")
            check(abs(expected-r["diff"]) < 1e-7, "paired sign or aggregation")
            interval(r)

        for dom,prefix in (("real",""),("sim","sim_")):
            goals = v["goals"][dom]
            size = v[dom+"_n"]
            check(set(goals) == set(SOURCE), "endpoints")
            verify_gain(v["gain"][dom], goals, size*7)
            for key,base in GOAL.items():
                confirm(prefix+key, goals["gain"]-goals[base], size)
        target = sets["recover"]
        for base,clean,pulse in (("linear_goal","tracking","recovery"),("track","tracking_loss","loss")):
            ref = sets[base]
            confirm(clean, target["clean"]["mean"]-ref["clean"]["mean"], n)
            differences = []
            for case in PULSES:
                delta = target[case]["residual"]-ref[case]["residual"]
                confirm(pulse+"_"+case, delta, n)
                differences.append(delta)
            confirm(pulse, sum(differences)/len(PULSES), n)
    for k in PRIMARY:
        passed = all(v["paired"][k]["ci"][1] < 0 for v in doc["tasks"].values())
        check(doc["decisions"][k] is passed, k+" verdict")


def study(doc, training):
    verify(doc)
    tasks = doc["tasks"]
    verdict = {k: "支持" if passed else "未获支持" for k,passed in doc["decisions"].items()}
    pairs, goals, gain, control, pulse = [], [], [], [], []
    for t,name in TASK.items():
        v = tasks[t]
        p = v["paired"]
        for k,label in PRIMARY.items():
            r = p[k]
            pairs.append([name, label, interval(r), f'{r["seed_win"]}/7',
                          f'{r["better"]}/{r["equal"]}/{r["worse"]}'])
        for d,label in DOMAINS.items():
            z = v["gain"][d]
            gain.append([name,label,v[d+"_n"]*7,num(z["mean_pred"],True),num(z["mean_true"],True),
                         num(z["mae"]),z["chosen"],z["wins"]])
            goals.append([name,label,v[d+"_n"],*(num(v["goals"][d][s]) for s in SOURCE)])
        for c,label in CTRL.items():
            results = v["sets"][c]
            clean = results["clean"]
            control.append([name,label,clean["count"],*(num(clean[k]) for k in ("mean","end","follow")),
                            *(num(sum(results[case][k] for case in PULSES)/5)
                              for k in ("mean","residual"))])
        for case in PULSES:
            pulse.append([name,CASE[case],*(num(v["sets"][c][case]["residual"]) for c in CTRL),
                          interval(p["recovery_"+case]),interval(p["loss_"+case])])

    def changes(k):
        return "、".join(num(tasks[t]["paired"][k]["diff"],True) for t in TASK)

    fruit = tasks["fruit"]["gain"]
    text = [
        "# Sim V1.4｜视觉修正收益预测与扰动恢复",
        "积木颜色匹配、水果入篮、顺序按钮　｜　A10 CPU　｜　离线示范与独立 MuJoCo",
        "## 摘要",
        "**视觉目标**　估计四种视觉权重各能减少多少误差，与保留原 D 一同选择。"
        "按积木、水果、按钮顺序，在真机示范上的一秒末点误差相对原 D 变化为 "+
        changes("gain_d")+" mm。与固定权重相比，"+result_text(tasks,"gain_fixed")+
        "。与置信度融合相比，"+result_text(tasks,"gain_fused")+"。",
        "**独立闭环**　为隔离恢复训练的作用，所有控制器均使用原 D 目标。"
        "恢复头相对线性引导的无扰示范跟踪误差变化为 "+changes("tracking")+" mm。"
        "五种扰动下，恢复头相对线性引导的平均恢复残差变化为 "+changes("recovery")+
        " mm，相对跟踪头为 "+changes("loss")+" mm。误差差值为负表示改善。",
        "**证据范围**　39,375 项评分。视觉目标只做离线估计，独立 MuJoCo 只执行一秒无接触片段。"
        "本轮没有官方仿真整局或真机执行结果，不能据此推算任务成功率。",
        "[逐种子差值与工况明细](V14_tables.md) · [冻结协议](../../experiments/v1.4/PROTOCOL.md)"
        " · [复现说明](../../experiments/v1.4/README.md)",
        "## 一、实验目的",
        "[V1.3](../v1.3/V13.md) 的置信度融合虽能减小完整视觉残差的误差，但未稳定超过原 D。"
        "水果任务的视觉占优概率偏高。我们检验直接预测误差下降量能否改善跨域目标选择。"
        "上轮学习纠偏在扰动恢复上落后于线性引导，本轮单独检验增加恢复损失能否缩小末段偏差，并检查无扰跟踪。",
        "## 二、整体结论",
        "前三项比较真机示范末点估计，后三项比较固定 D 的独立闭环。各假设均要求三任务的配对 95% 区间上界严格小于零。"
        "分任务的区间全负记为改善，全正记为退化。区间覆盖零时，无法据此认定等效。",
        table("差值方向|跨三任务判定|分任务实测",
              [[label,verdict[k],result_text(tasks,k)] for k,label in PRIMARY.items()]),
        "## 三、实验方法",
        "### 1. 整轨划分与固定预算",
        "每任务 96 条仿真拟合轨，各取 64 个起点。冻结 V1.2 在其中 64 轨上训练的视觉模型。"
        "沿用 V1.3 的划分，用余下 16 轨拟合收益预测，另 16 轨训练控制器。原 D 保留历史训练范围。"
        "真机原 45 条验证和 45 条盲测均封存。没有独立的根布局标识，无法确认对未见布局的泛化。",
        "七个种子 261270–261276。每个任务与种子训练一个收益头和两个控制头，分别为 800、2,000、2,000 步。"
        "共 63 个网络、100,800 次更新，只用终点权重。AdamW 学习率为 0.001，权重衰减为 0.0001。",
        "### 2. 视觉修正的收益预测",
        "在起点用本体预测得到原 D，将单帧、多帧和物体候选估计等权平均得到视觉目标 V。"
        "所有候选均为 D + α × (V − D)。五个方案依次使用 0、1、仿真训练胜率 q、"
        "V1.3 预测的视觉占优概率 p 和新模型选择的权重。q 在同一任务和种子内固定。",
        "收益定义为 D 末点误差减去候选误差，正值有利。使用 V1.3 的 12 维标准化起点特征，"
        "带偏置的线性层同时预测 α 为 0.25、0.50、0.75、1 时的收益。训练标签除以 50 mm 后用均方误差拟合。"
        "把 α 为 0 的收益设为零，取预测收益最高的候选，同分优先更小权重。示范未来位置只用于监督和评分。",
        "### 3. 闭环与损失消融",
        "所有分支的首包沿用原 D，后三次根据当前反馈更新。线性引导按剩余包数分配目标位移。"
        "跟踪头和恢复头使用相同的 68→64→64→6 网络，末输入槽恒为零。网络预测相对线性引导的五步位置残差，"
        "叠加后的修正保留每臂 50 mm 上限。",
        "每个起点取三个更新相位。原状态与加上标准差 12 mm 高斯平移的状态成对，每批 128 对。"
        "两头共享初始权重、样本顺序和示范监督，均用 Smooth L1 拟合两列残差。"
        "恢复头另以权重 1 加入两列预测误差之差相对零的 Smooth L1，约束限幅前的绝对位置一致性。",
        "观测 20 Hz、控制 30 Hz、积分 300 Hz。每个起点沿用历史扰动符号，第 5–8 拍在世界坐标下给两臂反向指令偏移。"
        "同向或反向指相对该起点预定符号，数值为单臂幅度，单位 mm。Y 轴测试同向 20、反向 20、同向 10，"
        "X 轴测试同向 20 和反向 20，另设无扰组。",
        "### 4. 参照系、分母与判定",
        "每拍取两臂三维距离中较大者。示范跟踪、名义指令跟随分别取相对示范、相对指令的 30 拍均值。"
        "恢复残差取受扰轨迹相对同起点同控制器自身无扰执行的末十拍均值。先在轨迹和种子内对五种扰动等权平均，"
        "再做主检验。单工况对照用于诊断。低残差无法说明恢复所需时间。",
        "331 条仿真留出和 308 条真机训练范围内的复核示范各取一个起点，五方案共 22,365 项末点误差。"
        "闭环用预先指定的积木 32、水果 56、按钮 47 个真机示范起点，三控制 × 六工况 × 七种子，共 17,010 分支。"
        "预试 4 次、历史复现 84 次另计。按种子与轨迹两个维度独立有放回重抽 4,000 次，种子 261284，"
        "报告百分位区间。先求差再舍入，判定用原值，不做多重比较校正。",
        "## 四、实验结果",
        "### 1. 六项主假设",
        "差值按前者减后者，单位 mm。逐轨好、平、差按该轨七种子的平均差值符号计数。",
        table("任务|对照|配对差 [95% 区间]|改善种子|轨迹好/平/差",pairs),
        "<!-- plots -->",
        "### 2. 一秒目标估计与预测收益",
        "下表列出单轨单起点、七种子等权的一秒末点平均误差，单位 mm，越小越好。两域轨迹不做一一配对。",
        table("任务|来源|整轨|原 D|视觉残差|固定权重|置信度融合|收益预测",goals),
        "下表按轨迹与种子的组合计数，包含选择原 D 的情况。选中候选的预测与实际收益均以 D 为参照，"
        "单位 mm，越高越好。绝对误差为逐项预测与实际收益差的绝对值均值。末两列为使用非零权重的次数及其中严格优于 D 的次数。",
        table("任务|来源|组合数|预测收益|实际收益|绝对误差|非零权重|其中胜 D",gain),
        "### 3. 固定原 D 的独立闭环",
        "单位 mm。每工况次数为闭环轨迹数乘七种子。末拍相对示范，指令列相对名义指令。受扰两列对五工况等权。",
        table("任务|控制|每工况次数|无扰示范|无扰末拍|无扰指令|受扰示范|恢复残差",control),
        "### 4. 恢复残差的方向与幅度",
        "单位 mm。每行使用同一批闭环起点和种子，末两列为恢复头减去相应对照的配对差与 95% 区间。",
        table("任务|扰动|线性引导|跟踪头|恢复头|减线性引导|减跟踪头",pulse),
        "## 五、问题分析",
        "**实测**　水果任务选中候选在仿真示范上的预测与实际收益分别为 "+
        num(fruit["sim"]["mean_pred"],True)+"、"+num(fruit["sim"]["mean_true"],True)+
        " mm，在真机示范上分别为 "+num(fruit["real"]["mean_pred"],True)+"、"+
        num(fruit["real"]["mean_true"],True)+" mm。无扰跟踪方面，恢复头相对跟踪头"+
        result_text(tasks,"tracking_loss")+"。",
        "**推断**　从多个候选中取预测最大值可能放大估计偏差。非常小的非零收益也会触发修正，"
        "需要结合权重分布与实际收益判断。新增损失约束一步位置的一致性，其效果还会受到执行限幅与反馈时钟影响。",
        "**待验证假设**　仿真中较可信的视觉修正在真机示范上可能存在方向偏差。"
        "静态平移增强也可能无法覆盖运动中的连续受扰状态。当前两组实验分别评价目标和控制，尚未检验两者组合。",
        "## 六、下一步计划",
        "保留原 D、固定权重和线性引导。在训练范围内对照修正方向与幅度的预测，再固定目标比较不同受扰时序下的恢复。"
        "新增组合需独立冻结和复验，再考虑整局评测。",
        "评分清单 SHA-256 为 "+doc["score_sha256"]+"。"
    ]
    return "\n\n".join(text)+"\n"


def appendix(doc, training, models):
    check(training["heads"] == 63 and training["steps"] == 100800, "budget")
    losses, pairs, timed, trials, choices = [], [], [], [], []
    for t,label in TASK.items():
        a = doc["tasks"][t]
        for k in ("gain","track","recover"):
            steps, size = (800,52) if k=="gain" else (2000,8966)
            vals = [models[t,i]["models"][k] for i in doc["seeds"]]
            check(all(v["parameters"] == size and v["steps"] == steps and
                      len(v["loss"]) == steps//400 and all(math.isfinite(x) for x in v["loss"])
                      for v in vals), "training records")
            losses.append([label, "收益预测" if k == "gain" else CTRL[k], size, steps,
                           " / ".join(f'{v["loss"][-1]:.5f}' for v in vals)])
        for dom,name in DOMAINS.items():
            choices.append([label,name,a[dom+"_n"]*7,*a["gain"][dom]["hist"]])
        for k,title in PAIRS.items():
            z = a["paired"][k]
            pairs.append([label,title,interval(z),f'{z["seed_win"]}/7',
                          " / ".join(num(x,True) for x in z["seeds"]),
                          num(z["best"],True)+" / "+num(z["worst"],True)])
        for c,method in CTRL.items():
            for k,case in CASE.items():
                d = a["sets"][c][k]
                n = d["count"]
                trials.append([label,method,case,n,*(num(d[f]) for f in
                               ("mean","end","follow","arrival","residual"))])
                timed.append([label,method,case,num(d["p95_ms"]),f'{d["ik"]}/{n*30}',
                              f'{d["caps"]}/{n*3}'])
    return "\n\n".join([
        "# Sim V1.4｜权重选择、配对统计与训练记录",
        "## 预算与训练",
        "种子按 261270–261276 排列。末段损失为最后 400 步的均值，已按尺度归一化。各网络目标不同，损失不宜直接横比。",
        table("任务|网络|参数量|步数|逐种子末段损失",losses),
        "## 视觉权重分布",
        "各权重列为收益头在对应示范上选择该权重的次数，分母为轨迹数乘七种子。0 表示原 D，1 表示完整视觉残差。",
        table("任务|来源|组合数|0|0.25|0.50|0.75|1",choices),
        "## 配对差",
        "单位 mm。积木、水果、按钮的仿真、真机示范及闭环分母依次为 99/72/32、100/129/56、132/107/47 轨，各七种子。"
        "负差表示前者误差更低，极值取逐轨七种子平均差。五种扰动等权，单扰动标签中的数字为偏移幅度，单位 mm。",
        table("任务|对照|配对差 [95% 区间]|改善种子|逐种子差|最小 / 最大单轨差",pairs),
        "## 闭环逐组读数",
        "单位 mm。示范均值与名义指令误差按 30 拍统计。末拍相对示范，第 8 拍偏移与末十拍残差相对自身无扰执行。"
        "每组次数为对应闭环轨迹数乘七种子，所有控制器均使用原 D。",
        table("任务|控制|工况|次数|示范均值|示范末拍|名义指令|第 8 拍偏移|末十拍残差",trials),
        "## 回调与干预",
        "每次执行四次策略回调，不计物理积分和传输。逆解和修正分别按 30 拍与三次更新计。",
        table("任务|控制|工况|回调 P95，ms|逆解触限/拍|修正达限/更新",timed),
        "[返回主报告](V14.md)"
    ])+"\n"


def bounds(tasks, k):
    cap = max(abs(v) for t in TASK for v in (*tasks[t]["paired"][k]["ci"],tasks[t]["paired"][k]["diff"]))
    scale = 10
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
                   f'<line x1="{lo:.8f}" x2="{hi:.8f}" y1="{y}" y2="{y}" stroke="#157b75" stroke-width="4"/>'
                   f'<circle cx="{mid:.8f}" cy="{y}" r="6" fill="#103c54"/>'
                   f'<text x="656" y="{y+5}">{interval(d)}</text></g>')
    unit = "单位 mm"
    return ('<figure><figcaption>'+title+'</figcaption>'+"".join(svg)+
            '</svg><small>'+unit+'。圆点为均值差，线段为配对 95% 区间，各图横轴范围独立。</small></figure>')


def render(main, extra, tasks):
    from markdown_it import MarkdownIt
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    body = parser.render(main.replace("<!-- plots -->", "PLOTS"))
    body = body.replace("<p>PLOTS</p>", "".join(figure(tasks, k) for k in PRIMARY))
    body = body.replace('href="V14_tables.md"', 'href="#extra"')
    body = re.sub(r'<a href="\.\./[^"]+">([^<]+)</a>', r'\1', body)
    other = parser.render(extra).replace('href="V14.md"', 'href="#study"')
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
            '<title>Sim V1.4 · 视觉修正收益预测与扰动恢复</title><style>'+style+'</style></head>'
            '<body><nav>MANIPARENA · SIM V1.4 <a href="#study">研究结果</a>'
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
    check(doc["bootstrap"] == 4000 and doc["bootstrap_seed"] == 261284, "paired bootstrap")
    read_all = lambda: (read(work/"training.json"),
                        {(t, s): read(work/f"train_{t}_{s}.json") for t in TASK for s in doc["seeds"]})
    md, detail = study(doc, read_all()[0]), appendix(doc, *read_all())
    page = render(md, detail, doc["tasks"])
    folder = work/"publish/reports/v1.4"
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder/"V14.md", folder/"V14_tables.md", work/"V14.html", work/"checks.json"]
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
