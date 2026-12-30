"""V1.5 paired estimates, tables and checked SVG graphics."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"v1.1/src"))
from report11 import TASK, audit_tables, check, interval, num, read, result_text, table

SOURCE = dict(d="原 D", hold="静止", velocity="匀速", visual="原图 V", blank="视觉置零",
              shuffle="视觉错配", fixed="固定权重", fused="置信度", gain="收益预测",
              quarter="正向四分之一", direction="方向判断")
CTRL = dict(linear_goal="线性引导", pair="配对头", project="限幅感知头")
CASE = dict(clean="零速无扰", y20="零速短脉冲", wave="零速连续波",
            warm="历史速度无扰", warm_y20="历史速度短脉冲", warm_wave="历史速度连续波")
CLEAN = ("clean", "warm")
PULSES = tuple(k for k in CASE if k not in CLEAN)
COUNTS = dict(blocks=(72,99,32), fruit=(129,100,56), buttons=(107,132,47))
DOMAINS = dict(real="真机示范", sim="仿真示范")
GOAL = dict(d_velocity=("d","velocity"), d_hold=("d","hold"),
            b_shuffle=("visual","shuffle"), b_blank=("visual","blank"),
            visual_d=("visual","d"), direction_d=("direction","d"),
            direction_quarter=("direction","quarter"), direction_gain=("direction","gain"))
PRIMARY = dict(d_velocity="D · 原 D−匀速", b_shuffle="B · 原图 V−视觉错配",
               domain="E · 仿真（V−D）−真机（V−D）",
               direction_d="方向判断−原 D", direction_quarter="方向判断−正向四分之一",
               tracking="无扰跟踪 · 限幅感知头−线性引导",
               recovery="恢复残差 · 限幅感知头−线性引导",
               projection="恢复残差 · 限幅感知头−配对头")
PAIRS = {}
for prefix, label in (("", "真机"), ("sim_", "仿真")):
    for key,(a,b) in GOAL.items():
        PAIRS[prefix+key] = label+"目标 · "+SOURCE[a]+"−"+SOURCE[b]
PAIRS.update(tracking=PRIMARY["tracking"], tracking_pair="无扰跟踪 · 限幅感知头−配对头")
for key, base in (("recovery","linear_goal"),("projection","pair")):
    PAIRS[key] = PRIMARY[key]
    for case in PULSES:
        PAIRS[key+"_"+case] = CASE[case]+"恢复 · 限幅感知头−"+CTRL[base]


def contrast(v, k):
    return v["domain"] if k == "domain" else v["paired"][k]


def outcome(tasks, k):
    if k != "domain":
        return result_text(tasks,k)
    groups = {"视觉相对 D 表现变差":[], "视觉相对 D 表现变好":[], "区间覆盖零":[]}
    for t,label in TASK.items():
        lo,hi = tasks[t]["domain"]["ci"]
        groups["视觉相对 D 表现变差" if hi<0 else "视觉相对 D 表现变好" if lo>0 else "区间覆盖零"].append(label)
    return "，".join("、".join(labels)+state for state,labels in groups.items() if labels)


def verify_direction(z, n):
    hist = z["hist"]
    check(len(hist) == 3 and all(isinstance(x,int) and x >= 0 for x in hist)
          and sum(hist) == n, "direction histogram")
    check(0 <= z["wins"] <= n-hist[1], "wins with nonzero displacement")
    check(all(0 <= z[key] <= 1 for key in ("positive","accuracy","brier")), "direction metrics")


def verify(doc):
    check(set(doc["tasks"]) == set(TASK) and set(doc["decisions"]) == set(PRIMARY), "coverage")
    for t,v in doc["tasks"].items():
        check(tuple(v[k] for k in ("real_n","sim_n","loop_n")) == COUNTS[t], "populations")
        sets = v["sets"]
        n = v["loop_n"]
        check(set(sets) == set(CTRL), "controllers")
        for c in CTRL:
            check(set(sets[c]) == set(CASE), "disturbances")
            for case,d in sets[c].items():
                check(d["count"] == n*7, "branch denominator")
                check(0 <= d["caps"] <= n*7*3 and 0 <= d["ik"] <= n*7*30, "interventions")
                check(case not in CLEAN or abs(d["residual"]) < 1.e-9, "clean reference")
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
            verify_direction(v["direction"][dom], size*7)
            for key,(a,b) in GOAL.items():
                confirm(prefix+key, goals[a]-goals[b], size)
        e = v["domain"]
        interval(e)
        check(len(e["seeds"]) == 7 and all(abs(s-r-z)<1e-7 for s,r,z in
              zip(p["sim_visual_d"]["seeds"],p["visual_d"]["seeds"],e["seeds"])),
              "domain order or mismatch")
        target = sets["project"]
        for base,clean,pulse in (("linear_goal","tracking","recovery"),("pair","tracking_pair","projection")):
            ref = sets[base]
            confirm(clean, sum(target[c]["mean"]-ref[c]["mean"] for c in CLEAN)/2, n)
            differences = []
            for case in PULSES:
                delta = target[case]["residual"]-ref[case]["residual"]
                confirm(pulse+"_"+case, delta, n)
                differences.append(delta)
            confirm(pulse, sum(differences)/len(PULSES), n)
    for k in PRIMARY:
        passed = all(contrast(v,k)["ci"][1] < 0 for v in doc["tasks"].values())
        check(doc["decisions"][k] is passed, k+" verdict")


def study(doc, training):
    verify(doc)
    tasks = doc["tasks"]
    verdict = {k: "支持" if passed else "未获支持" for k,passed in doc["decisions"].items()}
    pairs, goals, direction, control, pulse, domain, policies = [], [], [], [], [], [], []
    for t,name in TASK.items():
        v = tasks[t]
        p = v["paired"]
        for k,label in PRIMARY.items():
            r = contrast(v,k)
            counts = "—" if k == "domain" else f'{r["better"]}/{r["equal"]}/{r["worse"]}'
            negative = sum(x < 0 for x in r["seeds"])
            pairs.append([name, label, interval(r), f'{negative}/7', counts])
        domain.append([name,interval(p["sim_visual_d"]),interval(p["visual_d"]),interval(v["domain"])])
        for d,label in DOMAINS.items():
            z = v["direction"][d]
            direction.append([name,label,v[d+"_n"]*7,*(num(z[k]) for k in ("positive","accuracy","brier")),
                              *z["hist"],z["wins"]])
            goals.append([name,label,v[d+"_n"],*(num(v["goals"][d][s]) for s in
                          ("hold","velocity","d","visual","blank","shuffle"))])
            policies.append([name,label,v[d+"_n"],*(num(v["goals"][d][s]) for s in
                             ("d","fixed","fused","gain","quarter","direction"))])
        for c,label in CTRL.items():
            results = v["sets"][c]
            control.append([name,label,results["clean"]["count"],
                            *(num(sum(results[case][k] for case in CLEAN)/2)
                              for k in ("mean","end","follow")),
                            *(num(sum(results[case][k] for case in PULSES)/4)
                              for k in ("mean","residual"))])
        for case in PULSES:
            pulse.append([name,CASE[case],*(num(v["sets"][c][case]["residual"]) for c in CTRL),
                          interval(p["recovery_"+case]),interval(p["projection_"+case])])

    def changes(k):
        return "、".join(num(contrast(tasks[t],k)["diff"],True) for t in TASK)

    text = [
        "# Sim V1.5｜目标预测、视觉表征与跨域归因",
        "积木颜色匹配、水果入篮、顺序按钮　｜　A10 CPU　｜　离线示范与独立 MuJoCo",
        "## 摘要",
        "**D、B、E 三项归因**　以下数值按积木、水果、按钮排列，单位 mm。真机示范中，原 D 相对匀速外推的一秒末点误差变化为 "+
        changes("d_velocity")+"。在视觉模型输入中保留原图特征，相对错配其他轨迹的图像特征，误差变化为 "+
        changes("b_shuffle")+"。从仿真示范转到真机示范，视觉相对 D 的表现为"+outcome(tasks,"domain")+"。",
        "**视觉方向判断**　相对原 D，方向判断后的一秒末点误差变化为 "+changes("direction_d")+
        " mm。与恒定正向四分之一修正相比，"+result_text(tasks,"direction_quarter")+"。",
        "**限幅感知训练**　固定原 D 目标，限幅感知头相对配对头的恢复残差变化为 "+changes("projection")+
        " mm。与线性引导相比，无扰跟踪误差变化为 "+changes("tracking")+" mm，恢复残差变化为 "+
        changes("recovery")+" mm。误差差值为负表示前者更低。",
        "**证据范围**　66,213 项评分。视觉目标只做离线估计，独立 MuJoCo 只执行一秒无接触片段。"
        "未进行官方仿真整局或真机执行，无法推算任务成功率。未测试方向判断与新控制器的组合。",
        "[逐种子差值与工况明细](V15_tables.md) · [冻结协议](../../experiments/v1.5/PROTOCOL.md)"
        " · [复现说明](../../experiments/v1.5/README.md)",
        "## 一、实验目的",
        "[V1.4](../v1.4/V14.md) 中，水果真机示范的视觉修正收益被高估，配对恢复训练虽有改善，仍落后于线性引导。"
        "本轮依次检查 D 的目标预测、B 的视觉表征和 E 的跨域差异，随后验证能否判断修正方向，"
        "以及把执行限幅纳入训练后，控制器能否在不同初速与持续扰动下更接近自身无扰轨迹。",
        "## 二、整体结论",
        "每项假设均要求三任务的 95% 区间上界都严格小于零。除 E 外，负差表示前者误差更低，"
        "区间全负记改善、全正记退化。E 比较两域的相对误差，区间全负表示视觉相对原 D 的表现转入真机示范后变差。"
        "区间覆盖零时无法判定等效。D、B 和方向判断的主检验使用真机示范。",
        table("差值方向|跨三任务判定|分任务实测",
              [[label,verdict[k],outcome(tasks,k)] for k,label in PRIMARY.items()]),
        "## 三、实验方法",
        "### 1. 冻结数据与预算",
        "每任务 96 条仿真拟合轨，各取 64 个起点。沿用 V1.4 的角色划分。V1.2 视觉模型使用其中 64 轨，"
        "另有 16 轨用于方向判断、16 轨用于控制训练。原 D 保留历史训练范围。原 45 条验证和 45 条盲测均封存。"
        "没有独立根布局标识，无法确认对未见布局的泛化。",
        "种子 261270–261276。每任务每种子训练一个方向头和两个控制头，各 800、2,000、2,000 步，"
        "共 63 个网络、100,800 次更新，固定终点权重。AdamW 学习率 0.001，权重衰减 0.0001，每批 256 条。",
        "### 2. D、B、E 的对照",
        "先用原有权重做诊断，诊断得分不作为模型输入。D 检验起点本体预测的一秒末点，与保持当前位置、"
        "按起点的单拍位置差放大 20 倍再加当前位置两项对照比较。",
        "B 将单帧、多帧、物体候选三头的末点等权平均得到 V，保留本体和原 D。"
        "两项输入干预分别将标准化的视觉特征置零，或在同域同任务内沿轨迹顺序将整组图像特征循环后移一位。"
        "视觉错配仅作诊断。V 优于错配不代表 V 优于原 D。",
        "E 先在各域内计算 V 的误差减 D 的误差，再取仿真差值减真机差值。"
        "两域共用种子，轨迹独立抽样。E 的负值表示视觉相对 D 的收益在真机示范上较小。"
        "该差值同时受图像、运动与场景构成影响，无法单独识别视觉域变化的因果效应。",
        "### 3. 方向判断",
        "取原 D 相对示范末点误差更大的手臂，同值取左臂。该臂 V−D 与示范末点减 D 的内积大于零记为正向。"
        "在 V1.3 的 12 维标准化起点特征上用逻辑回归和二元交叉熵拟合正向概率。"
        "示范未来位置仅用于监督和评分。",
        "实际目标取 D + α × (V−D)。概率不低于 0.6 时取 +0.25，不高于 0.4 时取 −0.25，其余取 0。"
        "保留固定正向 0.25、按训练胜率固定加权、V1.3 置信度融合、V1.4 收益预测作为参照。",
        "### 4. 速度、扰动与限幅消融",
        "线性引导按剩余包数分配位移。两个学习头都预测相对线性引导的五步位置残差，"
        "采用相同的 68→64→64→6 网络、初值、样本和配对恢复损失。首包沿用 D，后三次根据实际反馈更新。"
        "每次更新的预测跨度为 20 Hz 下的五步，即 250 ms。",
        "每个训练起点取三个更新相位。原状态和扰动状态成对，每批 128 对。"
        "用周期 0.8 s 的正弦位移，随机初相，幅度按标准差 12 mm 的零均值高斯分布抽取。"
        "同步改变末端位置和 50 ms 位置差，关节读数保持原值。"
        "两头均以 Smooth L1 拟合示范，并以相同权重约束两列预测误差之差。"
        "限幅感知头在计算损失前先把线性修正与网络残差之和投影到每臂 50 mm 上限。"
        "配对头训练中不作该投影。实际执行时两者均保留相同限幅。",
        "20 Hz 观测、30 Hz 控制、300 Hz 积分。起步速度分别为零及起点关节角差乘 20。每种初速都做无扰、"
        "短脉冲和连续波。短脉冲为第 5–8 拍的 20 mm 偏移。连续波在第 5–20 拍施加一个正弦周期，"
        "第 t 拍偏移为 20 × sin(2π(t−4)/16) mm。沿世界 Y 轴用冻结符号给两臂相反偏移。",
        "### 5. 计分与区间",
        "每拍取两臂误差中较大的三维距离。示范跟踪、指令跟随分别取相对示范、相对名义指令的 30 拍平均。"
        "恢复残差取末十拍相对同起点、同控制器、同初速无扰执行的平均距离。"
        "主检验先在轨迹与种子内等权合并两项无扰或四项受扰。单项为诊断。残差不表示恢复所需时间。",
        "331 条仿真留出、308 条真机训练范围复核示范，每轨取一个起点，11 种目标共 49,203 项。"
        "闭环使用同一预选子集，积木 32、水果 56、按钮 47 轨，各三控制、六工况、七种子，共 17,010 分支。"
        "预试 4 次、历史复现 84 次另计。按种子与整轨独立有放回重抽 4,000 次，种子 261285，"
        "报告百分位区间，未做多重比较校正。判定与求差使用未舍入值。",
        "## 四、实验结果",
        "### 1. 目标预测、视觉表征和跨域差异",
        "一秒末点平均误差，单位 mm，越低越好。每轨七种子等权。视觉置零与错配均保留 D 和本体输入。",
        table("任务|来源|整轨|静止|匀速|原 D|原图 V|视觉置零|视觉错配",goals),
        "两域均先按同轨、同种子计算 V 减 D。末列按种子配对，轨迹无跨域对应。单位 mm，方括号为 95% 区间。",
        table("任务|仿真 V−D|真机 V−D|E · 仿真差减真机差",domain),
        "### 2. 八项主检验",
        "单位 mm。负差种子按各自均值的符号统计。逐轨低、平、高按每轨七种子平均差计数。E 不做跨域逐轨配对。",
        table("任务|对照|差值 [95% 区间]|负差种子|逐轨低/平/高",pairs),
        "<!-- plots -->",
        "### 3. 视觉方向与权重",
        "与前述目标对照同轨同种子，单位 mm。正向四分之一始终采用 α = 0.25。",
        table("任务|来源|整轨|原 D|固定权重|置信度|收益预测|正向四分之一|方向判断",policies),
        "按轨迹与种子的组合计数。正例率、二分类准确率和 Brier 分数均无量纲，准确率以 0.5 为正向门槛。"
        "后三种权重为实际决策次数。胜 D 数要求末点误差严格更低。",
        table("任务|来源|组合数|正例率|准确率|Brier|反向|保留 D|正向|胜 D 数",direction),
        "### 4. 固定原 D 的独立闭环",
        "单位 mm。每工况次数为轨迹数乘七种子。两种初速的无扰读数等权，末拍相对示范，指令列相对名义指令。"
        "受扰读数取四工况均值。",
        table("任务|控制|每工况次数|无扰示范|无扰末拍|无扰指令|受扰示范|恢复残差",control),
        "每行均为同工况的恢复残差，单位 mm。末两列为限幅感知头与相应基线的配对差及 95% 区间。",
        table("任务|工况|线性引导|配对头|限幅感知头|减线性引导|减配对头",pulse),
        "## 五、问题分析",
        "**实测**　真机示范中，V 相对视觉置零"+result_text(tasks,"b_blank")+"，相对原 D "+
        result_text(tasks,"visual_d")+"。方向判断相对 V1.4 收益预测"+result_text(tasks,"direction_gain")+
        "。无扰跟踪时，限幅感知头相对配对头"+result_text(tasks,"tracking_pair")+"。",
        "**推断**　方向标签依据原 D 误差较大的一臂。即使判断正确，有限幅度的修正也可能越过参考点，"
        "或使另一臂误差成为较大者。方向准确率无法直接折算成双臂末点收益。",
        "**待验证假设**　改变图像特征同时保持运动不变，可帮助区分视觉干扰与运动分布差异。"
        "训练的末端位置增强保留了原关节观测，可能没有充分覆盖连续扰动下关节与末端的协同变化。",
        "## 六、下一步计划",
        "保留 D、线性引导和配对恢复训练。按起点运动量分层复核视觉收益，"
        "再对照关节与末端同步变化的训练增强。新组合须单独冻结和检验。",
        "评分清单 SHA-256 为 "+doc["score_sha256"]+"。"
    ]
    return "\n\n".join(text)+"\n"


def appendix(doc, training, models):
    check(training["heads"] == 63 and training["steps"] == 100800, "budget")
    losses, pairs, timed, trials, cross = [], [], [], [], []
    for t,label in TASK.items():
        a = doc["tasks"][t]
        for k in ("direction","pair","project"):
            steps, size = (800,13) if k=="direction" else (2000,8966)
            vals = [models[t,i]["models"][k] for i in doc["seeds"]]
            check(all(v["parameters"] == size and v["steps"] == steps and
                      len(v["loss"]) == steps//400 and all(math.isfinite(x) for x in v["loss"])
                      for v in vals), "training records")
            losses.append([label, "方向判断" if k == "direction" else CTRL[k], size, steps,
                           " / ".join(f'{v["loss"][-1]:.5f}' for v in vals)])
        e = a["domain"]
        cross.append([label,interval(e)," / ".join(num(x,True) for x in e["seeds"])])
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
        "# Sim V1.5｜跨域差值、配对统计与训练记录",
        "## 预算与训练",
        "种子按 261270–261276 排列。末段损失为最后 400 步的均值，已按尺度归一化。各网络目标不同，损失不宜直接横比。",
        table("任务|网络|参数量|步数|逐种子末段损失",losses),
        "## E 跨域差值",
        "仿真（V−D）减真机（V−D），单位 mm。相同种子配对，轨迹按域独立抽取。负差表示视觉相对 D 的表现转入真机示范后变差。",
        table("任务|跨域差值 [95% 区间]|逐种子差",cross),
        "## 配对差",
        "单位 mm。积木、水果、按钮的仿真、真机示范及闭环分母依次为 99/72/32、100/129/56、132/107/47 轨，各七种子。"
        "负差表示前者误差更低，极值取逐轨七种子平均差。无扰跟踪等权合并两种初速，恢复残差等权合并四种受扰工况。",
        table("任务|对照|配对差 [95% 区间]|改善种子|逐种子差|最小 / 最大单轨差",pairs),
        "## 闭环逐组读数",
        "单位 mm。示范均值与名义指令误差按 30 拍统计。末拍相对示范，第 8 拍偏移与末十拍残差相对同初速自身无扰执行。"
        "每组次数为对应闭环轨迹数乘七种子，所有控制器均使用原 D。",
        table("任务|控制|工况|次数|示范均值|示范末拍|名义指令|第 8 拍偏移|末十拍残差",trials),
        "## 回调与干预",
        "每次执行四次策略回调，不计物理积分和传输。逆解和修正分别按 30 拍与三次更新计。",
        table("任务|控制|工况|回调 P95，ms|逆解触限/拍|修正达限/更新",timed),
        "[返回主报告](V15.md)"
    ])+"\n"


def bounds(tasks, k):
    cap = max(abs(v) for t in TASK for v in (*contrast(tasks[t],k)["ci"],contrast(tasks[t],k)["diff"]))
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
        d = contrast(tasks[t],k)
        lo, hi, mid = (380+v/cap*255 for v in (*d["ci"], d["diff"]))
        y = 72+i*48
        svg.append(f'<g id="{k}-{t}"><text x="18" y="{y+5}">{name}</text>'
                   f'<line x1="{lo:.8f}" x2="{hi:.8f}" y1="{y}" y2="{y}" stroke="#157b75" stroke-width="4"/>'
                   f'<circle cx="{mid:.8f}" cy="{y}" r="6" fill="#103c54"/>'
                   f'<text x="656" y="{y+5}">{interval(d)}</text></g>')
    unit = "单位 mm" + ("。负差表示视觉相对 D 的表现转入真机示范后变差" if k=="domain" else "")
    return ('<figure><figcaption>'+title+'</figcaption>'+"".join(svg)+
            '</svg><small>'+unit+'。圆点为均值差，线段为 95% 区间，各图横轴范围独立。</small></figure>')


def render(main, extra, tasks):
    from markdown_it import MarkdownIt
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    body = parser.render(main.replace("<!-- plots -->", "PLOTS"))
    body = body.replace("<p>PLOTS</p>", "".join(figure(tasks, k) for k in PRIMARY))
    body = body.replace('href="V15_tables.md"', 'href="#extra"')
    body = re.sub(r'<a href="\.\./[^"]+">([^<]+)</a>', r'\1', body)
    other = parser.render(extra).replace('href="V15.md"', 'href="#study"')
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
            '<title>Sim V1.5 · 目标预测、视觉表征与跨域归因</title><style>'+style+'</style></head>'
            '<body><nav>MANIPARENA · SIM V1.5 <a href="#study">研究结果</a>'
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
            d = contrast(tasks[t],k)
            line = g.find("line")
            points = (line.get("x1"), line.get("x2"), g.find("circle").get("cx"))
            check(g.get("id") == k+"-"+t and g.findall("text")[0].text == TASK[t]
                  and g.findall("text")[1].text == interval(d), "plot label")
            for x, v in zip(points, (*d["ci"], d["diff"])):
                check(abs((float(x)-380)/255*bounds(tasks, k) - v) < 1.e-6, "plot geometry")


def main(work):
    doc = read(work/"science.json")
    check(doc["seeds"] == list(range(261270, 261277)), "seeds")
    check(doc["bootstrap"] == 4000 and doc["bootstrap_seed"] == 261285, "paired bootstrap")
    read_all = lambda: (read(work/"training.json"),
                        {(t, s): read(work/f"train_{t}_{s}.json") for t in TASK for s in doc["seeds"]})
    md, detail = study(doc, read_all()[0]), appendix(doc, *read_all())
    page = render(md, detail, doc["tasks"])
    folder = work/"publish/reports/v1.5"
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder/"V15.md", folder/"V15_tables.md", work/"V15.html", work/"checks.json"]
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
