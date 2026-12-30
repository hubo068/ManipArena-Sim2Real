"""V1.8 paired estimates, tables and checked SVG graphics."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"v1.1/src"))
from report11 import TASK, audit_tables, check, interval, num, read, result_text, table


SOURCE = dict(d="原 D", visual="原图 V", blank="视觉置零", quarter="固定正向",
              reject="旧拒绝头", rank="排序头", calibrated="校准头")
CTRL = dict(linear_goal="线性引导", kine="运动学增强头", adaptive="自适应",
            no_pose="去姿态", no_joint="去关节角", no_history="去历史差分")
CASE = dict(slew="0° 无扰", slew_wave="0° 连续波", p120="120° 无扰",
            p120_wave="120° 连续波", p240="240° 无扰", p240_wave="240° 连续波")
CLEAN = ("slew", "p120", "p240")
PULSES = tuple(c+"_wave" for c in CLEAN)
COUNTS = dict(blocks=(72,99,18), fruit=(129,100,31), buttons=(107,132,26))
DOMAINS = dict(real="真机示范", sim="仿真示范")
GATES = ("reject","rank","calibrated")
GOAL = dict(visual_d=("visual","d"), rank_d=("rank","d"),
            calibrated_d=("calibrated","d"), calibrated_reject=("calibrated","reject"),
            calibrated_rank=("calibrated","rank"))
PRIMARY = dict(calibrated_d="目标误差 · 校准头−原 D",
               calibrated_reject="目标误差 · 校准头−旧拒绝头",
               tracking="无扰跟踪 · 自适应−线性引导",
               recovery="恢复残差 · 自适应−线性引导",
               recovery_kine="恢复残差 · 自适应−运动学增强头",
               recovery_pose="恢复残差 · 自适应−去姿态",
               recovery_joint="恢复残差 · 自适应−去关节角",
               recovery_history="恢复残差 · 自适应−去历史差分")
PAIRS = {}
for prefix, label in (("", "真机示范"), ("sim_", "仿真示范")):
    for key,(a,b) in GOAL.items():
        PAIRS[prefix+key] = label+" · "+SOURCE[a]+"−"+SOURCE[b]
    PAIRS[prefix+"brier"] = label+" · Brier · 校准头−排序头"
BASES = {"":"linear_goal", "_kine":"kine", "_pose":"no_pose", "_joint":"no_joint",
         "_history":"no_history"}
ANGLES = ("0","120","240")
for suffix, base in BASES.items():
    for prefix,metric in (("tracking","无扰跟踪"), ("recovery","恢复残差"), ("drift","指令偏移")):
        PAIRS[prefix+suffix] = metric+" · 自适应−"+CTRL[base]
    for angle in ANGLES:
        PAIRS["recovery"+angle+suffix] = angle+"° 恢复残差 · 自适应−"+CTRL[base]
NETWORKS = dict(rank=("排序头",700,13), platt=("Platt 校准",100,2),
                **{k:(v,1000,2241) for k,v in CTRL.items() if k not in ("linear_goal","kine")})


def contrast(v, k):
    return v["paired"][k]


def avg(sets, key, cases):
    return sum(sets[c][key] for c in cases)/len(cases)


def verify_gate(z, n):
    check(z["n"] == n and 0 <= z["brier"] <= 1, "decision coverage or Brier")
    check(all(0 <= z[k] <= 1 for k in ("forecast","auc")), "probability scale or AUC")
    ok, bad = z["good_accepted"], z["bad_accepted"]
    check(all(type(z[k]) is int for k in ("good","bad","accepted","good_accepted","bad_accepted"))
          and 0 <= ok <= z["good"] and 0 <= bad <= z["bad"]
          and 0 <= z["accepted"]-ok-bad <= n-z["good"]-z["bad"], "acceptance counts")


def verify(doc):
    check(set(doc["tasks"]) == set(TASK) and set(doc["decisions"]) == set(PRIMARY), "coverage")
    check(doc["seeds"] == list(range(261270, 261277)), "seeds")
    check(doc["bootstrap"] == 4000 and doc["bootstrap_seed"] == 261285, "paired bootstrap")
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
                check(all(math.isfinite(d[k]) and d[k] >= 0 for k in
                          ("mean","end","follow","drift","residual","arrival","p95_ms")), "metrics")
                check(case not in CLEAN or max(d["residual"],d["drift"]) < 1.e-9, "clean reference")
                check(0<=d["gain"]<=1 and (c!="linear_goal" or d["gain"]==0)
                      and (c!="kine" or d["gain"]==1), "policy gain")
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
            check(set(goals) == set(SOURCE) and all(x>=0 and math.isfinite(x) for x in goals.values()),
                  "endpoints")
            gates = v["gate"][dom]
            check(set(gates)==set(GATES), "gate coverage")
            for z in gates.values():
                verify_gate(z,size*7)
            check(len({(z["good"],z["bad"]) for z in gates.values()})==1, "gate labels differ")
            for key,(a,b) in GOAL.items():
                confirm(prefix+key, goals[a]-goals[b], size)
            confirm(prefix+"brier",gates["calibrated"]["brier"]-gates["rank"]["brier"],size)
        target = sets["adaptive"]
        for suffix,base in BASES.items():
            ref = sets[base]
            for name,metric,cases in (("tracking","mean",CLEAN),("drift","drift",PULSES),
                                      ("recovery","residual",PULSES)):
                confirm(name+suffix,avg(target,metric,cases)-avg(ref,metric,cases),n)
            for angle,case in zip(ANGLES,PULSES):
                confirm("recovery"+angle+suffix,target[case]["residual"]-ref[case]["residual"],n)
    for k in PRIMARY:
        passed = all(contrast(v,k)["ci"][1] < 0 for v in doc["tasks"].values())
        check(doc["decisions"][k] is passed, k+" verdict")


def share(n, total):
    return f"{100*n/total:.1f}%" if total else "无分母"


EDITS = {"object":"遮物体", "background":"遮背景", "swap":"背景反色"}


def effect(record):
    lo,hi = record["ci"]
    check(lo<=hi, "fruit interval")
    return f'{num(record["diff"],True)} [{num(lo,True)}, {num(hi,True)}]'


def annotations(fruit):
    check(set(fruit)==set(DOMAINS), "fruit domains")
    edits, contrasts = [],[]
    for d,label in DOMAINS.items():
        f = fruit[d]
        n,m = f["n"],f["valid"]
        check(n==32 and type(m) is int and 0<m<=n and type(f["side"]) is int and
              f["side"]>0 and f["base"]>=0, "fruit count or patch")
        check(set(f["edits"])==set(EDITS), "fruit interventions")
        for key,name in EDITS.items():
            r = f["edits"][key]
            check(min(r["mean"],r["move"])>=0 and abs(r["mean"]-f["base"]-r["diff"])<1e-7,
                  "fruit change")
            edits.append([label,name,m*7,num(f["base"]),num(r["mean"]),effect(r),num(r["move"])])
        observed = f["edits"]["object"]["mean"]-f["edits"]["background"]["mean"]
        check(abs(observed-f["contrast"]["diff"])<1e-7, "unequal fruit contrast")
        contrasts.append([label,n,m,n-m,f["side"],effect(f["contrast"])])
    return edits,contrasts


def study(doc, training):
    verify(doc)
    tasks = doc["tasks"]
    annotated = training["fruit"]
    edits,contrasts = annotations(annotated)
    pairs,goals,gate,controls,phases,prob = [[] for _ in range(6)]
    for t,name in TASK.items():
        a = tasks[t]
        for k,title in PRIMARY.items():
            r = a["paired"][k]
            counts = f'{r["better"]}/{r["equal"]}/{r["worse"]}'
            pairs.append([name,title,interval(r),f'{r["seed_win"]}/7',counts])
        for d,label in DOMAINS.items():
            size = a[d+"_n"]
            goals.append([name,label,size,*(num(a["goals"][d][k]) for k in SOURCE)])
            for key in GATES:
                z = a["gate"][d][key]
                gate.append([name,label,SOURCE[key],z["n"],share(z["good"],z["n"]),
                             num(z["forecast"]),num(z["auc"]),num(z["brier"]),
                             z["accepted"],share(z["accepted"],z["n"]),
                             share(z["good_accepted"],z["accepted"])])
            tag = "sim_" if d=="sim" else ""
            prob.append([name,label,interval(a["paired"][tag+"brier"]),
                         interval(a["paired"][tag+"calibrated_rank"])])
        for c,title in CTRL.items():
            v = a["sets"][c]
            controls.append([name,title,a["loop_n"]*7,
                             *(num(avg(v,k,CLEAN)) for k in ("mean","follow","gain")),
                             *(num(avg(v,k,PULSES)) for k in ("mean","gain","drift","residual"))])
        for suffix,base in BASES.items():
            phases.append([name,CTRL[base],*(interval(a["paired"]["recovery"+angle+suffix])
                                            for angle in ANGLES)])

    def changes(k):
        return "、".join(num(contrast(tasks[t],k)["diff"],True) for t in TASK)

    fruit = tasks["fruit"]
    p = fruit["paired"]
    g = fruit["gate"]["real"]
    supported = [CTRL[BASES[s]] for s in ("_pose","_joint","_history")
                 if doc["decisions"]["recovery"+s]]
    ablation = ("相较于"+"、".join(supported)+"的消融，完整门控均降低了三任务恢复残差。"
                if supported else "三个直接通道均未达到跨三任务降低恢复残差的标准。")
    verdict = {k:"支持" if yes else "未获支持" for k,yes in doc["decisions"].items()}
    text = [
        "# Sim V1.8｜视觉语义解耦与线性引导上的自适应残差控制",
        "积木颜色匹配、水果入篮、顺序按钮　｜　A10 CPU　｜　离线示范与独立 MuJoCo",
        "## 摘要",
        "**水果等面积遮挡**　遮物体减遮背景的一秒目标误差，仿真示范为 "+
        effect(annotated["sim"]["contrast"])+" mm，真机示范为 "+effect(annotated["real"]["contrast"])+
        " mm。方括号为 95% 区间。仅在指定起点中可点标的子集上比较，点标窗口可能包括其他像素。",
        "**视觉修正**　水果真机示范中，旧拒绝头与新排序头的平均 AUC 分别为 "+
        num(g["reject"]["auc"])+"、"+num(g["rank"]["auc"])+"。概率校准使 Brier 分数变化 "+
        interval(p["brier"])+"。校准头相对原 D 的目标误差变化 "+interval(p["calibrated_d"])+" mm。",
        "**闭环控制**　固定原 D，按积木、水果、按钮排列。自适应减线性引导的恢复残差为 "+
        changes("recovery")+" mm，自适应减运动学增强头为 "+changes("recovery_kine")+" mm。"+ablation,
        "**证据范围**　50,211 项主流程评分，水果点标另列。视觉实验为离线预测，闭环为独立 MuJoCo 一秒无接触片段。"
        "未进行官方仿真整局或真机执行，不推算任务成功率。",
        "[逐种子差值与工况明细](V18_tables.md) · [冻结协议](../../experiments/v1.8/PROTOCOL.md)"
        " · [复现说明](../../experiments/v1.8/README.md)",
        "## 一、实验目的",
        "[V1.7](../v1.7/V17.md) 中，高色度候选和背景的遮挡面积不同，水果视觉修正的收益判断跨域退化。"
        "在控制扰动幅度后，运动学增强头相对匹配头降低了恢复残差，仍未追平线性引导。"
        "本轮控制遮挡面积，分开测量收益排序与概率校准，并检验自适应残差能否在多相位持续变速下改善跟踪和恢复。",
        "## 二、整体结论",
        "每项主检验要求三个任务的配对 95% 区间上界均小于零。前两项取真机示范，后六项取独立闭环。"
        "差值为前者减后者。去除某通道的对照保留其他输入，负差支持保留该通道。仅按未舍入值判定。",
        table("差值方向|跨三任务判定|分任务实测",
              [[title,verdict[k],result_text(tasks,k)] for k,title in PRIMARY.items()]),
        "## 三、实验方法",
        "### 1. 数据和固定预算",
        "每任务 96 条仿真拟合轨，每轨 64 个起点。沿用原视觉头的 64 轨，原门控的 16 轨按整轨分为排序拟合 12 轨、"
        "校准拟合 4 轨。其余 16 轨用于控制训练。原 D 保持历史训练范围。真机示范复核限于原训练范围。"
        "原 45 条验证和 45 条盲测继续封存。缺少独立根布局标识，不能据此声称未见布局泛化。",
        "固定种子 261270–261276。每任务每种子，排序 700 步、校准 100 步、四个控制门各 1,000 步。"
        "合计 126 个拟合模块、100,800 步，采用终点参数。AdamW 学习率 0.001，每批 256 条。与旧拒绝头比较时，目标函数和拟合分区均有变化。"
        "比较校准前后则使用同一排序头。",
        "### 2. 水果物体点标和背景干预",
        "仿真和真机示范各按等距中点抽取 32 轨。研究 Agent 依据当前帧逐一标记可辨认的水果与背景位置。"
        "没有官方物体标注，点标不能替代像素分割。分别在当前帧与前两帧的相同坐标，对等大正方形进行干预。"
        "遮物体或遮背景以 RGB 127 填充。背景反色只把背景窗口中的每个通道改为 255 减原值。"
        "固定位置可能受物体运动影响。干预前后均以冻结的单帧、多帧、物体候选三头等权预测。"
        "点标仅作诊断，不输入训练或控制策略。",
        "### 3. 收益排序与概率校准",
        "以原 D 为锚点，令 V 为原图预测。固定正向取 Q = D + 0.25 × (V−D)。"
        "训练中的收益为 D 的双臂最大一秒末点误差减 Q 的误差，严格为正才标记有益。"
        "排序头基于起点可得的 12 个特征，二元交叉熵与按连续收益高低构造的成对排序损失等权。"
        "将同批前后两半配对，收益相等的排序损失置零。在留出的仿真拟合轨上做 Platt 校准，斜率为 exp(a)，初始 a 和截距均为零。未来示范仅作监督与评分。"
        "旧拒绝头、排序头和校准头均在输出概率不低于 0.6 时接受 Q，其余保持 D。",
        "### 4. 线性引导和残差门控",
        "所有控制器均用原 D 的首包目标，视觉输出不下发。保留线性引导和冻结的运动学增强头。"
        "原始残差乘 0 对应线性引导，乘 1 对应运动学增强头。新门控在后三次反馈更新中预测标量增益，"
        "经 sigmoid 限于 0 至 1。残差缩放后和线性修正合并，每臂限幅 50 mm。首包保持不变。",
        "四个门均为 68→32→1，隐藏层采用 SiLU。保留运动学增强的干净与受扰配对训练、Smooth L1 跟踪损失"
        "和等权配对误差差损失，另加权重 0.25 的门后残差均方惩罚，残差按 50 mm 归一化。控制输入只用当时测量或历史信息。",
        "完整门控额外读取标准化当前关节角。三个消融分别将当前双臂姿态的 6 维欧拉角、12 维当前关节角、"
        "前 50 ms 的 26 维历史差分置零后独立训练。差分包含夹爪。各消融只屏蔽门控直接输入，"
        "原 D 和冻结的运动学增强头沿用屏蔽当前绝对关节角的输入，短程预测仍可间接携带部分信息。",
        "### 5. 多相位持续变速与计分",
        "零速起步，观测 20 Hz、控制 30 Hz、积分 300 Hz。第 k 拍向名义位置推进剩余距离的 "
        "0.65 + 0.30 sin(2πk/15 + φ) 倍，k 从 1 至 30。φ 取 0°、120° 和 240°。"
        "每相位设无扰和连续波。第 5 至 20 拍在滤波后沿世界 Y 轴给两臂反向叠加 "
        "20 sin(2π(k−4)/16) mm，符号按起点固定。改变的是驱动响应相位，外扰时钟不变。",
        "每拍取两臂三维距离较大者。相对示范和名义指令的误差分别在 30 拍上平均。"
        "受扰末十拍与同起点、同控制、同相位的无扰轨迹比较名义指令和实际位置，分别得到指令偏移和恢复残差。"
        "后者不度量恢复时间。三相位等权，按整轨及种子配对重抽 4,000 次，抽样种子 261285，"
        "报告未作多重比较校正的百分位区间。分相位分析与点标干预均属诊断。",
        "331 条仿真和 308 条真机复核示范，每轨一起点、七种目标，共 31,311 项。"
        "在 V1.7 的 135 个闭环起点内按中点再抽积木 18、水果 31、按钮 26 轨。六控制、六工况、七种子，共 18,900 分支。"
        "复核并复用线性引导和运动学增强头的 0° 分支 2,100 条。新增 16,800 条，"
        "另计 84 次历史复现和 4 次预试。相较上轮少用 210 个执行单位。",
        "## 四、实验结果",
        "### 1. 水果等面积子集",
        "窗口边长以像素计。末列为遮物体减遮背景的目标误差，单位 mm。正差表示遮物体造成的误差更大。"
        "未纳入点标的轨迹仍完整计入主流程。",
        table("域|预抽轨数|可标注|未标注|边长|等面积差 [95% 区间]",contrasts),
        "下表仅计可标注轨迹，每轨七种子。均以 mm 计。最后一列量化预测相对原图移动了多少，不判定好坏。",
        table("域|干预|次数|原图误差|干预误差|误差变化 [95% 区间]|预测移动",edits),
        "### 2. 全量目标误差与排序质量",
        "每轨七种子等权，单位 mm。视觉置零只清零标准化图像输入。拒绝的样本按原 D 计入。",
        table("任务|域|整轨|"+"|".join(SOURCE.values()),goals),
        "每轨每种子一次决策。实际有益率按 Q 相对原 D 计算，接受中有益率以各自接受数为分母。"
        "AUC 度量对有益和无益样本的排序，按种子求平均，0.5 表示与随机排序相当。"
        "Brier 为预测概率与有益标签的均方误差，越低越好。概率与两项分数均无量纲。",
        table("任务|域|判断方法|决策|实际有益率|平均概率|AUC|Brier|接受数|接受率|接受中有益率",gate),
        "校准头减排序头，负差表示改善。两列均附 95% 区间。正斜率映射保留排序，但可能改变阈值决策。",
        table("任务|域|Brier 差|目标误差差，mm",prob),
        "### 3. 闭环跟踪和恢复",
        "误差与偏移单位为 mm，增益无量纲。每工况次数为起点数乘七种子。对每个条件等权平均三个相位。",
        table("任务|控制|每工况次数|无扰示范|无扰指令跟随|无扰增益|受扰示范|受扰增益|指令偏移|恢复残差",controls),
        "按相位比较自适应减各对照的末十拍恢复残差，单位 mm。每格为均值差和 95% 区间。",
        table("任务|对照|0°|120°|240°",phases),
        "### 4. 八项主检验",
        "单位 mm。负差种子按各自均值统计。逐轨低、平、高按每轨七种子平均差计数。",
        table("任务|对照|差值 [95% 区间]|负差种子|逐轨低/平/高",pairs),
        "<!-- plots -->",
        "## 五、问题分析",
        "**实测**　真机示范中，校准前后 Brier 的比较为"+result_text(tasks,"brier")+
        "，目标误差的比较为"+result_text(tasks,"calibrated_rank")+"。"
        "闭环中，自适应相对运动学增强头的无扰跟踪为"+result_text(tasks,"tracking_kine")+
        "，相对线性引导的指令偏移为"+result_text(tasks,"drift")+"。",
        "**推断**　等面积控制了被修改的像素数，两区仍可能在位置、纹理及遮挡边缘上不同。"
        "仿真拟合得到的校准关系在真实示范上可能偏移。即使概率更准，固定接受阈值也没有考虑误差变化的幅度。"
        "消融仅刻画冻结基线条件下各直接输入的增量价值，区间覆盖零不足以说明某类传感信息没有作用。",
        "**待验证假设**　背景纹理、物体可见度和图像运动可能共同影响目标预测。"
        "增益偏小可能限制了有益修正，增益偏大则可能放大反馈偏移，仍需对照恒定增益和其他驱动周期。",
        "## 六、下一步计划",
        "保留原 D、线性引导和运动学增强头。以独立复标和逐帧位置核对等面积干预，比较按误差幅度加权的接受决策。"
        "先在同一冻结残差上引入恒定增益基线，再检验相位、周期和增益的交互。新方案另行冻结。",
        "评分清单 SHA-256 为 "+doc["score_sha256"]+"。"
    ]
    return "\n\n".join(text)+"\n"


def appendix(doc, training, models):
    check(training["heads"] == 126 and training["steps"] == 100800, "budget")
    losses,pairs,timed,trials = [],[],[],[]
    for t,label in TASK.items():
        a = doc["tasks"][t]
        for k,(network,steps,size) in NETWORKS.items():
            vals = [models[t,i]["models"][k] for i in doc["seeds"]]
            check(all(v["parameters"]==size and v["steps"]==steps and
                      len(v["loss"])==steps//100 and all(math.isfinite(x) for x in v["loss"])
                      for v in vals), "training records")
            losses.append([label,network,size,steps," / ".join(f'{v["loss"][-1]:.5f}' for v in vals)])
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
                               ("mean","end","follow","arrival","drift","residual","gain"))])
                timed.append([label,method,case,num(d["p95_ms"]),f'{d["ik"]}/{n*30}',
                              f'{d["caps"]}/{n*3}'])
    return "\n\n".join([
        "# Sim V1.8｜配对统计、分相位读数与训练记录",
        "## 预算与训练",
        "种子按 261270–261276 排列。末段损失为最后 100 步的均值。各模块训练目标不同，损失不宜直接横比。"
        "控制模块只拟合标量门控，参数量不含冻结的残差网络。",
        table("任务|网络|参数量|步数|逐种子末段损失",losses),
        "## 配对差",
        "目标和控制误差单位 mm。Brier 差无量纲。积木、水果、按钮的仿真、真机示范及闭环分母依次为 "
        "99/72/18、100/129/31、132/107/26 轨，各七种子。负差表示前者更低，极值取逐轨七种子平均差。"
        "未标相位的无扰跟踪、受扰指令偏移和恢复残差均在相应的三个相位上等权合并。",
        table("任务|对照|配对差 [95% 区间]|改善种子|逐种子差|最小 / 最大单轨差",pairs),
        "## 闭环逐组读数",
        "误差与偏移单位 mm。示范均值与名义指令误差按 30 拍统计。末拍相对示范，"
        "第 8 拍位置偏移、末十拍指令偏移与恢复残差相对同相位的自身无扰执行。"
        "增益为三次更新的门值均值，线性和运动学增强头分别记为 0、1。"
        "每组次数为对应闭环轨迹数乘七种子，所有控制器均用原 D。",
        table("任务|控制|工况|次数|示范均值|示范末拍|名义指令|第 8 拍偏移|指令偏移|恢复残差|增益",trials),
        "## 回调与干预",
        "复用分支保留历史计时，新增分支记录本轮计时。每次执行四次策略回调，不计物理积分和传输。"
        "逆解和修正分别按 30 拍与三次更新计。",
        table("任务|控制|工况|回调 P95，ms|逆解触限/拍|修正达限/更新",timed),
        "[返回主报告](V18.md)"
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
    unit = "单位 mm"
    return ('<figure><figcaption>'+title+'</figcaption>'+"".join(svg)+
            '</svg><small>'+unit+'。圆点为均值差，线段为 95% 区间，各图横轴范围独立。</small></figure>')


def render(main, extra, tasks):
    from markdown_it import MarkdownIt
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    body = parser.render(main.replace("<!-- plots -->", "PLOTS"))
    body = body.replace("<p>PLOTS</p>", "".join(figure(tasks, k) for k in PRIMARY))
    body = body.replace('href="V18_tables.md"', 'href="#extra"')
    body = re.sub(r'<a href="\.\./[^"]+">([^<]+)</a>', r'\1', body)
    other = parser.render(extra).replace('href="V18.md"', 'href="#study"')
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
            '<title>Sim V1.8 · 视觉语义解耦与自适应残差控制</title><style>'+style+'</style></head>'
            '<body><nav>MANIPARENA · SIM V1.8 <a href="#study">研究结果</a>'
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
    read_all = lambda: (read(work/"training.json"),
                        {(t, s): read(work/f"train_{t}_{s}.json") for t in TASK for s in doc["seeds"]})
    md, detail = study(doc, read_all()[0]), appendix(doc, *read_all())
    page = render(md, detail, doc["tasks"])
    folder = work/"publish/reports/v1.8"
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder/"V18.md", folder/"V18_tables.md", work/"V18.html", work/"checks.json"]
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
