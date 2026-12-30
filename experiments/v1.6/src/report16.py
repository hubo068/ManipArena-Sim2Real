"""V1.6 paired estimates, tables and checked SVG graphics."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"v1.1/src"))
from report11 import TASK, audit_tables, check, interval, num, read, result_text, table

SOURCE = dict(d="原 D", visual="原图 V", blank="视觉置零", shuffle="视觉错配",
              single="单帧", multi="多帧", object="物体候选",
              zero_single="单帧置零", zero_multi="多帧置零", zero_object="物体候选置零",
              quarter="固定正向", direction="原方向头", finite="有限步方向头", innovation="视觉增量")
CTRL = dict(linear_goal="线性引导", pair="配对头", kine="运动学增强头")
CASE = dict(clean="直接无扰", y20="直接短脉冲", wave="直接连续波",
            slew="变速无扰", slew_y20="变速短脉冲", slew_wave="变速连续波")
CLEAN = ("clean", "slew")
PULSES = tuple(k for k in CASE if k not in CLEAN)
COUNTS = dict(blocks=(72,99,32), fruit=(129,100,56), buttons=(107,132,47))
DOMAINS = dict(real="真机示范", sim="仿真示范")
GOAL = dict(visual_d=("visual","d"), visual_blank=("visual","blank"),
            visual_shuffle=("visual","shuffle"), single_zero=("single","zero_single"),
            multi_zero=("multi","zero_multi"), object_zero=("object","zero_object"),
            innovation_d=("innovation","d"), finite_d=("finite","d"),
            finite_direction=("finite","direction"), finite_quarter=("finite","quarter"))
CROSS = dict(domain="visual_d", image_domain="visual_blank")
PRIMARY = dict(visual_blank="原图 V−视觉置零", innovation_d="视觉增量−原 D",
               finite_d="有限步方向头−原 D", finite_direction="有限步方向头−原方向头",
               tracking="无扰跟踪 · 运动学增强头−线性引导",
               drift_pair="指令偏移 · 运动学增强头−配对头",
               recovery_pair="恢复残差 · 运动学增强头−配对头",
               recovery="恢复残差 · 运动学增强头−线性引导")
PAIRS = {}
for prefix, label in (("", "真机示范"), ("sim_", "仿真示范")):
    for key,(a,b) in GOAL.items():
        PAIRS[prefix+key] = label+" · "+SOURCE[a]+"−"+SOURCE[b]
TAIL = dict(recovery="residual", drift="drift")
BASES = {"":"linear_goal", "_pair":"pair"}
for suffix, base in BASES.items():
    methods = " · 运动学增强头−"+CTRL[base]
    PAIRS["tracking"+suffix] = "无扰跟踪"+methods
    for prefix,metric in (("recovery","恢复残差"), ("drift","指令偏移")):
        key = prefix+suffix
        PAIRS[key] = metric+methods
        for case in PULSES:
            PAIRS[key+"_"+case] = CASE[case]+metric+methods


def contrast(v, k):
    return v["paired"][k]


def verify_direction(z, n):
    hist = z["hist"]
    check(len(hist) == 3 and all(type(x) is int and x >= 0 for x in hist)
          and sum(hist) == n, "direction histogram")
    check(0 <= z["wins"] <= n-hist[1], "wins with nonzero displacement")
    check(all(0 <= z[key] <= 1 for key in ("positive","neutral","accuracy","brier"))
          and z["positive"]+z["neutral"] <= 1+1e-7, "direction metrics")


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
            verify_direction(v["direction"][dom], size*7)
            for key,(a,b) in GOAL.items():
                confirm(prefix+key, goals[a]-goals[b], size)
        for key,metric in CROSS.items():
            e = v[key]
            interval(e)
            check(len(e["seeds"]) == 7 and all(abs(s-r-z)<1e-7 for s,r,z in
                  zip(p["sim_"+metric]["seeds"],p[metric]["seeds"],e["seeds"])),
                  "domain order or mismatch")
        target = sets["kine"]
        for suffix,base in BASES.items():
            ref = sets[base]
            confirm("tracking"+suffix, sum(target[c]["mean"]-ref[c]["mean"] for c in CLEAN)/2, n)
            for prefix,metric in TAIL.items():
                differences = []
                for case in PULSES:
                    delta = target[case][metric]-ref[case][metric]
                    confirm(prefix+suffix+"_"+case, delta, n)
                    differences.append(delta)
                confirm(prefix+suffix, sum(differences)/len(PULSES), n)
    for k in PRIMARY:
        passed = all(contrast(v,k)["ci"][1] < 0 for v in doc["tasks"].values())
        check(doc["decisions"][k] is passed, k+" verdict")


def comparison(d):
    lo,hi = d["ci"]
    return "降低" if hi < 0 else "升高" if lo > 0 else "区间覆盖零"


def study(doc, training):
    verify(doc)
    tasks = doc["tasks"]
    verdict = {k: "支持" if passed else "未获支持" for k,passed in doc["decisions"].items()}
    pairs, goals, direction, control, pulse, domain, policies, heads = [], [], [], [], [], [], [], []
    for t,name in TASK.items():
        v = tasks[t]
        p = v["paired"]
        for k,label in PRIMARY.items():
            r = p[k]
            counts = f'{r["better"]}/{r["equal"]}/{r["worse"]}'
            pairs.append([name,label,interval(r),f'{r["seed_win"]}/7',counts])
        for key,metric in CROSS.items():
            domain.append([name, "V−D" if key=="domain" else "V−置零",
                           interval(p["sim_"+metric]),interval(p[metric]),interval(v[key])])
        for d,label in DOMAINS.items():
            z = v["direction"][d]
            prefix = "sim_" if d=="sim" else ""
            direction.append([name,label,v[d+"_n"]*7,*(num(z[k]) for k in
                              ("positive","neutral","accuracy","brier")), *z["hist"],z["wins"]])
            goals.append([name,label,v[d+"_n"],*(num(v["goals"][d][s]) for s in
                          ("d","visual","blank","shuffle","innovation"))])
            heads.append([name,label,*(interval(p[prefix+k+"_zero"]) for k in
                          ("single","multi","object"))])
            policies.append([name,label,v[d+"_n"],*(num(v["goals"][d][s]) for s in
                             ("d","quarter","direction","finite"))])
        for c,label in CTRL.items():
            results = v["sets"][c]
            control.append([name,label,results["clean"]["count"],
                            *(num(sum(results[case][k] for case in CLEAN)/2)
                              for k in ("mean","end","follow")),
                            *(num(sum(results[case][k] for case in PULSES)/4)
                              for k in ("mean","drift","residual"))])
        for case in PULSES:
            pulse.append([name,CASE[case],
                          *(num(v["sets"][c][case][k]) for k in ("drift","residual") for c in CTRL)])

    def changes(k):
        return "、".join(num(contrast(tasks[t],k)["diff"],True) for t in TASK)

    fruit = tasks["fruit"]
    fp = fruit["paired"]
    fq = fruit["image_domain"]
    transfer = ("真机示范中，视觉相对置零的表现比仿真差" if fq["ci"][1]<0 else
                "真机示范中，视觉相对置零的表现比仿真好" if fq["ci"][0]>0 else
                "该区间覆盖零，无法确定视觉相对置零的表现是否发生变化")
    text = [
        "# Sim V1.6｜视觉有效信息提取与闭环指令稳定性",
        "积木颜色匹配、水果入篮、顺序按钮　｜　A10 CPU　｜　离线示范与独立 MuJoCo",
        "## 摘要",
        "**水果跨域诊断**　与视觉置零相比，使用原图特征的一秒目标误差在仿真示范中变化 "+
        interval(fp["sim_visual_blank"])+" mm，在真机示范中变化 "+interval(fp["visual_blank"])+
        " mm。前者减后者为 "+interval(fq)+" mm。"+transfer+"。方括号为 95% 区间。",
        "**视觉增量与方向监督**　以下按积木、水果、按钮排列。只用原图与置零预测之差修正原 D，"
        "真机示范的末点误差相对 D 变化 "+changes("innovation_d")+" mm。改用有限步长下的双臂误差监督，"
        "相对原方向头变化 "+changes("finite_direction")+" mm，相对 D 变化 "+changes("finite_d")+" mm。",
        "**闭环**　目标固定为原 D。运动学增强头相对原配对头的末段指令偏移变化 "+
        changes("drift_pair")+" mm，实际恢复残差变化 "+changes("recovery_pair")+
        " mm。相对线性引导，恢复残差变化 "+changes("recovery")+" mm。负值表示误差下降。",
        "**证据范围**　共 79,632 项评分。视觉修正只做离线估计。独立 MuJoCo 仅执行一秒无接触片段，"
        "没有将新方向头与新控制头串联。未进行官方仿真整局或真机执行，不能推算任务成功率。",
        "[逐种子差值与工况明细](V16_tables.md) · [冻结协议](../../experiments/v1.6/PROTOCOL.md)"
        " · [复现说明](../../experiments/v1.6/README.md)",
        "## 一、实验目的",
        "[V1.5](../v1.5/V15.md) 中，水果视觉修正相对原 D 的优势由仿真转至真机示范时反转。"
        "本轮先比较各视觉头使用图像与置零时的差异，再检查按实际步长监督方向是否有效。"
        "在独立闭环中，考查让关节和末端同步扰动能否抑制反馈后持续的指令偏移，并改善轨迹恢复。",
        "## 二、整体结论",
        "每项主假设独立判定，要求三个任务的配对 95% 区间上界全部小于零。"
        "区间全负记改善，全正记退化，覆盖零时证据不足。前四项用真机示范复核，后四项用独立闭环。"
        "跨域与分头诊断单列，不能代替主检验。",
        table("差值方向|跨三任务判定|分任务实测",
              [[label,verdict[k],result_text(tasks,k)] for k,label in PRIMARY.items()]),
        "## 三、实验方法",
        "### 1. 数据隔离与固定预算",
        "每任务采用 96 条仿真拟合轨，每轨 64 个窗口。64 轨沿用 V1.2 视觉模型的训练划分，"
        "另外两组各 16 轨分别用于方向监督和控制训练。原 D 沿用历史训练范围。"
        "原 45 条验证和 45 条盲测继续封存。没有独立根布局标识，无法确认未见布局泛化。",
        "种子 261270–261276。每任务每种子训练一个方向头和两个控制头，分别更新 800、2,000、2,000 步。"
        "共 63 个网络、100,800 次更新，固定终点权重。AdamW 学习率 0.001，权重衰减 0.0001，每批 256 条。",
        "### 2. 水果优先的视觉对照",
        "沿用单帧、多帧和物体候选三头的冻结权重，原图预测等权平均得到 V。分别将各头的 192 维标准化视觉输入置零，"
        "保留本体和原 D，三头置零预测的均值记为 Z。错配对照将视觉特征在同任务、同域内沿轨迹顺序循环后移一位。"
        "视觉增量目标为 D + 0.25 × (V−Z)，用同一组权重对图像输入的响应单独修正 D。",
        "先在各域内配对计算 V 与 D、V 与 Z 的误差差，再以仿真差减真机示范差。负值表示转到真机示范后 V 相对该基线表现变差。"
        "两域的种子配对，整轨独立抽样。运动与场景构成也可能改变，跨域差值不能直接归因于相机。",
        "### 3. 有限步长方向监督",
        "候选目标为 D + α × (V−D)。比较 α 为 −0.25、0、+0.25 时的双臂最大末点误差。"
        "正向误差严格最小记 1，反向严格最小记 0，保持 D 最好或出现最小值并列时记 0.5。"
        "沿用原方向头的 12 维起点输入和逻辑回归，用二元交叉熵拟合软标签。"
        "概率不低于 0.6 选正向，不高于 0.4 选反向，其他保留 D。未来示范仅用于训练标签和事后评分。"
        "原方向头沿用 V1.5 的局部内积监督。固定正向对照总取 α = 0.25。",
        "### 4. 运动学增强、变速响应与扰动",
        "原 D 决定首包目标，随后三次根据实际反馈纠偏。两个学习头使用相同的 68→64→64→6 网络、"
        "初始参数、批次顺序、配对恢复损失和每臂 50 mm 合并修正限制。每批 128 对，"
        "以 Smooth L1 拟合示范，同时等权约束原样本与扰动样本的预测误差之差。",
        "原配对头沿用 V1.5 的末端位置与位移差增强，关节读数不变。运动学增强头在 12 维关节空间施加周期 0.8 s 的正弦扰动，"
        "幅度按标准差 0.028 rad 的零均值高斯分布抽取。每个起点共享相位，用正运动学重建当前与前 50 ms 的"
        "末端位姿变化，同步更新关节和差分。两组增强的输入和标签随扰动方式变化。",
        "所有工况零速起步。观测 20 Hz、控制 30 Hz、积分 300 Hz。直接执行组以当拍名义位置指令为驱动。"
        "变速组从起点位置开始，每拍沿上次驱动指向当前名义指令的方向前进 β 倍距离。"
        "第 k 拍 β = 0.65 + 0.30 × sin(2πk/15)，k 从 1 至 30。滤波改变整段位置响应，"
        "同时引入滞后，不改变时钟，也不规定实际运动速度。",
        "两组均含无扰、短脉冲和连续波。扰动在滤波后叠加，按冻结符号沿世界 Y 轴对双臂作反向偏移。"
        "短脉冲在第 5–8 拍注入 20 mm，连续波在第 5–20 拍注入 20 × sin(2π(k−4)/16) mm。"
        "直接执行组的线性引导与原配对头按位置和名义指令逐拍复核 V1.5。",
        "### 5. 计分与推断",
        "每拍取两臂距离较大者。示范跟踪误差和指令跟随误差分别相对示范和名义指令，均统计 30 拍。"
        "末十拍对照同起点、同控制器、同响应方式的无扰执行。指令偏移比较两条名义指令，恢复残差比较两条实际轨迹。"
        "先在轨迹与种子内等权合并两项无扰或四项受扰，再求配对差。残差不表示恢复用时。",
        "331 条仿真复核和 308 条真机训练范围复核示范，每轨一个起点，14 种目标共 62,622 项。"
        "闭环预选积木 32、水果 56、按钮 47 轨，各三控制、六工况、七种子，共 17,010 分支。"
        "预试 4 次、历史复现 84 次另计。按种子与整轨独立有放回重抽 4,000 次，抽样种子 261285。"
        "报告百分位区间，未作多重比较校正。先求差和判定，再舍入。",
        "## 四、实验结果",
        "### 1. 水果跨域退化与视觉表征",
        "水果真机示范中，各头输入原图特征相对置零时的末点误差变化依次为"+
        "、".join(SOURCE[k]+" "+num(fp[k+"_zero"]["diff"],True)+" mm（"+comparison(fp[k+"_zero"])+"）"
                for k in ("single","multi","object"))+"。各头均用自己的置零输出作配对对照。",
        "下表为一秒末点平均误差，每轨七种子等权，单位 mm，越低越好。置零与错配均保留原 D 和本体输入。",
        table("任务|来源|整轨|原 D|原图 V|置零 Z|视觉错配|视觉增量",goals),
        "各头的原图误差减去本头置零误差，单位 mm。下文方括号均为 95% 区间。",
        table("任务|来源|单帧|多帧|物体候选",heads),
        "两域内按整轨与种子配对，末列在域间仅按种子配对。差值单位为 mm。",
        table("任务|对照|仿真示范差|真机示范差|仿真差减真机差",domain),
        "### 2. 八项主检验",
        "单位 mm。负差种子按各自均值的符号统计。逐轨低、平、高按每轨七种子平均差计数。",
        table("任务|对照|差值 [95% 区间]|负差种子|逐轨低/平/高",pairs),
        "<!-- plots -->",
        "### 3. 方向监督与实际修正",
        "同域同起点的一秒末点误差，单位 mm。固定正向总是走四分之一步。",
        table("任务|来源|整轨|原 D|固定正向|原方向头|有限步方向头",policies),
        "按轨迹与种子的组合计数。正向与中性占比对应监督标签 1 和 0.5。准确率比较实际三选一与评分标签，"
        "Brier 列为预测值相对软标签的均方误差。末四列为新方向头的选择次数和严格胜过 D 的次数。",
        table("任务|来源|组合数|正向占比|中性占比|准确率|Brier|反向|保持|正向|胜 D 数",direction),
        "### 4. 固定原 D 的独立闭环",
        "单位 mm。每工况次数为起点数乘七种子。无扰列等权合并两种响应，末拍相对示范，指令跟随相对名义指令。"
        "受扰列等权合并四种工况。",
        table("任务|控制|每工况次数|无扰示范|无扰末拍|无扰指令跟随|受扰示范|受扰指令偏移|恢复残差",control),
        "以下逐工况比较末十拍结果，单位 mm。前三个数为名义指令偏移，后三个数为实际恢复残差。"
        "两组均按线性引导、配对头、运动学增强头排列。",
        table("任务|工况|线性偏移|配对偏移|增强偏移|线性残差|配对残差|增强残差",pulse),
        "## 五、问题分析",
        "**实测**　真机示范中，原图 V 相对错配的结果为"+result_text(tasks,"visual_shuffle")+
        "。有限步方向头相对固定正向的结果为"+result_text(tasks,"finite_quarter")+
        "。独立闭环中运动学增强头相对线性引导的指令偏移为"+result_text(tasks,"drift")+
        "，相对配对头的无扰示范误差为"+result_text(tasks,"tracking_pair")+"。",
        "**推断**　置零特征也可能落在训练分布以外。单头的图像响应与三头平均的误差不满足简单加和关系。"
        "即使方向标签更贴近有限步决策，也仍需起点特征提供足够信息。闭环中指令偏移和实际恢复残差分别反映"
        "控制输出和运动结果。两者受执行滤波影响，不能用指令跟随误差替代。",
        "**待验证假设**　采用场景匹配的图像干预可进一步区分视觉线索失效与运动组成变化。"
        "运动学增强同时改变了扰动方向与幅值分布，尚不能将控制差异单独归因于关节和末端的一致性。",
        "## 六、下一步计划",
        "保留原 D、线性引导与原配对头。优先在水果任务上固定运动条件，分别干预物体区域和背景。"
        "再匹配末端扰动幅度，单独比较关节一致性，并区分恒定滞后与变速响应。新方案另行冻结。",
        "评分清单 SHA-256 为 "+doc["score_sha256"]+"。"
    ]
    return "\n\n".join(text)+"\n"


def appendix(doc, training, models):
    check(training["heads"] == 63 and training["steps"] == 100800, "budget")
    losses, pairs, timed, trials, cross, units = [], [], [], [], [], []
    for t,label in TASK.items():
        a = doc["tasks"][t]
        for k in ("finite","pair","kine"):
            steps, size = (800,13) if k=="finite" else (2000,8966)
            vals = [models[t,i]["models"][k] for i in doc["seeds"]]
            check(all(v["parameters"] == size and v["steps"] == steps and
                      len(v["loss"]) == steps//400 and all(math.isfinite(x) for x in v["loss"])
                      for v in vals), "training records")
            losses.append([label, "有限步方向头" if k=="finite" else CTRL[k], size, steps,
                           " / ".join(f'{v["loss"][-1]:.5f}' for v in vals)])
        for field in CROSS:
            e = a[field]
            cross.append([label, "V−D" if field=="domain" else "V−置零",
                          interval(e)," / ".join(num(x,True) for x in e["seeds"])])
        for d,name in DOMAINS.items():
            g = a["goals"][d]
            units.append([label,name,a[d+"_n"],*(num(g[k]) for k in
                          ("single","zero_single","multi","zero_multi","object","zero_object"))])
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
                               ("mean","end","follow","arrival","drift","residual"))])
                timed.append([label,method,case,num(d["p95_ms"]),f'{d["ik"]}/{n*30}',
                              f'{d["caps"]}/{n*3}'])
    return "\n\n".join([
        "# Sim V1.6｜跨域差值、配对统计与训练记录",
        "## 预算与训练",
        "种子按 261270–261276 排列。末段损失为最后 400 步的均值，已按尺度归一化。各网络目标不同，损失不宜直接横比。",
        table("任务|网络|参数量|步数|逐种子末段损失",losses),
        "## 各视觉头的末点误差",
        "同头比较原图与视觉置零，单位 mm。每条轨迹七种子等权。",
        table("任务|来源|整轨|单帧|单帧置零|多帧|多帧置零|物体候选|物体候选置零",units),
        "## 跨域差值",
        "取仿真示范差减真机示范差，单位 mm。相同种子配对，轨迹按域独立抽取。负差表示 V 相对该基线的表现转入真机示范后变差。",
        table("任务|对照|跨域差值 [95% 区间]|逐种子差",cross),
        "## 配对差",
        "单位 mm。积木、水果、按钮的仿真、真机示范及闭环分母依次为 99/72/32、100/129/56、132/107/47 轨，各七种子。"
        "负差表示前者误差更低，极值取逐轨七种子平均差。无扰跟踪等权合并两种响应方式，指令偏移与恢复残差等权合并四种受扰工况。",
        table("任务|对照|配对差 [95% 区间]|改善种子|逐种子差|最小 / 最大单轨差",pairs),
        "## 闭环逐组读数",
        "单位 mm。示范均值与名义指令误差按 30 拍统计。末拍相对示范，第 8 拍偏移、末十拍指令偏移与恢复残差相对同响应方式的自身无扰执行。"
        "每组次数为对应闭环轨迹数乘七种子，所有控制器均使用原 D。",
        table("任务|控制|工况|次数|示范均值|示范末拍|名义指令|第 8 拍偏移|指令偏移|恢复残差",trials),
        "## 回调与干预",
        "每次执行四次策略回调，不计物理积分和传输。逆解和修正分别按 30 拍与三次更新计。",
        table("任务|控制|工况|回调 P95，ms|逆解触限/拍|修正达限/更新",timed),
        "[返回主报告](V16.md)"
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
    body = body.replace('href="V16_tables.md"', 'href="#extra"')
    body = re.sub(r'<a href="\.\./[^"]+">([^<]+)</a>', r'\1', body)
    other = parser.render(extra).replace('href="V16.md"', 'href="#study"')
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
            '<title>Sim V1.6 · 视觉有效信息与闭环指令稳定性</title><style>'+style+'</style></head>'
            '<body><nav>MANIPARENA · SIM V1.6 <a href="#study">研究结果</a>'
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
    folder = work/"publish/reports/v1.6"
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder/"V16.md", folder/"V16_tables.md", work/"V16.html", work/"checks.json"]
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
