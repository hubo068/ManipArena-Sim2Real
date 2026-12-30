"""V1.7 paired estimates, tables and checked SVG graphics."""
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
              finite="有限步方向头", reject="主动拒绝", region="遮候选区",
              background="遮背景", gray="去色", light="调暗")
CTRL = dict(linear_goal="线性引导", pair="原配对头", kine="运动学增强头", matched="幅度匹配头")
CASE = dict(clean="直接无扰", y20="直接短脉冲", wave="直接连续波",
            lag="恒定滞后无扰", lag_y20="恒定滞后短脉冲", lag_wave="恒定滞后连续波",
            slew="持续变速无扰", slew_y20="持续变速短脉冲", slew_wave="持续变速连续波")
CLEAN = ("clean", "lag", "slew")
PULSES = tuple(k for k in CASE if k not in CLEAN)
COUNTS = dict(blocks=(72,99,32), fruit=(129,100,56), buttons=(107,132,47))
DOMAINS = dict(real="真机示范", sim="仿真示范")
EDITS = ("region","background","gray","light")
GOAL = dict(visual_d=("visual","d"), visual_blank=("visual","blank"),
            reject_d=("reject","d"), reject_quarter=("reject","quarter"),
            reject_finite=("reject","finite"), **{k+"_visual":(k,"visual") for k in EDITS})
PRIMARY = dict(reject_d="主动拒绝−原 D", reject_quarter="主动拒绝−固定正向",
               drift_matched="指令偏移 · 运动学增强头−幅度匹配头",
               recovery_matched="恢复残差 · 运动学增强头−幅度匹配头",
               drift_pair="指令偏移 · 运动学增强头−原配对头",
               recovery_pair="恢复残差 · 运动学增强头−原配对头",
               recovery="恢复残差 · 运动学增强头−线性引导",
               variable="恢复残差 · 增强减匹配之差 · 变速减恒定滞后")
PAIRS = {}
for prefix, label in (("", "真机示范"), ("sim_", "仿真示范")):
    for key,(a,b) in GOAL.items():
        PAIRS[prefix+key] = label+" · "+SOURCE[a]+"−"+SOURCE[b]
TAIL = dict(recovery="residual", drift="drift")
BASES = {"":"linear_goal", "_pair":"pair", "_matched":"matched"}
for suffix, base in BASES.items():
    for prefix,metric in (("tracking","无扰跟踪"), ("recovery","恢复残差"), ("drift","指令偏移")):
        PAIRS[prefix+suffix] = metric+" · 运动学增强头−"+CTRL[base]
for name,label in (("lag","恒定滞后减直接"),("variable","变速减恒定滞后")):
    for suffix,title in (("","恢复残差"),("_cmd","指令偏移")):
        PAIRS[name+suffix] = title+" · 增强减匹配之差 · "+label


def contrast(v, k):
    return v["paired"][k]


def cross(v):
    yield "visual_blank", "V−置零", v["domain"]
    check(set(v["interventions"]) == set(EDITS), "intervention coverage")
    for k in EDITS:
        yield k+"_visual", SOURCE[k]+"−V", v["interventions"][k]


def verify_gate(z, n):
    check(z["n"] == n and 0 <= z["brier"] <= 1, "decision coverage or Brier")
    ok, bad = z["good_accepted"], z["bad_accepted"]
    check(all(type(z[k]) is int for k in ("good","bad","accepted","good_accepted","bad_accepted"))
          and 0 <= ok <= z["good"] and 0 <= bad <= z["bad"]
          and 0 <= z["accepted"]-ok-bad <= n-z["good"]-z["bad"], "acceptance counts")


def response(sets, metric):
    return [sum(sets[k][metric] for k in PULSES[i:i+2])/2 for i in (0,2,4)]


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
            verify_gate(v["gate"][dom], size*7)
            for key,(a,b) in GOAL.items():
                confirm(prefix+key, goals[a]-goals[b], size)
        for metric, _, e in cross(v):
            interval(e)
            check(len(e["seeds"]) == 7 and all(abs(s-r-z)<1e-7 for s,r,z in
                  zip(p["sim_"+metric]["seeds"],p[metric]["seeds"],e["seeds"])),
                  "domain order or mismatch")
        target = sets["kine"]
        for suffix,base in BASES.items():
            ref = sets[base]
            confirm("tracking"+suffix, sum(target[c]["mean"]-ref[c]["mean"] for c in CLEAN)/3, n)
            for prefix,metric in TAIL.items():
                delta = [a-b for a,b in zip(response(target,metric), response(ref,metric))]
                confirm(prefix+suffix, sum(delta)/3, n)
                if base=="matched":
                    tag = "_cmd" if metric=="drift" else ""
                    confirm("lag"+tag, delta[1]-delta[0], n)
                    confirm("variable"+tag, delta[2]-delta[1], n)
    for k in PRIMARY:
        passed = all(contrast(v,k)["ci"][1] < 0 for v in doc["tasks"].values())
        check(doc["decisions"][k] is passed, k+" verdict")


def share(n, total):
    return f"{100*n/total:.1f}%" if total else "无分母"


def study(doc, training):
    verify(doc)
    tasks = doc["tasks"]
    verdict = {k: "支持" if passed else "未获支持" for k,passed in doc["decisions"].items()}
    pairs, goals, gate, controls, domain, policies, effects, coverage = [[] for _ in range(8)]
    for t,name in TASK.items():
        v = tasks[t]
        p = v["paired"]
        for k,label in PRIMARY.items():
            r = p[k]
            counts = f'{r["better"]}/{r["equal"]}/{r["worse"]}'
            pairs.append([name,label,interval(r),f'{r["seed_win"]}/7',counts])
        for metric, label, e in cross(v):
            domain.append([name,label,interval(p["sim_"+metric]),interval(p[metric]),interval(e)])
        for d,label in DOMAINS.items():
            z = v["gate"][d]
            mask = training["mask"][t][d]
            check(mask["n"] == 3*v[d+"_n"] and 0 <= mask["empty"] <= mask["n"]
                  and 0 <= mask["mean"] <= 1, "mask coverage")
            coverage.append([name,label,mask["n"],mask["empty"],f'{100*mask["mean"]:.2f}%'])
            gate.append([name,label,z["n"],z["accepted"],share(z["accepted"],z["n"]),
                         z["good_accepted"],share(z["good_accepted"],z["accepted"]),
                         z["bad"]-z["bad_accepted"],z["bad"],share(z["bad"]-z["bad_accepted"],z["bad"]),
                         num(z["brier"])])
            goals.append([name,label,v[d+"_n"],*(num(v["goals"][d][s]) for s in
                          ("d","visual","blank",*EDITS))])
            policies.append([name,label,v[d+"_n"],*(num(v["goals"][d][s]) for s in
                             ("d","quarter","finite","reject"))])
        for c,label in CTRL.items():
            results = v["sets"][c]
            controls.append([name,label,results["clean"]["count"],
                             *(num(sum(results[case][k] for case in CLEAN)/3)
                               for k in ("mean","end","follow")),
                             *(num(sum(results[case][k] for case in PULSES)/6)
                               for k in ("mean","drift","residual"))])
        for key, title, tag in (("drift","指令偏移","_cmd"),("residual","恢复残差","")):
            a,b = [response(v["sets"][k],key) for k in ("kine","matched")]
            effects.append([name,title,*(num(x-y,True) for x,y in zip(a,b)),
                            interval(p["lag"+tag]),interval(p["variable"+tag])])

    def changes(k):
        return "、".join(num(contrast(tasks[t],k)["diff"],True) for t in TASK)

    fruit = tasks["fruit"]
    fp = fruit["paired"]
    accept = fruit["gate"]["real"]
    edits = "、".join(SOURCE[k]+" "+num(fp[k+"_visual"]["diff"],True) for k in EDITS)
    shifted = [SOURCE[k] for k,r in fruit["interventions"].items() if r["ci"][0]*r["ci"][1] > 0]
    finding = ("水果两域的干预效应之差，95% 区间不含零的项目为"+"、".join(shifted)
               if shifted else "水果四项干预效应的跨域差值区间均覆盖零")
    text = [
        "# Sim V1.7｜视觉域不变性与运动学增强的独立贡献",
        "积木颜色匹配、水果入篮、顺序按钮　｜　A10 CPU　｜　离线示范与独立 MuJoCo",
        "## 摘要",
        "**水果优先**　真机示范中，四种图像干预相对原图的一秒末点误差变化为 "+edits+
        " mm。"+finding+"。遮挡基于颜色选出的候选区域，无法确认每个像素是否属于水果。",
        "**主动拒绝**　水果真机示范中，接受 "+str(accept["accepted"])+" / "+str(accept["n"])+
        " 次视觉修正，接受后优于原 D 的占比为 "+share(accept["good_accepted"],accept["accepted"])+
        "。计入全部拒绝后，误差相对 D 变化 "+interval(fp["reject_d"])+
        " mm，相对始终修正变化 "+interval(fp["reject_quarter"])+" mm。方括号为 95% 区间。",
        "**运动学增强**　匹配训练扰动的末端位移和历史差分后，同步更新姿态与关节使积木、水果、按钮的"
        "末段指令偏移分别变化 "+changes("drift_matched")+" mm，恢复残差变化 "+changes("recovery_matched")+
        " mm。加入持续变速后，相对恒定滞后，增强减匹配的恢复残差差值再变化 "+changes("variable")+" mm。",
        "**证据范围**　共 78,750 项评分。视觉修正限于离线估计。独立 MuJoCo 仅以原 D 为目标执行一秒无接触片段。"
        "未作官方仿真整局或真机执行，不能推断任务成功率。",
        "[逐种子差值与工况明细](V17_tables.md) · [冻结协议](../../experiments/v1.7/PROTOCOL.md)"
        " · [复现说明](../../experiments/v1.7/README.md)",
        "## 一、实验目的",
        "[V1.6](../v1.6/V16.md) 中，运动学增强头相对原配对头改善指令偏移和恢复残差，"
        "但增强方法同时改变了扰动幅度，变速组也同时引入了滞后。本轮分别控制这两项混杂。"
        "视觉侧先定位水果任务中对场景变化敏感的线索，再检验拒绝不可靠的视觉修正能否降低全部起点的预测误差。",
        "## 二、整体结论",
        "主检验要求三个任务的配对 95% 区间上界全部小于零。前两项用真机示范，其余用独立闭环。"
        "最后一项的改善表示持续变速下增强头相对匹配头的差值降低，不能据此断言绝对误差降低。",
        table("差值方向|跨三任务判定|分任务实测",
              [[label,verdict[k],result_text(tasks,k)] for k,label in PRIMARY.items()]),
        "## 三、实验方法",
        "### 1. 数据隔离与预算",
        "每任务 96 条仿真拟合轨，每轨 64 个窗口。沿用视觉训练的 64 轨，余下两组各 16 轨分别用于接受判断与控制训练。"
        "原 D 沿用历史训练范围。原 45 条验证和 45 条盲测继续封存。缺少独立根布局标识，无法确认未见布局泛化。",
        "种子 261270–261276。每任务每种子拟合一个接受头和两个控制头，分别更新 800、2,000、2,000 步。"
        "共 63 个网络、100,800 次更新，采用终点参数。AdamW 学习率 0.001，权重衰减 0.0001，每批 256 条。",
        "### 2. 图像干预与主动拒绝",
        "沿用冻结的单帧、多帧和物体候选三头，原图预测等权平均为 V。置零对照 Z 只清零标准化视觉输入。"
        "从前视相机取起点及前两帧，按原图逐帧生成掩码。在 160×90 像素下对高色度区域做形态学开闭运算，"
        "将面积在 15 至 5,040 像素的连通域按面积降序取前 12 个，合并后以最近邻方式放回原尺寸。",
        "区域干预将候选区填为 RGB (127,127,127)，背景干预只填补集。颜色干预用灰度值替代三通道，"
        "亮度干预将整图各通道乘以 0.70 后取整。四项分别作用于原图，重新提取三头特征，保持运动输入及权重不变。",
        "固定正向取 D + 0.25 × (V−D)。若它使双臂最大一秒末点误差严格低于 D，监督标签为 1，否则为 0。"
        "用起点可得的 12 维特征做逻辑回归，以二元交叉熵训练。概率不低于 0.6 时接受固定正向，否则保持 D。"
        "有限步方向头沿用 V1.6 的正、反、保持三选一。未来示范只作训练监督与事后评分。",
        "### 3. 幅度匹配与闭环响应",
        "原 D 提供首包目标，随后三次根据实际反馈纠偏。保留线性引导、原配对头和运动学增强头。"
        "原配对头只扰动末端位置及其差分。运动学增强头以标准差 0.028 rad 的高斯幅值和周期 0.8 s 的正弦波扰动关节，"
        "再通过正运动学同步更新位置、姿态和历史差分。幅度匹配头逐样本复制后者的 XYZ 和 50 ms 位置差分，"
        "保留未扰动的姿态、关节及其差分。比较两者可检验同步增强的合并贡献。",
        "两头共享 68→64→64→6 结构、初始化、批次顺序、配对恢复损失与每臂 50 mm 修正限制。"
        "每批 128 对，Smooth L1 拟合示范并等权约束一对样本的预测误差之差。原始未来监督相同，"
        "观测变化会影响短程预测和线性参考，各自重算残差标签。",
        "零速起步，观测 20 Hz、控制 30 Hz、积分 300 Hz。从起点位置开始，每拍驱动从上一驱动位置向当前名义指令"
        "前进剩余距离的 β 倍。直接组 β = 1，恒定滞后组 β = 0.65，持续变速组 β = 0.65 + 0.30 × sin(2πk/15)，"
        "k 为 1 至 30。后两组平均系数相同，时钟固定。恒定指系数恒定，实际延迟与速度仍取决于轨迹。",
        "每种响应均含无扰、短脉冲、连续波。滤波后沿世界 Y 轴对两臂反向叠加偏移，符号按起点固定。"
        "短脉冲在第 5–8 拍注入 20 mm，连续波在第 5–20 拍注入 20 × sin(2π(k−4)/16) mm。",
        "### 4. 计分与配对",
        "每拍取两臂距离较大者。示范跟踪与指令跟随分别相对示范和名义指令，统计 30 拍。末十拍对照同起点、同控制器、"
        "同响应的无扰执行，指令偏移比较名义指令，恢复残差比较实际位置。残差不代表恢复时间。",
        "331 条仿真和 308 条真机训练范围内的复核示范，每轨一个起点，十种目标共 44,730 项。"
        "闭环预选积木 32、水果 56、按钮 47 轨，四控制、九工况、七种子，共 34,020 分支。"
        "前三种控制的直接与持续变速共 17,010 分支复核并复用 V1.6，新增 17,010 分支。预试与历史复现另计。",
        "按整轨和种子配对，独立有放回重抽 4,000 次，抽样种子 261285。跨域差采用相同种子、两域独立抽轨。"
        "先求差再舍入，报告未作多重比较校正的百分位区间。视觉干预和分工况分析属于诊断。",
        "## 四、实验结果",
        "### 1. 水果区域、背景、颜色与亮度",
        "下表为一秒末点平均误差，单位 mm。每轨七种子等权。Z 为置零，后四列为单项图像干预。",
        table("任务|来源|整轨|原 D|原图 V|置零 Z|遮候选区|遮背景|去色|调暗",goals),
        "掩码覆盖率按帧平均，三个历史时点分别计数，含空掩码。",
        table("任务|来源|帧数|空掩码帧|平均覆盖率",coverage),
        "各域内的误差差及跨域差，单位 mm。干预减 V 为正表示干预使误差升高，末列为负表示这一效应在真机示范更大。"
        "V 减置零是单独的输入对照，负值表示原图有利。",
        table("任务|对照|仿真示范差|真机示范差|仿真差减真机差",domain),
        "### 2. 八项主检验",
        "单位 mm。负差种子按各自均值的符号统计。逐轨低、平、高按每轨七种子平均差计数。",
        table("任务|对照|差值 [95% 区间]|负差种子|逐轨低/平/高",pairs),
        "<!-- plots -->",
        "### 3. 拒绝后保留原 D",
        "一秒末点均值，单位 mm。拒绝的样本仍计入全部比较。",
        table("任务|来源|整轨|原 D|固定正向|有限步方向头|主动拒绝",policies),
        "每条轨迹和每个种子构成一次决策。固定正向比原 D 严格更准记有益，严格更差记有害。"
        "接受中有益率以接受数为分母，拦截率以全部有害数为分母。Brier 为预测概率与有益标签间的均方误差。",
        table("任务|来源|决策|接受|接受率|接受有益数|接受中有益率|拦截有害数|全部有害数|拦截率|Brier",gate),
        "### 4. 独立闭环与变速影响",
        "单位 mm。每工况次数为起点数乘七种子。无扰列等权合并三种响应，末拍相对示范。受扰列等权合并六种工况。",
        table("任务|控制|每工况次数|无扰示范|无扰末拍|无扰指令跟随|受扰示范|受扰指令偏移|恢复残差",controls),
        "前三列数值为各响应中运动学增强头减幅度匹配头，短脉冲与连续波等权。后两列计算相邻响应之间的差值变化，"
        "均以 mm 计。负值表示增强头的相对表现改善。",
        table("任务|指标|直接|恒定滞后|持续变速|恒定滞后减直接|变速减恒定滞后",effects),
        "## 五、问题分析",
        "**实测**　主动拒绝相对有限步方向头在真机示范中"+result_text(tasks,"reject_finite")+
        "。独立闭环中运动学增强头相对幅度匹配头的无扰跟踪误差"+result_text(tasks,"tracking_matched")+
        "。增强减匹配的恢复残差差值在引入恒定滞后后"+result_text(tasks,"lag")+"。",
        "**推断**　候选区可能包含非水果物体，背景也可能包含机械臂及低色度水果。两区面积不同，"
        "遮挡强度不可直接比较。去色会连带改变物体候选提取结果。跨域区间覆盖零不能证明域不变，"
        "还需区分场景与运动组成。拒绝全部修正也可拦截全部有害样本，须结合接受率和全体误差判断。",
        "**待验证假设**　幅度匹配控制了末端位置与位置差分，姿态、关节及其历史仍共同改变。"
        "持续变速组只验证一种相位，响应与注入时刻的相互作用可能影响差值。",
        "## 六、下一步计划",
        "保留原 D、线性引导和原配对头。优先比较等面积遮挡与独立物体标注，"
        "用训练内校准评估不同拒绝代价。固定坐标扰动后分别消融姿态和关节历史，再跨相位复核响应变化。新方案另行冻结。",
        "评分清单 SHA-256 为 "+doc["score_sha256"]+"。"
    ]
    return "\n\n".join(text)+"\n"


def appendix(doc, training, models):
    check(training["heads"] == 63 and training["steps"] == 100800, "budget")
    losses, pairs, timed, trials, domain = [], [], [], [], []
    for t,label in TASK.items():
        a = doc["tasks"][t]
        for k in ("accept","kine","matched"):
            steps, size = (800,13) if k=="accept" else (2000,8966)
            vals = [models[t,i]["models"][k] for i in doc["seeds"]]
            check(all(v["parameters"] == size and v["steps"] == steps and
                      len(v["loss"]) == steps//400 and all(math.isfinite(x) for x in v["loss"])
                      for v in vals), "training records")
            losses.append([label, "视觉接受头" if k=="accept" else CTRL[k], size, steps,
                           " / ".join(f'{v["loss"][-1]:.5f}' for v in vals)])
        for _,name,e in cross(a):
            domain.append([label,name,interval(e)," / ".join(num(x,True) for x in e["seeds"])])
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
        "# Sim V1.7｜跨域差值、配对统计与训练记录",
        "## 预算与训练",
        "种子按 261270–261276 排列。末段损失为最后 400 步的均值，已按尺度归一化。各网络目标不同，损失不宜直接横比。",
        table("任务|网络|参数量|步数|逐种子末段损失",losses),
        "## 跨域差值",
        "取仿真示范差减真机示范差，单位 mm。相同种子配对，轨迹按域独立抽取。符号按对照列的减法顺序。",
        table("任务|对照|跨域差值 [95% 区间]|逐种子差",domain),
        "## 配对差",
        "单位 mm。积木、水果、按钮的仿真、真机示范及闭环分母依次为 99/72/32、100/129/56、132/107/47 轨，各七种子。"
        "负差表示前者更低，交互项以增强头减匹配头的差值为准，极值取逐轨七种子平均差。无扰跟踪等权合并三种响应方式，指令偏移与恢复残差等权合并六种受扰工况。",
        table("任务|对照|配对差 [95% 区间]|改善种子|逐种子差|最小 / 最大单轨差",pairs),
        "## 闭环逐组读数",
        "单位 mm。示范均值与名义指令误差按 30 拍统计。末拍相对示范，第 8 拍偏移、末十拍指令偏移与恢复残差相对同响应方式的自身无扰执行。"
        "每组次数为对应闭环轨迹数乘七种子，所有控制器均使用原 D。",
        table("任务|控制|工况|次数|示范均值|示范末拍|名义指令|第 8 拍偏移|指令偏移|恢复残差",trials),
        "## 回调与干预",
        "复用分支保留历史计时，新增分支记录本轮计时。每次执行四次策略回调，不计物理积分和传输。逆解和修正分别按 30 拍与三次更新计。",
        table("任务|控制|工况|回调 P95，ms|逆解触限/拍|修正达限/更新",timed),
        "[返回主报告](V17.md)"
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
    body = body.replace('href="V17_tables.md"', 'href="#extra"')
    body = re.sub(r'<a href="\.\./[^"]+">([^<]+)</a>', r'\1', body)
    other = parser.render(extra).replace('href="V17.md"', 'href="#study"')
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
            '<title>Sim V1.7 · 视觉域不变性与运动学增强</title><style>'+style+'</style></head>'
            '<body><nav>MANIPARENA · SIM V1.7 <a href="#study">研究结果</a>'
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
    folder = work/"publish/reports/v1.7"
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder/"V17.md", folder/"V17_tables.md", work/"V17.html", work/"checks.json"]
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
