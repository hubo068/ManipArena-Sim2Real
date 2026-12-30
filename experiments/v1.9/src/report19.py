"""V1.9 paired estimates, tables and checked SVG graphics."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"v1.1/src"))
from report11 import TASK, audit_tables, check, interval, num, read, result_text, table


SOURCE = dict(d="原 D", visual="原图 V", quarter="始终修正", calibrated="V1.8 校准",
              state="仅 D 位移", signal="原信号", static="加定位", motion="加运动",
              full="完整幅度", sign="仅判正负")
CTRL = dict(linear_goal="线性引导",kine="运动学增强头",adaptive="自适应",fixed="固定增益")
PERIODS = (15,10,30)
CASE = {f"p{p}_{a}{s}":f"{p} 拍 {a}° {d}" for p in PERIODS for a in (0,120,240)
        for s,d in (("","无扰"),("_wave","连续波"))}
CLEAN = tuple(CASE)[::2]
PULSES = tuple(CASE)[1::2]
COUNTS = dict(blocks=(72,99,11),fruit=(129,100,18),buttons=(107,132,15))
DOMAINS = dict(real="真机示范", sim="仿真示范")
GATES = tuple(SOURCE)[4:]
GOAL = {k:k.split("_") for k in (
    "full_d","full_calibrated","full_state","full_signal","full_static","full_motion",
    "full_sign","static_signal","motion_signal","quarter_d")}
PAIRS = {}
for prefix, label in (("", "真机示范"), ("sim_", "仿真示范")):
    for key,(a,b) in GOAL.items():
        PAIRS[prefix+key] = label+" · "+SOURCE[a]+"−"+SOURCE[b]
BASES = {"":"linear_goal","_kine":"kine","_fixed":"fixed"}
for suffix, base in BASES.items():
    for prefix,metric in (("tracking","无扰跟踪"),("recovery","恢复残差"),("drift","指令偏移")):
        for period in (("",) if prefix=="drift" else ("","15","10","30")):
            title = (period+" 拍 " if period else "")+metric+" · 自适应−"+CTRL[base]
            PAIRS[prefix+period+suffix] = title
PAIRS["fixed_linear"] = "恢复残差 · 固定增益−线性引导"
PAIRS["fixed_kine"] = "恢复残差 · 固定增益−运动学增强头"
PRIMARY = {k:PAIRS[k] for k in ("full_d","full_calibrated","full_static","full_motion",
                                "full_sign","tracking_fixed","recovery_fixed","recovery","fixed_kine")}
NETWORKS = {k:(SOURCE[k],800,1217) for k in GATES}


def contrast(v, k):
    return v["paired"][k]


def avg(sets, key, cases):
    return sum(sets[c][key] for c in cases)/len(cases)


def verify_gate(z, n):
    check(z["n"] == n and 0 <= z["auc"] <= 1, "decision coverage or AUC")
    check(math.isfinite(z["forecast"]) and abs(z["benefit"]-z["harm"]-z["realized"])<1e-7
          and abs(z["oracle"]-z["regret"]-z["realized"])<1e-7, "utility balance")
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
        pairs = v["paired"]
        check(set(pairs) == set(PAIRS), "contrast coverage")

        def confirm(k, expected, size):
            r = pairs[k]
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
            for key,z in gates.items():
                check(abs(goals["d"]-goals[key]-z["realized"])<1e-7
                      and ((key=="sign") == (z["mae"] is None)), "prediction or utility")
        target = sets["adaptive"]
        for suffix,base in BASES.items():
            ref = sets[base]
            for name,metric,cases in (("tracking","mean",CLEAN),("drift","drift",PULSES),
                                      ("recovery","residual",PULSES)):
                confirm(name+suffix,avg(target,metric,cases)-avg(ref,metric,cases),n)
                if name!="drift":
                    for p in PERIODS:
                        subset = [k for k in cases if k.startswith(f"p{p}_")]
                        confirm(name+str(p)+suffix,avg(target,metric,subset)-avg(ref,metric,subset),n)
        for k,ctrl in (("fixed_linear","linear_goal"),("fixed_kine","kine")):
            confirm(k,avg(sets["fixed"],"residual",PULSES)-avg(sets[ctrl],"residual",PULSES),n)
    for k in PRIMARY:
        passed = all(contrast(v,k)["ci"][1] < 0 for v in doc["tasks"].values())
        check(doc["decisions"][k] is passed, k+" verdict")


def share(n, total):
    return f"{100*n/total:.1f}%" if total else "无分母"


def study(doc, training):
    verify(doc)
    data = doc["tasks"]
    tr = training["tracks"]
    key = tr["fruit"]["real_check"]
    def changes(k):
        return "、".join(num(data[t]["paired"][k]["diff"],True) for t in TASK)
    def decision(k):
        return "支持" if doc["decisions"][k] else "未获支持"
    hypotheses = [[v,decision(k),result_text(data,k)] for k,v in PRIMARY.items()]
    points,roster,goals,values,loops,clocks,paired,net = [],[],[],[],[],[],[],[]
    for t,label in TASK.items():
        q = data[t]
        for tag,legend in (("new_fit","仿真决策拟合"),("new_check","仿真示范"),("real_check","真机示范")):
            r = tr[t][tag]
            check(r["n"]==dict(new_fit=1024, new_check=q["sim_n"],real_check=q["real_n"])[tag]
                  and 0<=r["empty"]<=r["untracked"]<=r["n"] and
                  0<=r["full"]<=r["matched"]<=r["proposals"], "tracks")
            roster.append([label,legend,*[r[k] for k in ("episodes","n","empty","untracked",
                          "proposals","matched","full")]])
            if t=="fruit" and tag!="new_fit":
                check(r["fruit_n"]==31 and 0<=r["fruit_tracks"]<=r["fruit_hits"]<=31
                      and 0<=r["background_hits"]<=31, "point counts")
                points.append([legend,31,r["fruit_hits"],r["fruit_tracks"],r["background_hits"]])
        for dom,domain in DOMAINS.items():
            goals.append([label,domain,q[dom+"_n"],*(num(q["goals"][dom][k]) for k in SOURCE)])
            for k in GATES:
                z = q["gate"][dom][k]
                values.append([label,domain,SOURCE[k],z["n"],z["accepted"],z["good_accepted"],
                               z["bad_accepted"],num(z["auc"]),num(z["mae"]) if k!="sign" else "—",
                               num(z["realized"],True),num(z["regret"])])
            z = q["gate"][dom]["full"]
            net.append([label,domain,num(z["forecast"]),num(z["zero_mae"]),num(z["mae"]),
                        num(z["benefit"]),num(z["harm"]),num(z["realized"],True),num(z["oracle"])])
        for c,title in CTRL.items():
            group = q["sets"][c]
            loops.append([label,title,q["loop_n"]*7*9,
                *(num(avg(group,x,CLEAN)) for x in ("mean","follow","gain")),
                *(num(avg(group,x,PULSES)) for x in ("mean","follow","gain","drift","residual"))])
        for p in (10,15,30):
            cases = [k for k in PULSES if k.startswith(f"p{p}_")]
            clocks.append([label,p,*(num(avg(q["sets"][c],"residual",cases)) for c in CTRL),
                           *(interval(q["paired"][f"{k}{p}_fixed"]) for k in ("tracking","recovery"))])
        for k,title in PRIMARY.items():
            z = q["paired"][k]
            paired.append([label,title,interval(z),f'{z["seed_win"]}/7',
                           "/".join(str(z[x]) for x in ("better","equal","worse"))])
    return "\n\n".join([
        "# Sim V1.9｜视觉信息的决策价值与残差控制增益归因",
        "积木颜色匹配、水果入篮、顺序按钮　｜　A10 单线程 CPU　｜　离线示范与独立 MuJoCo",
        "## 摘要",
        f"**逐帧定位**　真机水果示范的 31 个可用点标中，{key['fruit_hits']} 个落在当前候选框内，"
        f"{key['fruit_tracks']} 个落在连续匹配三帧的候选框内。背景点命中 {key['background_hits']} 个。仅为局部覆盖诊断。",
        f"**视觉决策**　按积木、水果、按钮排列。基于收益幅度接受修正后，真机示范的一秒目标误差相对原 D 变化 {changes('full_d')} mm，"
        f"相对只判正负变化 {changes('full_sign')} mm。跨任务优于原 D 的假设{decision('full_d')}。",
        f"**闭环恢复**　固定增益减运动学增强头的末段恢复残差为 {changes('fixed_kine')} mm，"
        f"自适应减固定增益为 {changes('recovery_fixed')} mm，自适应减线性引导为 {changes('recovery')} mm。差值小于零有利于前者。",
        "**证据范围**　66,906 项主评分，另列候选框覆盖情况。仅检验离线视觉决策和独立 MuJoCo 一秒无接触回放。"
        "未进行官方仿真整局和实体机械臂实验，不能推断真机成功率。",
        "[完整配对、逐种子和逐工况附表](V19_tables.md) · [冻结协议](../../experiments/v1.9/PROTOCOL.md) · [复现说明](../../experiments/v1.9/README.md)",
        "## 一、实验目的",
        "[V1.8](../v1.8/V18.md) 中，真实水果的收益排序 AUC 为 0.505，自适应残差比完整运动学头恢复得更好，仍落后于线性引导。"
        "本轮检验候选物体的逐帧定位和运动能否帮助选择有价值的修正，并用训练区平均增益分离整体缩放与按状态调节的作用。",
        "## 二、整体结论",
        "前五项按真机示范的一秒目标误差判断，后四项使用闭环无扰跟踪或扰动恢复。三任务的配对 95% 区间上界都小于零才支持对应假设。"
        "仅按未舍入值判断，未校正多重比较。未获支持不等同于两者等效。",
        table("配对方向|跨三任务判定|分任务结果",hypotheses),
        "## 三、实验方法",
        "### 1. 数据与冻结预算",
        "沿用整轨划分，原 45 条验证、45 条盲测继续封存。每任务 96 条仿真拟合轨，64 条沿用视觉模型，16 条训练决策头，"
        "16 条计算控制增益。内部复核使用 331 条仿真和真机训练分区的 308 条示范，每轨一个起点。原 D 继承历史训练范围。"
        "内部样本已跨版本使用，缺独立根布局标识，不能声称未见布局泛化。",
        "七种子 261270–261276，每任务每种子六个 36→32→1 网络，逐头 800 步，每批 256。"
        "共享初值和样本顺序，独立 AdamW 拟合，合计 100,800 步。所有低层控制器冻结。"
        "离线 639×7×10 共 44,730 项，独立闭环 44×7×4×18 共 22,176 项。复用 5,544 个历史分支，"
        "新增 16,632 个，另计 84 次基线复现与 4 次预试。总计 117,520 个执行单位。",
        "### 2. 视觉决策",
        "前视图按 20 Hz 取起点及前两帧。每帧最多保留 12 个彩色连通区域，依据位置、颜色和面积做相邻帧一对一关联。"
        "定位特征概括当前候选数量、位置、大小与颜色。运动特征概括 50 和 100 ms 的匹配比例与位移。"
        "无候选或未匹配时相应项填零，保留全部样本。候选框没有官方语义标签，V1.8 点标只用于覆盖检查。",
        "原图 V 为冻结的三种视觉预测均值。修正方案 Q 沿原 D 到 V 前进四分之一。"
        "监督收益为 D 误差减 Q 误差，预测值严格大于零才选 Q。五个回归头按 5 mm 缩放后最小化平方损失。"
        "仅 D 位移头使用两臂位移模长，原信号头使用 12 项运动与视觉分歧信号，加定位或加运动分别引入一组新特征。"
        "完整幅度头使用全部输入。仅判正负头用相同输入和二元交叉熵，以正对数几率接受。另复现 V1.8 校准头及其 0.6 阈值。",
        "### 3. 控制与时钟",
        "从 V1.8 的 18、31、26 个起点按等距中点取 11、18、15 个。保持原 D 在线目标，视觉决策只做离线评分。"
        "线性引导上叠加冻结运动学残差，增益分别为 0、1、自适应输出、同任务同种子训练样本平均值。"
        "固定增益只使用仿真控制训练区的 3,072 对无扰和受扰输入。每臂合成修正上限 50 mm。",
        "20 Hz 观测、30 Hz 控制、300 Hz 积分，0.25、0.50、0.75 s 用模拟反馈更新。每拍驱动响应系数均值 0.65，"
        "正弦幅度 0.30，周期 10、15、30 拍，相位 0°、120°、240°。各做无扰及第 5–20 拍沿世界 Y 反向施加峰值 20 mm 连续波。"
        "15 拍周期的线性、运动学和自适应分支按逐拍字段复用。",
        "误差取两臂欧氏距离的较大值。相对示范和相对名义指令分别取 30 拍均值。指令偏移与位置恢复残差按自身同条件无扰分支配对，取末十拍均值。"
        "先在轨内等权合并相位和周期，再按整轨、种子配对重抽 4,000 次，随机种子 261285。分周期结果用于诊断。",
        "## 四、实验结果",
        "### 1. 逐帧定位与跨帧关联",
        "空窗表示当前帧无候选。无完整轨迹指该窗口内没有连续三帧关联的候选，含空窗。后三列按当前候选计数。",
        table("任务|分区|轨数|窗口|空窗|无完整轨迹|候选|两帧关联|三帧关联",roster),
        "两域各复用 32 个点标起点，其中各一例不可辨认，仅从点标核对中排除。完整关联列检查当前点是否落在具有三帧关联的框内，未标注历史帧身份。",
        table("域|可用点对|水果点命中|完整关联命中|背景点命中",points),
        "### 2. 离线目标误差与决策代价",
        "一秒末点误差，单位 mm，越低越好。每域每任务按轨和七种子等权平均。",
        table("任务|域|轨数|"+"|".join(SOURCE.values()),goals),
        "每轨每种子一次决策。有益与有害均在已接受样本内相对于 D 计算。AUC 按种子求均值。"
        "收益预测平均绝对误差（MAE）、实际净收益及距逐项最优的差距均以 mm 计。净收益按全部决策计算，正值有利。"
        "逐项最优事后在 D、Q 中取较小误差，仅作评分参照。",
        table("任务|域|决策头|总数|接受|有益|有害|AUC|MAE|净收益|距最优",values),
        "完整幅度头的预测与兑现。零预测指始终预测收益为零。获益和损失分别累计有利与不利误差变化，再除以全部决策数。单位 mm。",
        table("任务|域|平均预测|零预测 MAE|模型 MAE|获益|损失|净收益|最优收益",net),
        "### 3. 独立闭环",
        "误差单位 mm。每种扰动条件的次数为轨数乘七种子、三周期和三相位。增益为三次更新的平均值。",
        table("任务|控制|单条件次数|无扰示范|无扰指令|无扰增益|受扰示范|受扰指令|受扰增益|指令偏移|恢复残差",loops),
        "各周期内合并三个相位。中间四列为恢复残差，末两列为自适应减固定增益的配对差及 95% 区间，单位 mm。",
        table("任务|周期（拍）|线性|运动学|自适应|固定|无扰跟踪差|恢复残差差",clocks),
        "### 4. 主检验",
        "负值表示前者误差更低。改善、持平、退化的轨数按七种子均值计。单位 mm。",
        table("任务|配对方向|均值差 [95% 区间]|改善种子|改善/平/退化轨数",paired),
        "<!-- plots -->",
        "## 五、问题分析",
        f"**实测**　真机示范完整幅度头相对原信号头为{result_text(data,'full_signal')}。"
        f"仿真示范上为{result_text(data,'sim_full_signal')}。"
        f"独立闭环中，固定增益相对线性引导的恢复残差为{result_text(data,'fixed_linear')}，"
        f"自适应相对固定增益的指令偏移为{result_text(data,'drift_fixed')}。",
        "**推断**　候选覆盖与任务决策之间还隔着目标身份、可操作性及误差幅度估计。候选可能包括背景和机械臂，"
        "三帧位移同时受到视角、遮挡和关联误差影响。固定增益只匹配训练均值，评测中自适应门的平均值仍可能变化，"
        "二者差异同时包含均值迁移和按状态调节的作用。",
        "**待验证假设**　独立物体身份信息可能改善收益估计。控制端可进一步分离随更新时刻变化的均值与状态反馈。"
        "三个驱动周期仅覆盖一秒局部响应，不能据此推断长期稳定性或恢复时间。",
        "## 六、下一步计划",
        "保留原 D 与线性引导，先复核可操作物体的逐帧身份与最大错误决策。控制侧用仿真训练区冻结分时增益，"
        "再与固定、自适应增益配对，另行登记周期与接触条件。不得使用本轮复核样本调阈值。",
        "评分清单 SHA-256 为 "+doc["score_sha256"]+"。"
    ])+"\n"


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
    constants = []
    for t,label in TASK.items():
        fixed = [models[t,s]["fixed"] for s in doc["seeds"]]
        check(all(0<x<1 for x in fixed) and all(abs(r["gain"]-sum(fixed)/7)<1e-7
              for r in doc["tasks"][t]["sets"]["fixed"].values()), "fixed gain deployment")
        constants.append([label,num(sum(fixed)/7)," / ".join(num(x) for x in fixed)])
    return "\n\n".join([
        "# Sim V1.9｜配对统计、分相位读数与训练记录",
        "## 预算与训练",
        "种子按 261270–261276 排列。末段损失为最后 100 步的均值。各模块训练目标不同，损失不宜直接横比。"
        "参数量不含冻结的目标与控制网络。",
        table("任务|网络|参数量|步数|逐种子末段损失",losses),
        table("任务|固定增益均值|逐种子固定增益",constants),
        "## 配对差",
        "目标和控制误差单位 mm。积木、水果、按钮的仿真、真机示范及闭环分母依次为 "
        "99/72/11、100/129/18、132/107/15 轨，各七种子。负差表示前者更低，极值取逐轨七种子平均差。"
        "按三个相位等权，未标周期的闭环差值再对三个周期等权。",
        table("任务|对照|配对差 [95% 区间]|改善种子|逐种子差|最小 / 最大单轨差",pairs),
        "## 闭环逐组读数",
        "误差与偏移单位 mm。示范均值与名义指令误差按 30 拍统计。末拍相对示范，"
        "第 8 拍位置偏移、末十拍指令偏移与恢复残差相对同周期同相位的自身无扰执行。"
        "增益为三次更新的门值均值，线性和运动学增强头分别记为 0、1。"
        "每组次数为对应闭环轨迹数乘七种子，所有控制器均用原 D。",
        table("任务|控制|工况|次数|示范均值|示范末拍|名义指令|第 8 拍偏移|指令偏移|恢复残差|增益",trials),
        "## 回调与干预",
        "复用分支保留历史计时，新增分支记录本轮计时。每次执行四次策略回调，不计物理积分和传输。"
        "逆解和修正分别按 30 拍与三次更新计。",
        table("任务|控制|工况|回调 P95，ms|逆解触限/拍|修正达限/更新",timed),
        "[返回主报告](V19.md)"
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
    body = body.replace('href="V19_tables.md"', 'href="#extra"')
    body = re.sub(r'<a href="\.\./[^"]+">([^<]+)</a>', r'\1', body)
    other = parser.render(extra).replace('href="V19.md"', 'href="#study"')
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
            '<title>Sim V1.9 · 视觉决策价值与残差增益归因</title><style>'+style+'</style></head>'
            '<body><nav>MANIPARENA · SIM V1.9 <a href="#study">研究结果</a>'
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
    folder = work/"publish/reports/v1.9"
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder/"V19.md", folder/"V19_tables.md", work/"V19.html", work/"checks.json"]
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
