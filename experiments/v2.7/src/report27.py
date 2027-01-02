"""Report from certified paired estimates, never from interim training logs."""
import html
import re
import numpy as np
from data22 import read, write, sha, TASKS, require
from report22 import NAMES, fmt, table, judgement
from report24 import f, join
from scope27 import VIEWS, ARMS, NEW, PLAN, NAMES as PLANT
from score27 import FIELDS, SERIES

N = dict(full="三视角",face="前视",dual="双腕",motion="动态",actor="原 INTACT",
         aligned="对齐",matched="匹配头",nohist="去历史",nogoal="去目标",nostate="去状态")
HEAD = {"packet_aligned-actor_E":"对齐−原头","packet_aligned-matched_E":"对齐−匹配头",
        "packet_aligned-nogoal_E":"对齐−去目标"}
TITLE = dict(goal="一次预测 1 s",packet="首包",quarter="目标 250 ms",p1="第一包",p2="第二包",
             p3="第三包",p4="第四包",last="递推末点",shift="动作位移",harm="置零误差变化")
PHY = dict(command_mm="无扰指令",demonstration_mm="无扰示范",pulse_command_mm="受扰指令",
           pulse_demonstration_mm="受扰示范",recovery_mm="恢复残差",peak_mm="成对峰值",ik_pct="限幅率（%）")


def label(name):
    return "−".join(N[k] for k in name.split("-"))


def build(doc,diag,probe):
    tasks = doc["tasks"]
    hyp,means,cost,details,ablation,series,gates,short,phys,aux,pilot = ([] for _ in range(11))
    for k in PLAN["hypotheses"]:
        hyp.append([label(k.split("_")[1]),*[fmt(tasks[t]["paired"][k+"_E"]) for t in TASKS],
                    "支持" if doc["decisions"][k] else "未支持"])
    for t in TASKS:
        d = tasks[t]
        q = d["scores"]
        name = NAMES[t]
        for m in FIELDS:
            for v in VIEWS:
                means.append([name,N[v],TITLE[m],*map(f,q[m][v])])
            ablation.append([name,TITLE[m],*[f(q[m][v][2]) for v in VIEWS]])
        for m in ("packet","quarter","goal"):
            cost.append([name,TITLE[m],*[fmt(d["paired"][m+"_aligned_"+k]) for k in ("EA","ER","AR")]])
        for k,r in sorted(d["paired"].items()):
            m,v,a = k.split("_")
            details.append([name,TITLE[m],label(v),a,fmt(r),join(r["seeds"]),r["worse"]])
        for v in SERIES:
            for a,arm in enumerate(ARMS):
                z = [f(q[m][v][a]) for m in ("p1","p2","p3","p4","last","goal","shift","harm")]
                series.append([name,N[v],arm,*z])
                if arm=="E":
                    aux.append([name,N[v],*z])
                for key,tag in (("still","低运动"),("moving","运动"),("all","合计")):
                    r = d["relation"][v][arm][key]
                    row = [name,N[v],arm,tag,r["n"],*[f(r[k]) for k in
                           ("zero","soft","reject","cal_reject","guard","cal_accept","guard_accept")]]
                    gates.append(row)
                    if arm=="E" and v=="aligned":
                        short.append(row)
    extra = [[TITLE[m],*[fmt(q[a]) for a in ARMS]] for m,q in tasks["fruit"]["sensitivity"].items()]
    h = doc["physical"]
    for m,title in PHY.items():
        phys.append([title,*[f(h[v][m]) for v in PLANT],fmt(h["paired"][m])])
    for v in NEW:
        z = probe["branches"][v]
        pilot.append([N[v],z["parameters"],z["trainable"],z["actor"],z["actor_mean"],
                      join(z["shifts"]),join(z["by_horizon"])])
    fruit = tasks["fruit"]["paired"]
    time,cap = (fruit["packet_aligned-"+x+"_E"] for x in ("actor","matched"))
    r = h["paired"]["recovery_mm"]
    nr = sum(doc["decisions"].values())
    def pattern(key):
        return "、".join(NAMES[t]+judgement(tasks[t]["paired"][key+"_E"]) for t in TASKS)
    def trial(key):
        results = [tasks[t]["relation"]["aligned"]["E"][key] for t in TASKS]
        return "，".join(NAMES[t]+f(z["cal_reject"])+"→"+f(z["guard"]) for t,z in zip(TASKS,results))
    sr = "任务|方案|组|分层|对数|零位移|原加权|原拒绝|校准拒绝|新拒绝|旧保留|新保留"
    ar = "任务|方案|组|包 1|包 2|包 3|包 4|递推末点|直接目标|动作位移|置零变化"
    main = f"""# Sim V2.7　执行时距与 INTACT 动作路径

## 摘要

**实测**　五项首包主检验有 {nr} 项获跨任务支持。水果 E 组换成 0.25 秒目标后，首包误差相对原 INTACT 为 {fmt(time)} mm（{judgement(time)}），相对容量匹配头为 {fmt(cap)} mm（{judgement(cap)}）。方括号为配对 95% 区间。独立 MuJoCo 只测试水果 A 组，恢复残差差值为 {fmt(r)} mm。两种评估的数据来源和误差定义不同。

## 一、实验目的

[V2.6](../v2.6/V26.md) 发现，水果远期目标改善没有稳定传到短程动作。本轮检查五拍终点对齐能否降低误差，区分动作头结构、历史动作编码、目标条件与当前状态直连的贡献。另检验低运动误修正、四包自回归漂移及独立物理反馈。参见[冻结协议](../../experiments/v2.7/PROTOCOL.md)和[完整附表](V27_tables.md)。

## 二、整体结论

**实测**　E 组离线首包，前者减后者，单位 mm。负差有利。每个任务的配对 95% 区间上界均小于零才支持。积木、按钮各一个种子，水果两个。五项未校正多重比较。

{table("首包差值|积木|水果|按钮|跨任务",hyp)}

## 三、实验方法

原 45 条验证和 45 条盲测继续封存。每任务从训练区取 12 条真机、12 条仿真拟合。另取互斥内部轨迹，前 8 条校准、后 16 条各 16 窗评分。复核集曾用于前版，根布局独立性未证实。主表均取各方案共有的种子。按整轨和种子配对重抽 4000 次，单种子区间仅反映轨迹差异。

A 为纯真机 400 步，R 为其中间 200 步，E 为仿真 200 步再真机 200 步。批量 256，21 个单元共 16800 次优化更新，另记 64 个一秒物理分支。单线程 CPU。每次对齐重训只改中间位姿监督，从 0.5 秒换成 0.25 秒，保留 0.1 和 1 秒目标。视觉与关系辅助项仍在 0.5 秒。三视角、前视、双腕、动态和原 INTACT 权重只读复放。未联合训练完整视觉骨干或多包损失。

原动作头以当前状态、目标减当前、两者逐元素积及历史编码为输入。匹配头去掉显式乘积并加宽，均值路径参数为 {probe["branches"]["matched"]["actor_mean"]}，原头为 {probe["branches"]["aligned"]["actor_mean"]}。其余三项分别在做差前屏蔽历史编码、目标投影或当前投影后重训。上游间接通道仍在。五拍历史来自状态移位的示范代理，实发动作日志为 {diag["history"]["issued_demo"]} 条。

## 四、实验结果

### 离线示范预测

每拍取两臂较大的 XYZ 距离，五拍平均为首包误差，单位 mm。表中为 E 组。历史模型的 250 ms 目标取预测 100、500 ms 位置插值，只用于评分。新方案直接预测。动作头并未接收历史模型的插值。

{table("任务|指标|"+"|".join(N[v] for v in VIEWS),ablation)}

对齐方案的训练数据对照，单位 mm。E−A 匹配总更新，E−R 匹配真机样本呈现顺序与次数，后者多用 200 步仿真。A−R 用于观察追加真机更新的效果。

{table("任务|指标|E−A [95%]|E−R [95%]|A−R [95%]",cost)}

### 四包自回归与目标干预

E 组，单位 mm。每包按预测姿态和夹爪重建历史，固定最初的关节、图像与物体输入，不读取未来示范。递推末点与直接一秒目标均对第 20 拍计分。最后两列只对首包置零中间目标，依次为相对原动作的位移、相对示范误差的增量。原头置零的是 500 ms，其余是 250 ms。置零包含夹爪，不代表物理保持。

{table(ar.replace("|组",""),aux)}

### 低运动拒绝

对齐 E 组一秒关系误差，单位 px。以 8 px 区分低运动和运动。旧保留指温度校准后概率至少 0.75 的比例。新机制按校准概率和独立前缀估计的有界增益缩放位移，小于 8 px 则输出零。拒绝仍计分，无标签显示“无”。按种子平均再对有效关系等权。该规则仅用于关系读出。

{table(sr,short)}

### 独立 MuJoCo 闭环

水果 A 组一个种子，16 条轨迹各一个起点，各跑无扰动和受扰动。双臂等权，单位 mm，限幅率差为百分点。指令误差对本分支名义指令，示范误差对同时间示范。恢复残差是受扰与自身无扰位置距离末十拍均值，峰值按每轨双臂平均距离最大值再平均。差值按整轨配对。

{table("指标|原 INTACT|对齐|对齐−原头 [95%]",phys)}

在 30 Hz 控制下，每 0.25 秒从真实积分状态刷新双臂关节、末端和五拍历史，在第 0、8、15、23 拍边界使用新包。第 11 至 14 拍在双臂 X 方向交替按轨加正负 20 mm 脉冲。视觉及夹爪固定。初始位姿对齐，平移轴一致是建模假定。没有接触、重力、抓取或新视觉反馈。未运行官方仿真整局或真机执行，不能推算任务成功率。

## 五、问题分析

- **实测**　首包对齐相对原头为{pattern("packet_aligned-actor")}。相对去历史为{pattern("packet_aligned-nohist")}，相对去目标为{pattern("packet_aligned-nogoal")}，相对去状态为{pattern("packet_aligned-nostate")}。直接通道消融不能排除上游编码携带同类信息。
- **实测**　校准拒绝换为新拒绝后，低运动误差依次为{trial("still")} px，运动误差为{trial("moving")} px。标注容差 16 px 大于静止阈值，须同时看运动保留和零位移基线，全部拒绝不能算有效识别。
- **推断**　动作头结构比较仍混合宽度、初始权重与显式乘积的影响。递推同时面临自身预测偏差和静态视觉输入。恢复残差小也可能源于动作幅度小，需与名义指令及示范误差一起解释。
- **待验证假设**　物理状态和视觉同步更新、按预测状态训练后续包，可能减少长程漂移。现有一秒探针不足以评价接触阶段。

## 六、下一步计划

保留 A、E、R 和三个固定视觉对照。用等宽交互项开关进一步分离容量效应，交叉检查历史刷新与多包训练，扩大独立物理起点和种子。先在互斥标注上检查低运动误修正与运动漏拒的平衡。
"""
    extra_text = f"""# Sim V2.7　消融与配对复核附表

[主报告](V27.md) · [运行入口](../../experiments/v2.7/README.md)

积木、按钮用 261270，水果用 261270、261271。三任务均为 16 条真机内部复核轨迹，每轨 16 窗。仅敏感性表增加水果 261272。所有区间为配对 95%，负差表示该项数值更小。表中 R、A、E 定义同主报告。保留 56 个分片的 43008 个首包误差记录，包含用于复原历史均值的其他种子。

## 一、训练和首包路径复核

总量含停用参数，可训练量按可优化参数统计，均值路径剔除未监督的方差输出行。干预响应依次为历史、当前、三个目标时距的合成输入扰动范数。目标梯度为只回传动作损失的三个读数。数值保留三位，极小量可能显示为零。原 direct90 首包最大差 {probe["direct90_max"]:.3g}。

{table("方案|总量|可训练|动作头|均值路径|干预响应|目标梯度",pilot)}

## 二、各组离线均值（mm）

{table("任务|方案|指标|R|A|E",means)}

## 三、四包和置零干预（mm）

{table(ar,series)}

## 四、静止拒绝与运动保留（px，保留为比例）

{table(sr,gates)}

## 五、水果三个种子时距敏感性

对齐减原 INTACT，单位 mm。第三个种子不参与其他消融的主判定。

{table("指标|R [95%]|A [95%]|E [95%]",extra)}

## 六、全部配对诊断

单位 mm。组内两方案为前者减后者。EA、ER、AR 表示同方案两训练组相减。单方案单组的置零变化为置零减原始。退化轨数统计种子平均差大于零的轨迹数，分母 16，动作位移等诊断量仅表示数值增加。各任务 231 项。评分账本 SHA-256 为 `{doc["score_sha256"]}`。

{table("任务|指标|方案|组|配对差 [95%]|各种子差|正差轨数",details)}
"""
    return main,extra_text

def render(main,extra,doc):
    from markdown_it import MarkdownIt
    md = MarkdownIt("commonmark",{"html":False}).enable("table")
    groups = []
    for task in TASKS:
        for label,key in HEAD.items():
            record = doc["tasks"][task]["paired"][label]
            groups.append((NAMES[task]+"  "+key,record))
    bound = max(abs(x) for _,q in groups for x in q["ci"])*1.05 or 1
    X = lambda v:400+230*v/bound
    svg = ['<svg viewBox="0 0 940 385" role="img" aria-label="首包差值与配对区间，单位毫米">',
           '<path stroke="#42697a" d="M400 26 V350"/>',
           '<text x="160" y="19">← 误差更小</text><text x="396" y="19">0</text>',
           '<text x="508" y="19">误差更大 →</text>']
    for i,(label,q) in enumerate(groups):
        y = 48+i*35
        lo,hi = q["ci"]
        color = "#06755d" if hi<0 else "#ac401f" if lo>0 else "#576581"
        svg.extend([f'<text x="10" y="{y+5}">{label}</text>',
                    f'<line x1="{X(lo):.4f}" x2="{X(hi):.4f}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="3"/>',
                    f'<circle cx="{X(q["diff"]):.4f}" cy="{y}" r="5" fill="{color}"/>',
                    f'<text x="655" y="{y+5}">{fmt(q)}</text>'])
    svg.append('<text x="10" y="378">E 组前者减后者，首包动作误差变化与配对 95% 区间（mm）　绿色改善，橙色退化，灰色覆盖零</text></svg>')
    body = md.render(main).replace('href="V27_tables.md"','href="#appendix"')
    body = body.replace("<h2>三、实验方法", "".join(svg)+"<h2>三、实验方法")
    body += '<article id="appendix">'+md.render(extra).replace('href="V27.md"','href="#top"')+'</article>'
    body = re.sub('<a href="\\.\\./[^"]+">([^<]+)</a>',r"\1",body)
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Sim V2.7 执行时距与动作路径</title><style>
body{background:#f0f4f2;color:#193343;font:16px/1.8 system-ui;margin:0}
main{max-width:1050px;margin:auto;padding:3vw;background:white}h1,h2{line-height:1.4}
h2{color:#086854;border-top:1px solid #d1e0db;padding-top:18px}table{width:100%;border-collapse:collapse}
th,td{text-align:right;font-size:14px;padding:6px 8px;white-space:nowrap}
th{background:#123f50;color:white}tr:nth-child(even){background:#eff5f5}
section{overflow:auto}svg{width:100%;font:15px system-ui;margin:22px auto;background:#f4f8f8}
a{color:#0e6775}code{overflow-wrap:anywhere}</style><main id="top">"""+body.replace("<table>","<section><table>").replace("</table>","</table></section>")+"</main></html>"



def verify_page(page,main,extra,doc):
    cells = re.findall(r"<t[dh]>([^<]*)</t[dh]>",page)
    values = [v for row in (main+extra).splitlines() if row.startswith("|") and not row.startswith("|---")
              for v in row[1:-1].split("|")]
    require(list(map(html.unescape,cells))==values and page.count("<table>")==12,"table coverage")
    rows = [doc["tasks"][t]["paired"][k] for t in TASKS for k in HEAD]
    limit = max(abs(a) for q in rows for a in q["ci"])*1.05 or 1
    for c,k in enumerate(("circle cx","line x1","x2")):
        points = [float(v) for v in re.findall(k+'="([^"]+)"',page)]
        values = [q["diff"] if c==0 else q["ci"][c-1] for q in rows]
        np.testing.assert_allclose(points,[400+x/limit*230 for x in values],atol=.0001,rtol=0)
    return len(cells)


def main(w):
    doc = read(w/"science.json")
    audit = read(w/"diagnostics.json")
    main,extra = build(doc,audit,read(w/"probe.json"))
    page = render(main,extra,doc)
    text = w/"publish/reports/v2.7"
    for name,data in ((text/"V27.md",main),(text/"V27_tables.md",extra),(w/"V27.html",page)):
        write(name,data)
        require(name.read_text(encoding="utf8")==data,"report bytes")
    doc = read(w/"science.json")
    require(build(doc,read(w/"diagnostics.json"),read(w/"probe.json"))==(main,extra) and page==render(main,extra,doc),"claims")
    count = verify_page(page,main,extra,doc)
    write(w/"checks.json",read(w/"cohort.json"))
    print("verified cells",count,"contrasts",len(HEAD)*3,"hash",sha(w/"V27.html"))
