"""Render verified measurements. Goal interventions and predictions are distinct."""
import html
import re
import numpy as np
from data22 import read, write, sha, TASKS, require
from stats26 import VIEWS, ARMS
from report22 import NAMES, fmt, table, judgement
from scope26 import PLAN
from report24 import f, join

N = dict(full="三视角",face="前视",dual="双腕",motion="动态",cls="分类",reg="回归",actor="INTACT")
HEAD = {"goal_cls-full_E":"分类−三视角","goal_reg-full_E":"回归−三视角","goal_actor-motion_E":"INTACT−动态"}
METRIC = dict(goal="一秒目标",packet="五拍动作")
GROUPS = {"100":"100 ms","500":"500 ms","1000":"一秒全部","moving":"运动","still":"低运动"}


def build(doc,diag,probe):
    tasks = doc["tasks"]
    hypothesis,primary,means,contrasts,short,rel,prob,paths,focus,cost,detail = ([] for _ in range(11))
    for key in PLAN["hypotheses"]:
        m,p = key.split("_")
        hypothesis.append([METRIC[m],"−".join(N[k] for k in p.split("-")),
                           *[fmt(tasks[t]["paired"][key+"_E"]) for t in TASKS],
                           "支持" if doc["decisions"][key] else "未支持"])
    for t in TASKS:
        data = tasks[t]
        for m,title in METRIC.items():
            primary.append([NAMES[t],title,*[f(data["scores"][m][v][2]) for v in VIEWS]])
            for v in VIEWS:
                means.append([NAMES[t],title,N[v],*map(f,data["scores"][m][v])])
            for v in ("motion","actor"):
                cost.append([NAMES[t],title,N[v],*[fmt(data["paired"][f"{m}_{v}_{z}"])
                             for z in ("EA","ER","AR")]])
        for key,r in sorted(data["paired"].items()):
            m,v,a = key.split("_")
            name = "−".join(N[k] for k in v.split("-"))
            contrasts.append([NAMES[t],METRIC[m],name,a,fmt(r),join(r["seeds"]),r["worse"]])
        for v in ("motion","actor"):
            for a in ARMS:
                for k,label in GROUPS.items():
                    if t!="fruit" and k in ("100","500"):
                        continue
                    z = data["relation"][v][a][k]
                    row = [NAMES[t],N[v],a,label,z["n"],z["moving"]]
                    errors = [f(z[q]) for q in ("zero","soft","cal_soft","reject","cal_reject","conditional")]
                    rel.append(row+errors)
                    prob.append(row+[z["cal_n"],"/".join(map(str,z["temperatures"])),
                               *[f(z[q]) for q in ("brier","cal_brier","accept","cal_accept","accuracy")]])
                    if a=="E" and k in ("1000","moving","still"):
                        short.append([NAMES[t],N[v],label,z["n"],*errors[:5]])
        for v in ("full","motion","actor"):
            for a in ARMS:
                p = data["paths"][v][a]
                for op in ("zero100","zero500","zero1000","swap100","swap1000"):
                    swap = op.startswith("swap")
                    change = fmt(p[op+"_change"])
                    move = f(p[op+"_move"]["diff"])
                    g = fmt(p[op+"_goal_change"]) if swap else "无"
                    paths.append([NAMES[t],N[v],a,op,
                                  f(p[op+"_goal_move"]["diff"]) if swap else "无",g,move,change])
                    if t=="fruit" and a=="E":
                        focus.append([N[v],op,g,move,change])
                    if swap:
                        for unit in ("goal_change","change"):
                            r = p[op+"_"+unit]
                            detail.append([NAMES[t],N[v],a,op,"目标" if unit=="goal_change" else "动作",
                                           join(r["seeds"]),r["worse"]])
    require(len(hypothesis)==10 and len(contrasts)==342 and len(paths)==135 and diag["frames"]==528,
            "incomplete")
    hist = diag["history"]
    fruit = tasks["fruit"]["paired"]
    status = sum(doc["decisions"].values())
    p = fruit["packet_motion-full_E"]
    q = fruit["goal_motion-full_E"]
    main = "\n\n".join([
        "# Sim V2.6　低运动拒绝与目标到动作的传递",
        "## 摘要",
        f"**实测**　十项跨任务主检验中 {status} 项获支持。按本轮独立评分分区重放，水果 E 组动态减三视角的一秒目标误差差值"
        f"为 {fmt(q)} mm（{judgement(q)}），五拍动作为 {fmt(p)} mm（{judgement(p)}）。"
        "以上为辅助比较和配对 95% 区间。本轮仅评估离线示范预测。",
        "## 一、实验目的",
        "在 [V2.5](../v2.5/V25.md) 观察到水果远期改善与短程动作收益不一致。独立消融运动分类与条件位移回归，"
        "检验静止拒绝及温度校准，固定接收端交换预测目标，并接入实际 INTACT 首包。详见[协议](../../experiments/v2.6/PROTOCOL.md)。",
        "## 二、整体结论",
        "分类、回归各自只新增一项辅助损失，动态同时使用两项，INTACT 在动态监督下替换动作生成路径。"
        "以下为仿真预训练再真机微调的 E 组。前者减后者，单位 mm，负差有利。各任务区间上界均低于零才支持。未校正多重性。",
        table("指标|E 组配对差 [95%]|积木|水果|按钮|跨任务",hypothesis),
        "## 三、实验方法",
        "原 45 条验证和 45 条盲测封存。每任务 12 条真机拟合、12 条仿真拟合。原训练区内部复核前 8 条专供温度校准，后 16 条评分。"
        "水果三个种子，积木和按钮各两个。三视角、前视、双腕和动态复放已验收权重。全部使用相同的评分后缀，不能与上版 24 轨均值直接相减。",
        "新增分类、回归、INTACT 共 21 单元，16800 步，批量 256。A 纯真机 400 步，R 取前 200 步。E 先仿真 200 步再真机 200 步。"
        "R 与 E 的 51200 次真机呈现同序。前视与双腕仅屏蔽输入，保留原训练辅助目标。策略仅见当前与历史。",
        "水果使用逐帧二维关系，积木与按钮保留稀疏一秒监督。运动以相对位移至少 8 px 定义。"
        "温度按任务、模型、种子、训练组和时距在 1、2、4、8 中最小化校准区 Brier。软预测为概率乘条件位移，拒绝在概率低于 0.75 时输出零变化。全部拒绝样本仍计分。",
        f"新动作分支共 {probe['parameters']} 个参数，包含停用的旧动作头。使用主项目 INTACT 原动作编码器和意图网络均值输出。"
        f"零更新预实验与 direct90 首包最大差 {probe['direct90_max']:.3g}。动作损失回传三个时距的梯度范数依次为 "
        +join(probe["by_horizon"])+"。历史为实测状态构成的示范代理，真机实发有效窗口 "+str(hist["issued_demo"])+"。",
        "## 四、实验结果",
        "### 1. E 组预测",
        "每种子 16 条评分轨、256 个窗口。目标取一秒双臂较大位置误差，动作逐拍取大再平均五拍，单位 mm。"
        "共 49 个评分分片、37632 条窗口级记录，按整轨和种子配对重抽 4000 次。",
        table("任务|指标|三视角|前视|双腕|动态|分类|回归|INTACT",primary),
        "### 2. 水果目标干预",
        "E 组，单位 mm。固定观测、接收端和其余时距。zero 将指定位姿及夹爪目标清零，swap 用同窗预测替换。"
        "后缀为毫秒数。三视角接收动态，动态接收三视角，INTACT 接收动态。变化为干预后减干预前。位移衡量输出变化大小。清零不作为候选目标计分。",
        table("接收端|干预|目标误差变化 [95%]|动作位移|动作误差变化 [95%]",focus),
        "### 3. 静止拒绝",
        "下表为 E 组一秒关系误差，单位 px，按可用关系等权，种子先平均。零变化固定为静止预测。空分母记无。"
        "运动与低运动分列，概率分数及保留比例见[附表](V26_tables.md)。本项仅改变关系预测。",
        table("任务|方案|条件|关系数|零变化|原始软预测|校准软预测|原始拒绝|校准拒绝",short),
        "### 4. 仿真贡献",
        "E−A 匹配总步数，E−R 匹配真机呈现量且包含额外计算。单位 mm。",
        table("任务|指标|方案|E−A [95%]|E−R [95%]|A−R [95%]",cost),
        "## 五、问题分析",
        "**推断**　20 Hz 的五拍动作只覆盖 0.25 秒。置零响应衡量敏感性，同窗交换更接近实际模型差异。"
        "两种干预均同时改变所选时距的 14 通道。动作位移不等于相对示范误差下降。INTACT 的接入还改变了参数量、历史处理与条件表达。",
        "**边界**　温度样本少，读点容差大于运动阈值。内部复核集历史上使用过，根布局独立性未证。"
        "没有完整视觉骨干或自回归前向滚动联合训练，没有独立闭环、官方整局和真机执行。不能把误差解释为成功率。",
        "## 六、下一步计划",
        "**待验证假设**　按动作执行时长对齐目标，并在独立场景复核低运动先验，可能改善首包稳定性。继续保留真实数据和固定视角对照。",
        "评分账本 SHA-256 为 `"+doc["score_sha256"]+"`。"
    ])+"\n"
    extra = "\n\n".join([
        "# Sim V2.6　消融、校准与配对统计",
        "[主报告](V26.md)　水果 261270、261271、261272，积木和按钮前两种子。真机内部评分 16 轨。",
        "## 主指标均值（mm）",
        table("任务|指标|方案|R|A|E",means),
        "## 关系分层（px）",
        "运动和低运动均指一秒。条件列直接取位移头输出。无表示分母为零。",
        table("任务|方案|组|分层|关系|运动|零变化|软预测|校准软预测|拒绝|校准拒绝|条件",rel),
        "## 运动概率与保留比例",
        "温度按种子列出。Brier 越低越好，固定 0.5 的参考值为 0.25。保留指概率达到 0.75，准确率按原始概率 0.5 分类。",
        table("任务|方案|组|分层|关系|运动|校准数|温度|原始 Brier|校准 Brier|原始保留|校准保留|准确率",prob),
        "## 目标干预（mm）",
        "位移为同一窗口更换目标前后的 XYZ 距离，变化为相对示范的误差之差。差值带配对 95% 区间。",
        table("任务|接收端|组|干预|目标位移|目标变化|动作位移|动作变化",paths),
        "## 交换目标的逐种子变化（mm）",
        table("任务|接收端|组|干预|指标|逐种子差|退化轨数",detail),
        "## 配对差与 95% 区间",
        "前者减后者，双字母为同方案组差，单字母为同组方案差。单位 mm。正轨数按每轨先平均种子，分母 16。",
        table("任务|指标|方案或差|组|差 [95%]|逐种子差|正轨数",contrasts)
    ])+"\n"
    return main,extra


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
    svg = ['<svg viewBox="0 0 940 385" role="img" aria-label="一秒差值与配对区间，单位毫米">',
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
    svg.append('<text x="10" y="378">E 组前者减后者，一秒目标误差变化与配对 95% 区间（mm）　绿色改善，橙色退化，灰色覆盖零</text></svg>')
    body = md.render(main).replace('href="V26_tables.md"','href="#appendix"')
    body = body.replace("<h2>三、实验方法", "".join(svg)+"<h2>三、实验方法")
    body += '<article id="appendix">'+md.render(extra).replace('href="V26.md"','href="#top"')+'</article>'
    body = re.sub('<a href="\\.\\./[^"]+">([^<]+)</a>',r"\1",body)
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Sim V2.6 目标传递与静止拒绝</title><style>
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
    require(list(map(html.unescape,cells))==values and page.count("<table>")==11,"table coverage")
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
    probe = read(w/"probe.json")
    main,extra = build(doc,audit,probe)
    page = render(main,extra,doc)
    text = w/"publish/reports/v2.6"
    for name,data in ((text/"V26.md",main),(text/"V26_tables.md",extra),(w/"V26.html",page)):
        write(name,data)
        require(name.read_text(encoding="utf8")==data,"report bytes")
    doc = read(w/"science.json")
    require(build(doc,read(w/"diagnostics.json"),probe)==(main,extra) and page==render(main,extra,doc),"claims")
    count = verify_page(page,main,extra,doc)
    write(w/"checks.json",read(w/"cohort.json"))
    print("verified cells",count,"contrasts",len(HEAD)*3,"hash",sha(w/"V26.html"))
