"""Generate offline Markdown evidence and verify the rendered numbers and intervals."""
import html
import re
import numpy as np
from data22 import read, write, sha, TASKS, FOLDS, require
from stats25 import VIEWS, ARMS
from report22 import NAMES, SETS, fmt, table, judgement
from scope25 import PLAN
from report24 import f, join

N = dict(full="三视角",face="前视",dual="双腕",motion="动态",coord="投影",joint="组合")
HEAD = {"goal_"+v+"-full_E":N[v]+"−三视角" for v in VIEWS[3:]}
METRIC = dict(goal="一秒目标",packet="五拍动作")
GROUPS = dict(zip(("100","500","1000","moving","still","contact","separate","partial","clear",
                   "inside","outside"),("100 ms","500 ms","一秒全部","运动","低运动","疑似接触",
                   "分离","部分遮挡","清晰","筐内","筐外"),strict=True))


def ints(xs):
    return "/".join(map(str,xs))


def build(doc,diag):
    tasks = doc["tasks"]
    hypothesis,primary,means,contrasts,quality,rel,phase,grad,cost,cover,short = ([] for _ in range(11))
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
            for v in VIEWS[3:]:
                cost.append([NAMES[t],title,N[v],*[fmt(data["paired"][f"{m}_{v}_{z}"])
                             for z in ("EA","ER","AR")]])
        for key,r in sorted(data["paired"].items()):
            m,v,a = key.split("_")
            name = "−".join(N[k] for k in v.split("-"))
            contrasts.append([NAMES[t],METRIC[m],name,a,fmt(r),join(r["seeds"]),r["worse"]])
        for tag in FOLDS:
            q = diag["quality"][t+"_"+tag]
            quality.append([NAMES[t],SETS[tag],q["episodes"],q["active"],
                            *map(ints,q["counts"]),ints(q["moving"])])
            if t=="fruit":
                cover.append([SETS[tag],q["frames"],q["agreed"],ints(q["points"]),
                              ints(q["visibility"]),ints(q["contact"]),ints(q["zone"])])
        for v in VIEWS[3:]:
            z = data["heads"][v]
            seeds = len(z["cos"]["E"])
            grad.append([NAMES[t],N[v],800*seeds,ints(np.sum(z["conflicts"],0)),
                         ints(np.sum(z["corrections"],0)),join(z["cos"]["E"])])
            for j,stage in enumerate(("R","A 后半","E 仿真","E 真机")):
                phase.append([NAMES[t],N[v],stage,200*seeds,ints(z["conflicts"][j]),
                              ints(z["corrections"][j])])
        for v in ("motion","joint"):
            for a in ARMS:
                groups = data["relation"][v][a]
                for key,label in GROUPS.items():
                    if key not in groups or (t!="fruit" and key in ("100","500")):
                        continue
                    r = groups[key]
                    row = [r["n"],r["moving"],*[f(r[k]) for k in ("zero","soft","hard","conditional",
                           "brier","always_static","accuracy")]]
                    rel.append([NAMES[t],N[v],a,label,*row])
                    if key=="1000" and a=="E":
                        short.append([NAMES[t],N[v],*row])
    require(len(hypothesis)==10 and len(contrasts)==270 and diag["frames"]==528,"incomplete")
    hist = diag["history"]
    fruit = tasks["fruit"]["paired"]
    status = sum(doc["decisions"].values())
    p = fruit["packet_joint-face_E"]
    q = fruit["goal_joint-face_E"]
    main = "\n\n".join([
        "# Sim V2.5　动态手物关系与多时距梯度协调",
        "## 摘要",
        f"**实测**　十项跨任务主检验中 {status} 项得到支持。水果 E 组组合减前视，一秒目标为 "
        f"{fmt(q)} mm（{judgement(q)}），五拍动作为 {fmt(p)} mm（{judgement(p)}）。"
        "以上两项针对前视的比较是辅助分析，区间为种子与整轨配对的 95% 区间。本轮只评估离线示范预测。",
        "## 一、实验目的",
        "在 [V2.4](../v2.4/V24.md) 的分时距诊断基础上，分开检验动态监督和梯度投影。"
        "研究是否发生相对运动、运动时位移多少，以及保护动作梯度能否改善预测。详见[冻结协议](../../experiments/v2.5/PROTOCOL.md)。",
        "## 二、整体结论",
        "E 组为仿真预训练后真机微调。动态只加分类与条件回归，投影只做梯度协调，组合同时启用。差为前者减后者，单位 mm，负差有利。"
        "每项三个任务的区间上界均须低于零，未作多重性校正。图中为相对固定三视角的一秒差。",
        table("指标|E 组配对差 [95%]|积木|水果|按钮|跨任务",hypothesis),
        "## 三、实验方法",
        "每任务取 12 轨真机拟合、12 轨仿真拟合和 24 轨训练范围内的互斥真机复核，各 16 个窗口。原 45 条验证和 45 条盲测封存。"
        "水果前三个配对种子，积木和按钮各前两个。三视角、前视、双腕沿用历史配对权重，输入消融仍保留原训练辅助目标。"
        "三个新分支固定三视角，21 单元，16800 步，批量 256。A 纯真机 400 步，R 为其中点，E 仿真 200 再真机 200。"
        "R 与 E 的 51200 次真机呈现逐项同序。E−R 含额外计算。",
        "每轨第八个窗口，两次模型读图。水果连续标注 11 帧，在 0.1、0.5、1 秒监督物体相对筐和两手的运动。"
        "积木、按钮沿用原一秒标签。点位差须在 16 px 内，相对位移至少 8 px 记为运动。分类与条件位移回归权重各 0.2。"
        "接触和遮挡只作核查分层。所有未来标注不进策略。投影按批次逐时距消除共享编码器目标梯度与动作梯度的负内积。",
        "## 四、实验结果",
        "### 1. E 组离线误差",
        "每种子 24 轨、384 个窗口。一秒目标取双臂较大位置误差，动作逐拍取较大值再平均五拍，单位 mm。"
        "共 42 个评分分片、48384 条窗口级记录，4000 次整轨和种子配对重抽。",
        table("任务|指标|三视角|前视|双腕|动态|投影|组合",primary),
        "### 2. 仿真增益和训练时长",
        "E−A 匹配总步数，E−R 匹配真机呈现量。A−R 反映增加真机训练的效果，单位 mm。全部视角与逐种子结果见[附表](V25_tables.md)。",
        table("任务|指标|方案|E−A [95%]|E−R [95%]|A−R [95%]",cost),
        "### 3. 水果逐帧标注",
        "每段固定一个物体。身份列按轨计，其余按帧计。点位依次为物体、筐、画面左手、右手。可见性依次为清晰、部分遮挡、不可见、未知。"
        "接触依次为疑似接触、分离、未知。筐区依次为中心在框内、框外、未知。两次模型读图可能共享偏差。",
        table("分区|帧数|身份一致|点位|可见性|接触|筐区",cover),
        "### 4. 分离运动与位移",
        "下表为 E 组已标一秒关系，先平均种子。前四个误差列单位 px。零变化为保持初值，软预测为概率乘位移，硬预测以 0.5 为开关。"
        "条件误差仅在真实运动子集直接评估位移头。Brier 越低越好，常判静止的 Brier 等于运动占比。正确率取 0.5 阈值。无代表分母为零。",
        table("任务|方案|关系|运动|零变化|软预测|硬预测|条件误差|Brier|静止 Brier|正确率",short),
        "### 5. 训练梯度与动作历史",
        "每格次数按 0.1、0.5、1 秒排列。每时距的分母为合计更新步数。最右列为 E 组终点各种子在完整真机拟合窗口上的一秒梯度余弦。",
        table("任务|方案|步数|投影前冲突|修正次数|终点余弦",grad),
        f"示范中 {hist['adjacent']} 对相邻记录与 {hist['demo']} 个历史窗口已核对，真机实发有效窗口 {hist['issued_demo']}。"
        f"另查仿真 {hist['native']} 包，连续回读 {hist['confirmed']} 对。保留示范代理，缺测不当零指令。",
        "## 五、问题分析",
        "**推断**　梯度投影只处理每批的原始目标梯度，不能约束 AdamW 最终更新。弱位移门槛小于读点容差，"
        "二维重叠和框内位置不能证明接触或成功。各任务标注密度不同，同时增加分类与回归，无法只归因于其中一项。"
        "复核集跨版本复用，根布局独立性未证，配对种子较少。",
        "**边界**　训练 H-JEPA 子网和诊断头。没有更新完整 INTACT，未运行物理闭环、官方整局或真机，不能由误差推算成功率。",
        "## 六、下一步计划",
        "**待验证假设**　使用独立动态场景和更精细的多视角接触标注后，运动预测可能改善。分别核查分类与回归的贡献，再决定完整联合训练。",
        "评分账本 SHA-256 为 `"+doc["score_sha256"]+"`。"
    ])+"\n"
    extra = "\n\n".join([
        "# Sim V2.5　动态关系、冲突和配对统计",
        "[主报告](V25.md)　水果使用 261270、261271、261272，积木和按钮用前两种子。真机复核在训练分区内。",
        "## 全部预测误差",
        "单位 mm。每任务、每种子 24 轨。",
        table("任务|指标|方案|R|A|E",means),
        "## 关系监督覆盖",
        "有效为至少有一项可用的轨迹。三个时距依次列物体对目标区、画面左手、右手的有效关系数。运动数按时距列出。",
        table("任务|分区|轨数|有效|100 ms|500 ms|1 秒|运动数",quality),
        "## 训练过程中的梯度冲突",
        "每阶段各时距分母为种子数乘 200。次数依次对应 0.1、0.5 和 1 秒。",
        table("任务|方案|阶段|步数|冲突|修正",phase),
        "## 运动和位移分层",
        "指标定义同主报告。除头两档时距外均指一秒。遮挡、疑似接触与目标区按末帧统计，各分层有重叠，未知不归入负例。",
        table("任务|方案|组|分层|关系|运动|零变化|软预测|硬预测|条件误差|Brier|静止 Brier|正确率",rel),
        "## 配对差与 95% 区间",
        "每行前者减后者。双字母表示同方案下的训练组差，单字母表示同组的方案差。单位 mm。正轨数为种子平均后退化的轨迹数，分母 24。",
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
    body = md.render(main).replace('href="V25_tables.md"','href="#appendix"')
    body = body.replace("<h2>三、实验方法", "".join(svg)+"<h2>三、实验方法")
    body += '<article id="appendix">'+md.render(extra).replace('href="V25.md"','href="#top"')+'</article>'
    body = re.sub('<a href="\\.\\./[^"]+">([^<]+)</a>',r"\1",body)
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Sim V2.5 动态关系与梯度协调</title><style>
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
    main,extra = build(doc,audit)
    page = render(main,extra,doc)
    text = w/"publish/reports/v2.5"
    for name,data in ((text/"V25.md",main),(text/"V25_tables.md",extra),(w/"V25.html",page)):
        write(name,data)
        require(name.read_text(encoding="utf8")==data,"report bytes")
    doc = read(w/"science.json")
    require(build(doc,read(w/"diagnostics.json"))==(main,extra) and page==render(main,extra,doc),"claims")
    count = verify_page(page,main,extra,doc)
    write(w/"checks.json",read(w/"cohort.json"))
    print("verified cells",count,"contrasts",len(HEAD)*3,"hash",sha(w/"V25.html"))
