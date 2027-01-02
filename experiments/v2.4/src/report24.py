"""All signed claims and tables are computed from independently replayed measurements."""
import html
import re
import numpy as np
from data22 import read, write, sha, TASKS, FOLDS, require
from stats24 import VIEWS, ARMS
from report22 import NAMES, SETS, fmt, table
from scope24 import PLAN

N = dict(full="三视角",face="前视",dual="双腕",gate="门控",semantic="门控加语义")
PAIR = {"gate-full":"门控−三视角","gate-face":"门控−前视","semantic-gate":"加语义−门控"}
HEAD = {"goal_"+k+"_E":v for k,v in PAIR.items()}
METRIC = dict(goal="一秒目标",packet="五拍动作")


def f(x):
    return "无" if x is None else f"{x:.3f}"


def join(values):
    return " / ".join(map(f,values))


def build(doc,diag):
    tasks = doc["tasks"]
    hypothesis,primary,means,contrasts,quality,rel,conflict,cameras,cost = ([] for _ in range(9))
    for key in PLAN["hypotheses"]:
        m,p = key.split("_")
        hypothesis.append([METRIC[m],PAIR[p],*[fmt(tasks[t]["paired"][key+"_E"]) for t in TASKS],
                           "支持" if doc["decisions"][key] else "未支持"])
    for t in TASKS:
        data = tasks[t]
        for m,title in METRIC.items():
            primary.append([NAMES[t],title,*[f(data["scores"][m][v][2]) for v in VIEWS]])
            for v in VIEWS:
                means.append([NAMES[t],title,N[v],*map(f,data["scores"][m][v])])
            for v in ("gate","semantic"):
                cost.append([NAMES[t],title,N[v],*[fmt(data["paired"][f"{m}_{v}_{z}"])
                             for z in ("EA","ER","AR")]])
        for key,r in sorted(data["paired"].items()):
            m,v,a = key.split("_")
            name = "−".join(N[k] for k in v.split("-"))
            contrasts.append([NAMES[t],METRIC[m],name,a,fmt(r),join(r["seeds"]),r["worse"]])
        for tag in FOLDS:
            q = diag["quality"][t+"_"+tag]
            quality.append([NAMES[t],SETS[tag],q["episodes"],q["agreed"],q["active"],*q["counts"]])
        for group,name in (("all","全部"),("moving","运动"),("still","静止或低运动")):
            d = data["relation"][group]
            rel.append([NAMES[t],name,d["n"],*[f(d[k]) for k in ("zero",*ARMS)]])
        for v in VIEWS[2:]:
            q = data["heads"][v]
            cs = [x for a in ARMS for x in q[a]["cos"]]
            conflict.append([NAMES[t],N[v],*[join(q[a]["cos"]) for a in ARMS],
                             f"{sum(x<0 for x in cs)}/{len(cs)}"])
            if v!="dual":
                for a in ARMS:
                    cameras.append([NAMES[t],N[v],a,join(q[a]["mean"]),join(q[a]["spread"])])
    hist = diag["history"]
    fruit = tasks["fruit"]["paired"]
    cos = [z for t in TASKS for v in VIEWS[2:] for a in ARMS for z in tasks[t]["heads"][v][a]["cos"]]
    require(len(cos)==63 and len(contrasts)==180,"panel")
    status = sum(doc["decisions"].values())
    def judgement(v):
        lo,hi = v["ci"]
        return "改善" if hi<0 else "退化" if lo>0 else "区间跨零或触零"
    main = "\n\n".join([
        "# Sim V2.4　三视角门控与物体关系监督",
        "## 摘要",
        f"**实测**　六项跨任务主检验中 {status} 项得到支持。水果 E 组一秒目标误差，门控减前视为 "
        f"{fmt(fruit['goal_gate-face_E'])} mm，{judgement(fruit['goal_gate-face_E'])}。"
        f"门控加语义减单独门控为 {fmt(fruit['goal_semantic-gate_E'])} mm，{judgement(fruit['goal_semantic-gate_E'])}。"
        "以上为种子与整轨配对的 95% 区间。实验位于完整 H-JEPA＋INTACT 联合训练之前，只评估示范预测。",
        "## 一、实验目的",
        "在 [V2.3](../v2.3/V23.md) 已发现的腕视依赖与关系缺失基础上，检验自适应融合和带身份的二维监督，"
        "分开核对实测状态、示范代理及实发反馈，测量长短时距梯度冲突。详见[协议](../../experiments/v2.4/PROTOCOL.md)。",
        "## 二、整体结论",
        "E 组为仿真预训练后真机微调。每格为前者减后者，单位 mm，负差有利。三任务各自区间上界均低于零才支持，未校正多重比较。",
        table("指标|E 组配对差 [95%]|积木|水果|按钮|跨任务",hypothesis),
        "## 三、实验方法",
        "每任务取 12 轨真机拟合、12 轨仿真拟合和 24 轨训练范围内的互斥真机复核，各 16 个窗口。原 45 条验证和 45 条盲测封存。"
        "水果前三个配对种子，积木和按钮各前两个。复用 [V2.2 三视角](../v2.2/V22.md) 和 V2.3 前视重训基线。"
        "双腕、学习型门控、门控加语义三组新训练共 21 单元，16800 步，批量 256。A 纯真机 400 步，R 为其中点，"
        "E 仿真 200 再真机 200。A 与 E 总步数相同，R 与 E 的 51200 次真机呈现逐项同序。E−R 包含额外计算。",
        "三路输入使用当前网格与 100 ms 差分。门控根据这些因果输入产生三个系数，总和为 3，前视候选与前视共用系数。"
        "仅双腕时同时屏蔽前视网格与候选，但保留训练侧辅助损失。只给门控加语义分支增加物体相对目标区及画面左右夹爪的向量变化监督。"
        "每轨固定第八个窗口，按 320×180 坐标独立读图两次。身份一致且端点差均在 16 px 内才收录。按钮取最左可见按钮，屏蔽与自身重合的目标关系，不推断按压顺序。",
        "## 四、实验结果",
        "### 1. E 组五种方案",
        "每种子 24 轨、384 个窗口。目标取一秒后左右臂中较大的位置误差。动作逐拍取双臂较大误差再平均五拍。单位 mm。"
        "共 35 个评分分片，40320 条窗口级记录，按整轨和种子配对重抽 4000 次。",
        table("任务|指标|三视角|前视|双腕|门控|门控加语义",primary),
        "### 2. 仿真增益与真机训练时长",
        "单位 mm。E−A 固定总步数，E−R 固定真机呈现量，A−R 衡量追加纯真机训练的变化。其余视角和逐种子差见[附表](V24_tables.md)。",
        table("任务|指标|方案|E−A [95%]|E−R [95%]|A−R [95%]",cost),
        "### 3. 身份与关系覆盖",
        "一致列统计两次读图类别和物体端点均相容的轨迹。可用列要求至少一种关系满足条件，后三列为各自的有效条数。"
        "两次均为模型目视估读，可能存在共同误差。局部身份只对一秒片段有效。",
        table("任务|分区|轨数|一致|可用|对目标区|对画面左手|对画面右手",quality),
        "下表仅在内部复核轨的已标关系上评估门控加语义分支。每条关系在种子间先平均。真实向量变化至少 8 px 计运动。"
        "零变化固定预测初始相对向量。数值为一秒关系误差，单位 px，无代表分母为零。",
        table("任务|条件|关系数|零变化|R|A|E",rel),
        "### 4. 历史与梯度",
        f"示范共 {hist['adjacent']} 对相邻记录，{hist['demo']} 个五拍历史窗口的末端状态与移位代理一致，实发有效窗口 {hist['issued_demo']}。"
        f"另查 30 Hz 仿真训练记录 {hist['native']} 包，连续回读 {hist['confirmed']} 对，反馈反算最大偏差 {hist['maximum']:.3g}。"
        "20 Hz 示范未接入真机实发，接口显式标缺。未将缺测当成零指令。",
        f"三个新方案的 63 个检查点中，{sum(z<0 for z in cos)} 个在同一任务 192 个真机拟合窗口上测得负梯度余弦。"
        "比较共享编码器上归一化一秒目标与五拍动作损失的梯度。详见附表。",
        "## 五、问题分析",
        "**推断**　门控系数受前视候选、初始化和多目标训练共同影响，不能解释为单相机贡献。负余弦只反映检查点上的局部方向。"
        "稀疏点标与复核轨重复使用限制了泛化结论，且根布局独立性未证。静止关系占比可能使总体均值偏低，应与运动子集和零变化共同解读。",
        "**边界**　本轮训练 H-JEPA 子网及诊断头，没有更新完整 INTACT。未运行独立物理闭环、官方整局或真机。误差不能换算为任务成功率。",
        "## 六、下一步计划",
        "**待验证假设**　加入独立核验的动态手物轨迹、可见性和目标区域掩码后，关系预测可能超过静止基线。"
        "应先保留前视和固定三视角对照，分别检验门控及梯度处理，再决定完整联合训练。",
        "评分账本 SHA-256 为 `"+doc["score_sha256"]+"`。"
    ])+"\n"
    extra = "\n\n".join([
        "# Sim V2.4　均值、镜头权重与配对统计",
        "[主报告](V24.md)　水果采用 261270、261271、261272。积木与按钮采用前两个。A 为真机，R 为 A 中点，E 先仿真后真机。"
        "历史基线与新增模型使用相同配对起点。",
        "## 一、内部复核均值",
        "单位 mm。每格每种子 24 轨、384 个窗口。",
        table("任务|指标|方案|R|A|E",means),
        "## 二、门控输出",
        "按前视、左腕、右腕排列。各窗权重之和为 3。标准差先在单一种子内按窗口计算，再平均种子。",
        table("任务|方案|组|平均权重|窗间标准差",cameras),
        "## 三、梯度冲突",
        "各组依种子顺序排列余弦。负数计数合并三个检查点，只作描述。R 与 A 来自同一训练过程。",
        table("任务|方案|R|A|E|负值次数",conflict),
        "## 四、逐项配对差",
        "EA、ER、AR 为同视角的前组减后组。单字母为同组的两视角之差。单位 mm。逐种子按编号排序。正轨数指种子平均后差大于零的轨迹数，分母 24。",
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
    body = md.render(main).replace('href="V24_tables.md"','href="#appendix"')
    body = body.replace("<h2>三、实验方法", "".join(svg)+"<h2>三、实验方法")
    body += '<article id="appendix">'+md.render(extra).replace('href="V24.md"','href="#top"')+'</article>'
    body = re.sub('<a href="\\.\\./[^"]+">([^<]+)</a>',r"\1",body)
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Sim V2.4 镜头门控和关系监督</title><style>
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
    require(list(map(html.unescape,cells))==values and page.count("<table>")==9,"table coverage")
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
    text = w/"publish/reports/v2.4"
    for name,data in ((text/"V24.md",main),(text/"V24_tables.md",extra),(w/"V24.html",page)):
        write(name,data)
        require(name.read_text(encoding="utf8")==data,"report bytes")
    doc = read(w/"science.json")
    require(build(doc,read(w/"diagnostics.json"))==(main,extra) and page==render(main,extra,doc),"claims")
    count = verify_page(page,main,extra,doc)
    write(w/"checks.json",read(w/"cohort.json"))
    print("verified cells",count,"contrasts",len(HEAD)*3,"hash",sha(w/"V24.html"))
