"""Render the full paired panel, semantic audit and predeclared decisions."""
import html
import re
import numpy as np

from data22 import read, write, sha, require, TASKS, FOLDS
from report22 import table, fmt, NAMES, SETS
from pairs23 import VARIANTS, ARMS

LABEL = dict(full="完整",wrist="去腕视",relation="去关系监督",history="去历史")
HEAD = {f"goal_{v}_A":"A "+LABEL[v] for v in VARIANTS[1:]}


def dec(x):
    return "无" if x is None else f"{x:.3f}"


def build(doc,audit):
    data = doc["tasks"]
    p = data["fruit"]["paired"]
    decisions = doc["decisions"]
    tests,contrasts,ablation,quality,detail,values,relations,coverage = ([] for _ in range(8))
    for v in VARIANTS[1:]:
        tests.append([LABEL[v],fmt(p[f"goal_{v}_dER"]),fmt(p[f"goal_{v}_dEA"]),
                      *["支持" if decisions[k+"_"+v] else "未支持" for k in ("fruit","A")]])
    for t in TASKS:
        task = data[t]
        for v in VARIANTS:
            stats = task["paired"]
            if v!="full":
                ablation.append([NAMES[t],LABEL[v],*[fmt(stats[f"{k}_{v}_{a}"])
                                  for k in ("goal","packet") for a in "AE"]])
            if t=="fruit":
                contrasts.append([LABEL[v],*[fmt(p[f"goal_{v}_{k}"]) for k in ("EA","ER","AR")]])
            for m,title in (("goal","一秒目标"),("packet","五拍动作")):
                values.append([NAMES[t],LABEL[v],title,*map(dec,task["scores"][m][v])])
            for a in ("zero","R","A","E"):
                if a=="zero" and v!="full":
                    continue
                relations.append([NAMES[t],LABEL[v] if a!="zero" else "静止",a,
                                  *map(dec,task["pair"][v][a])])
        for k,r in sorted(task["paired"].items()):
            metric,variant,term = k.split("_")
            detail.append([NAMES[t],"目标" if metric=="goal" else "动作",LABEL[variant],term,
                           fmt(r)," / ".join(f"{x:+.3f}" for x in r["seeds"]),r["worse"]])
        for fold in FOLDS:
            q = audit["quality"][t+"_"+fold]
            quality.append([NAMES[t],SETS[fold],q["windows"],q["pairs"][2],q["strict"][2],
                            q["moving"][2],q["strict_moving"][2],dec(q["motion_px"][2])])
            for j,h in enumerate(("0.1","0.5","1")):
                coverage.append([NAMES[t],SETS[fold],h,
                    *[q[k][j] for k in ("pairs","strict","ambiguous","border","appearance","moving","strict_moving")],
                    dec(q["motion_px"][j]),dec(q["strict_motion_px"][j])])
    notes = audit["points"]
    anchors = [[SETS[k],12,q["labelled"],q["empty"],dec(q["median"]),q["hit"],q["matched"],
                q["top"],q["durable"]] for k,q in notes.items()]
    native = audit["native"]
    supported = "、".join(LABEL[v] for v in VARIANTS[1:] if decisions["fruit_"+v]) or "无"
    relies = "、".join(LABEL[v] for v in VARIANTS[1:] if decisions["A_"+v]) or "无"
    def describe(v):
        def diff(k):
            return f"{p['goal_'+v+'_'+k]['diff']:+.3f}"
        return (f"- {LABEL[v]}后，E 本身变化 {diff('E')} mm，R 变化 {diff('R')} mm，"
                f"E−R 改变 {diff('dER')} mm。")
    main = "\n\n".join([
        "# Sim V2.3　水果跨域退化、关系监督与单因素重训",
        "## 摘要",
        f"**实测**　水果三个配对种子的完整模型一秒目标 E−R 为 {fmt(p['goal_full_ER'])} mm，"
        f"E−A 为 {fmt(p['goal_full_EA'])} mm。使 E−R 向更低误差方向移动且 95% 区间未跨零的操作为「{supported}」。"
        f"纯真机 A 在三任务均出现明确目标退化的操作为「{relies}」。均为离线示范复核，未做完整联合训练或机器人执行。",
        "## 一、实验目的",
        "复现 [前版](../v2.2/V22.md) 七种子对照，判断水果退化能否归因于腕视、二维关系监督或历史输入。"
        "在完整 H-JEPA＋INTACT 联合训练前检查物体语义与实发反馈。检验方法见[冻结协议](../../experiments/v2.3/PROTOCOL.md)。",
        "## 二、整体结论",
        "下表给出水果一秒目标误差的差中差，单位 mm。去除后的跨组差减去完整模型的同一差，负数表示差值下降。"
        "水果假设要求 E−R 变化上界小于零。A 依赖要求三任务去除后相对完整误差的下界均大于零。六项判据均保留。",
        table("操作|水果 E−R 变化 [95%]|水果 E−A 变化 [95%]|水果假设|A 依赖",tests),
        "## 三、实验方法",
        "每任务 12 轨真机拟合、12 轨仿真拟合、24 轨训练分区内互斥真机复核。每轨 16 起点。原 45 条验证和 45 条盲测继续封存。"
        "三项消融分别从头训练。只读复现完整模型 63 份权重，按历史顺序以水果前三种子和积木、按钮前二种子配对。"
        "固定总预算 16800 步，新增 21 单元、63 份权重，每单元 A 真机 400 步含 R 中点 200 步，E 仿真 200 再真机 200，批量 256。"
        "A、E 各呈现 102400 次，R 和 E 的 51200 次真机呈现顺序相同。模型均为前版 241033 参数的 H-JEPA 子网与诊断头。",
        "腕视和历史在训练、推理同步移除。关系仅取消两项相对运动的显式损失，保持原分母、单体运动监督和目标头的间接梯度。"
        "预测 0.1、0.5、1 秒，20 Hz 示范与 30 Hz 仿真按物理时距换算。按种子和整轨配对重抽 4000 次。"
        "共 28 个分片、32256 条分支窗口记录。区间未经多重比较校正。种子数少且复用历史复核轨，根布局独立性未证。",
        "## 四、实验结果",
        "### 1. 水果预算对照",
        "一秒目标取双臂中较大的欧氏位置误差，单位 mm，方向为前者减后者。E−A 固定总步数，E−R 固定真机呈现量，A−R 表示纯真机继续训练。",
        table("变体|E−A [95%]|E−R [95%]|A−R [95%]",contrasts),
        "### 2. 单因素移除与完整模型之差",
        "各列为同一组内去除后减完整模型，单位 mm，负为改善。动作逐拍取双臂较大位置误差再平均五拍。每种子每任务 24 条复核轨，每轨 16 窗口。",
        table("任务|操作|目标 A [95%]|目标 E [95%]|动作 A [95%]|动作 E [95%]",ablation),
        "### 3. 关系质量",
        "前视候选按面积排序，从首帧前两槽跟踪。原有效对要求身份连续。严格对另要求每一跳双向近邻有间隔且局部外观一致。"
        "下表取一秒，运动指相对变化至少 2 像素。末列为原有效对的变化中位数，按 160×90 坐标。",
        table("任务|分区|窗口|原有效|严格|原运动|严格运动|中位 px",quality),
        "在水果拟合轨第八个窗口，独立于候选结果目视估读一颗可识别水果及筐的位置。端点相隔一秒。"
        "下表中位距离从有候选的已标首帧计算，320×180 坐标，近邻半径 16 像素。两端要求同 ID，前两槽要求另一个 ID 同时靠近筐。"
        "未知与遮挡不强行赋值。单次 Agent 点标有静态和可见性偏差，样本少，只说明位置相容性。",
        table("分区|总数|已标|无候选|中位 px|首帧邻近|两端|前两槽配对|兼严格",anchors),
        "### 4. 动作来源",
        f"两域 144 轨共 {sum(audit['adjacent'].values())} 个相邻时刻均满足示范动作行等于下一行末端状态。"
        "过去五行代理实际携带截至当前的运动史。没有真机下发日志，无法分离真实控制意图与跟踪误差。",
        f"独立的 30 Hz 仿真训练缓存 {native['packets']} 包，{native['issued_pairs']} 对投影指令与下一包实发历史最大绝对差 "
        f"{native['issued_max']:.8g}，反馈反算偏差 {native['feedback_max']:.8g}。"
        f"同拍实测与实发按臂平均位置差 {native['measured_mm']:.3f} mm（{native['arm_ticks']} 个臂时刻）。未混入示范拟合。",
        "## 五、问题分析",
        "**实测**　以下分解使用水果的三个配对种子。正值表示该项误差或差值增加。",
        "\n".join(describe(v) for v in VARIANTS[1:]),
        "**推断**　E−R 还包含额外 200 步优化的效应。若 R 变差导致差值缩小，不能据此删模块。"
        "去历史同时移除了重复的实测状态信息。去关系只检验额外显式损失，单体位移仍可推导关系。严格筛选可能偏向静止背景，"
        "需对照[附表](V23_tables.md)中的零变化误差。没有验证三维关系或动作可执行性。",
        "**证据边界**　离线位置误差无法推出任务成功率。未运行独立 MuJoCo 闭环、官方整局、真机或完整 INTACT 联合更新。",
        "## 六、下一步计划",
        "**待验证假设**　在独立双人标注的运动片段上监督物体、手和目标区，比面积排序关系更能预测一秒目标。"
        "先建立可审计实发日志与缺失掩码，保留 A、E、R，匹配呈现量后单独验证。不得据本次小样本结果选择有利种子。",
        "评分账本 SHA-256 为 `"+doc["score_sha256"]+"`。"
    ])+"\n"
    extra = "\n\n".join([
        "# Sim V2.3　原始均值、关系质量与配对差",
        "[主报告](V23.md)　水果用 261270 至 261272，积木与按钮用 261270 和 261271。均为真机训练分区内复核。"
        "去历史移除示范代理。各行 24 轨 × 16 窗口 × 对应种子数。",
        "## 一、双臂位置误差",
        "单位 mm。R 为纯真机中点，A 纯真机，E 仿真后真机。数值越低越好。",
        table("任务|变体|指标|R|A|E",values),
        "## 二、二维监督",
        "计数以各分区全部窗口为基础。歧义、边界、外观按此顺序归入首个失败原因。运动门槛为 2 px。末两列为中位数，单位 px。",
        table("任务|分区|秒|有效|严格|歧义|边界|外观|运动|严格运动|原变化|严格变化",coverage),
        "## 三、一秒关系误差",
        "预测前两槽相对位移的误差，160×90 坐标，单位 px。在有效或严格窗口内对种子与窗口取均值。静止行预测零变化。"
        "去关系监督组的读出没有直接标尺约束，仅作诊断。无有效窗口标无。",
        table("任务|变体|组|有效|严格",relations),
        "## 四、完整配对统计",
        "单位 mm。EA、ER、AR 为前组减后组。单字母为同组去除后减完整。dEA、dER 为相应组差在去除后相对完整的变化。"
        "正轨数为 24 条轨迹中先平均窗口与种子后差值大于零的数量。逐种子按编号升序。",
        table("任务|指标|变体|对比|差 [95%]|逐种子|正轨数",detail)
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
    svg = ['<svg viewBox="0 0 940 385" role="img" aria-label="去除后减完整与配对区间，单位毫米">',
           '<path stroke="#42697a" d="M400 26 V350"/>',
           '<text x="160" y="19">← 去除后误差更小</text><text x="396" y="19">0</text>',
           '<text x="508" y="19">去除后误差更大 →</text>']
    for i,(label,q) in enumerate(groups):
        y = 48+i*35
        lo,hi = q["ci"]
        color = "#06755d" if hi<0 else "#ac401f" if lo>0 else "#576581"
        svg.extend([f'<text x="10" y="{y+5}">{label}</text>',
                    f'<line x1="{X(lo):.4f}" x2="{X(hi):.4f}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="3"/>',
                    f'<circle cx="{X(q["diff"]):.4f}" cy="{y}" r="5" fill="{color}"/>',
                    f'<text x="655" y="{y+5}">{fmt(q)}</text>'])
    svg.append('<text x="10" y="378">A 组去除后减完整，一秒目标误差变化与配对 95% 区间（mm）　绿色改善，橙色退化，灰色覆盖零</text></svg>')
    body = md.render(main).replace('href="V23_tables.md"','href="#appendix"')
    body = body.replace("<h2>三、实验方法", "".join(svg)+"<h2>三、实验方法")
    body += '<article id="appendix">'+md.render(extra).replace('href="V23.md"','href="#top"')+'</article>'
    body = re.sub('<a href="\\.\\./[^"]+">([^<]+)</a>',r"\1",body)
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Sim V2.3 关系可靠性与单因素重训</title><style>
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
    text = w/"publish/reports/v2.3"
    for name,data in ((text/"V23.md",main),(text/"V23_tables.md",extra),(w/"V23.html",page)):
        write(name,data)
        require(name.read_text(encoding="utf8")==data,"report bytes")
    doc = read(w/"science.json")
    require(build(doc,read(w/"diagnostics.json"))==(main,extra) and page==render(main,extra,doc),"claims")
    count = verify_page(page,main,extra,doc)
    write(w/"checks.json",read(w/"cohort.json"))
    print("verified cells",count,"contrasts",len(HEAD)*3,"hash",sha(w/"V23.html"))
