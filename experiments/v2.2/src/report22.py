"""Reconstruct all report tables from the gated score panel and coverage records."""
import hashlib
import html
import json
from pathlib import Path
import re
import numpy as np

from data22 import TASKS,FOLDS,SEEDS,read,sha,write,require
from score22 import PRIMARY

NAMES = {"blocks":"积木","fruit":"水果","buttons":"按钮"}
SETS = dict(real_fit="真机拟合",new_fit="仿真拟合",real_check="真机内部复核")
HEAD = dict(goal_E_A="目标 E−A",goal_E_R="目标 E−R",packet_E_A="动作 E−A",packet_E_R="动作 E−R")


def fmt(q):
    return f"{q['diff']:+.3f} [{q['ci'][0]:+.3f}, {q['ci'][1]:+.3f}]"


def judgement(q):
    return "改善" if q["ci"][1]<0 else "退化" if q["ci"][0]>0 else "覆盖零"


def table(header,rows):
    cells = [header.split("|"),["---"]*len(header.split("|"))]+list(rows)
    require(all(len(row)==len(cells[0]) for row in cells),"uneven columns")
    return "\n".join("|"+"|".join(map(str,row))+"|" for row in cells)


def build(doc,probe,errors):
    stats = doc["tasks"]
    verdict = {k:all(stats[t]["paired"][k]["ci"][1]<0 for t in TASKS) for k in PRIMARY}
    require(verdict==doc["decisions"],"decision drift")
    levels,main,extra,quality,candidates,masked,detail,rel = [],[],[],[],[],[],[],[]
    for t in TASKS:
        name = NAMES[t]
        result = stats[t]
        v,q = result["scores"],result["paired"]
        for k in ("goal","packet"):
            title = "一秒目标" if k=="goal" else "五拍动作"
            levels.append([name,title,*[f"{v[k][g]:.3f}" for g in "RAE"]])
            main.append([name,title,fmt(q[k+"_E_A"]),fmt(q[k+"_E_R"]),fmt(q[k+"_A_R"])])
        for g in "RAE":
            quality.append([name,g,*[f"{v[k][g]:.4f}" for k in
                                      ("short","half","goal","left","right","angle","closure")]])
            rel.append([name,g,*[f"{x:.6f}" if x is not None else "无有效对" for x in result["relation"][g]]])
        for fold in FOLDS:
            u = result["coverage"][fold]
            require(u["windows"]==(384 if fold=="real_check" else 192),"windows")
            candidates.append([name,SETS[fold],u["windows"],u["visible"],
                               " / ".join(map(str,u["matched"]))," / ".join(map(str,u["pairs"]))])
        masked.append([name,*[fmt(result["mask_minus_full_A"][k])
                              for k in ("no_wrist","no_vision","no_history")]])
        for key,item in sorted(q.items()):
            detail.append([name,key,fmt(item),judgement(item),
                           " / ".join(f"{a:+.3f}" for a in item["seeds"]),
                           f"{item['best']:+.3f} / {item['worst']:+.3f}"])
    native = probe["native"]
    rows = probe["integration"]
    effects = np.array([v["effect"] for v in rows])
    require(effects.shape==(6,6) and effects.min()>0 and len(detail)==99,"diagnostic coverage")
    decisions = []
    for key in PRIMARY:
        line = [HEAD[key],*[judgement(stats[t]["paired"][key]) for t in TASKS],
                "支持" if verdict[key] else "未支持"]
        decisions.append(line)
    summary = "，".join(HEAD[k]+"在 "+str(sum(stats[t]["paired"][k]["ci"][1]<0 for t in TASKS))+" 个任务改善" for k in PRIMARY)
    side = [k for k in PRIMARY if verdict[k]]
    evidence = "、".join(HEAD[k] for k in side) or "无"
    improved = [NAMES[t] for t in TASKS if stats[t]["paired"]["goal_E_R"]["ci"][1]<0
                and stats[t]["paired"]["goal_E_A"]["ci"][1]>=0]
    msg = ("在"+"、".join(improved)+"上，E 相对 R 的目标误差下降，但相同总计算量下尚无超越 A 的证据。"
           if improved else "固定计算量与固定真机呈现量须分别看配对区间。")
    loss = [NAMES[t] for t in TASKS if stats[t]["mask_minus_full_A"]["no_vision"]["ci"][0]>0]
    mask_msg = ("移除全部视觉后目标误差明确上升的任务为"+("、".join(loss) or "无")+"。")
    return "\n\n".join([
        "# Sim V2.2　多时距双臂监督与仿真预训练",
        "## 摘要",
        f"**实测**　{summary}。达到三个任务同时改善标准的主检验为{evidence}。"
        "比较范围为真机训练分区内预留轨迹的离线预测，固定预算下用仿真替换一半真机呈现，或在真机呈现量固定时增加等量仿真训练。",
        "三视角、过去动作、连续候选、二维相对运动和双臂未来标签已进入同一流程。"
        "主项目仿真缓存可核对实发记录。官方示范的动作与下一状态重合，不能恢复真机实际下发日志。"
        "本轮训练 H-JEPA 的部分网络与诊断头，原版 INTACT 仅做零更新接入。",
        "## 一、实验目的",
        "接续 [V2.1](../v2.1/V21.md) 与 [接口审计](../v2.1.1/V211.md)，核查观测、目标、动作监督的来源和有效时间。"
        "在同一结构上检验预训练后微调 E 的收益能否超过纯真机训练 A 和预算中点 R。",
        "## 二、整体结论",
        "下表给出 E 减对照的配对判断。95% 区间完全低于零为改善，高于零为退化，其余为覆盖零。"
        "按未舍入值判断。三任务上界均低于零才支持该主检验，未做多重比较校正。",
        table("主检验|积木|水果|按钮|跨任务判定",decisions),
        "## 三、实验方法",
        "依照[冻结协议](../../experiments/v2.2/PROTOCOL.md)核对分区和版本。144 条整轨，432 路视频与 144 张逐轨状态表，"
        "每任务真机拟合 12 轨、仿真拟合 12 轨、真机内部复核 24 轨。每轨 16 个固定起点，共 2304 个窗口。"
        "原 45 条验证与 45 条盲测继续封存。复核轨来自训练分区且与旧版有重叠，未知根布局独立性未证。",
        "前、左腕、右腕各取当前与前 100 ms 的 RGB，按 4×3 网格平均，保留当前值及变化。三路视频 PTS 对齐到 20 Hz，"
        "不代表硬件曝光同步。前视每 100 ms 匹配最多 4 个色块。身份只在连续可见段内有效。"
        "监督每个候选的二维位移与起点前两槽间相对向量的变化，缺失掩蔽。无三维真值或跨相机实例标签。",
        "本体为左右臂末端、夹爪和关节。仿真关节滞后一行。每个窗口只见动作列 t−5 至 t−1，最后一行等于当前末端，"
        "以当前位姿为参考。双臂均预测 XYZ 偏移、相对旋转向量和绝对闭合度。"
        "0.1、0.5、1 秒分别对应 20 Hz 的 2、10、20 拍及 30 Hz 的 3、15、30 拍。"
        "五拍动作监督来自示范动作列 t 至 t+4，跨 250 ms，与 30 Hz 五拍包的约 167 ms 有别。",
        f"从头训练 {probe['parameters']:,} 个参数。复用主项目 H-JEPA 编码器和前三段预测网络，重新定义物理时距。"
        "同时监督正面未来网格、候选位移与关系、双臂子目标和条件动作头。四项 Smooth L1 权重依次为 0.2、0.2、1、1。"
        "当前动作头读取预测子目标与编码结果，不使用未来真值。固定工程尺度，未载入历史权重或用仿真拟合 A 的统计。",
        "每任务 7 个配对种子。A 为 400 步纯真机，R 为同次训练第 200 步快照。E 先仿真 200 步再真机 200 步，优化器连续。"
        "批量 256，A 和 E 各呈现 102400 次。R 和 E 的 51200 次真机呈现逐项同序。训练合计 16800 步。"
        "每轨先等权平均 16 个窗口，再对种子和整轨配对重抽 4000 次。共核对 24192 条分支窗口记录，不能按独立轨迹数理解。",
        "## 四、实验结果",
        "### 1. 真机内部复核",
        "单位 mm，越低越好。目标取一秒后两臂中较大欧氏误差，动作先逐拍取较大误差再平均五拍。每格 7 个种子、24 轨、384 个起点。",
        table("任务|指标|R 纯真机中点|A 纯真机|E 仿真后真机",levels),
        "下表均为前者减后者，单位 mm，括号内为配对 95% 区间。E−A 固定总步数，E−R 固定真机呈现量，A−R 表示重复真机训练 200 步的影响。",
        table("任务|指标|E−A|E−R|A−R",main),
        "### 2. 观测和关系有效性",
        "固定 A 权重，分别把指定特征置零。下表为屏蔽后减完整输入的一秒误差，单位 mm。"
        "腕视屏蔽保留前视，全部视觉屏蔽含候选。动作史屏蔽保留当前本体。"+mask_msg,
        table("任务|去双腕视角|去全部视觉|去动作史",masked),
        "每个窗口至多四个候选和一对关系。三列时距依次为 0.1 / 0.5 / 1 秒，丢失的身份不计为有效监督，窗口仍保留在目标与动作评分中。",
        table("任务|分组|窗口|当前可见候选|连续候选数|有效关系对数",candidates),
        "### 3. 实发监督与原版核心",
        f"主项目仿真训练缓存另有 {native['layouts']} 个布局、{native['packets']} 包和 {native['views']} 路次已编码视觉。"
        f"核对 {native['issued_pairs']} 对相邻包，投影后实发标签与下一包历史最大绝对差 {native['issued_max']:.8g}，"
        f"实测与实发反馈反算偏差 {native['feedback_max']:.8g}。各布局末包没有后继回读。"
        f"三个时距可用的双臂监督数依次为 {' / '.join(map(str,native['target_pairs']))}。"
        "仿真时序指令编号不能替代物体身份，未取得真机实发记录。",
        f"对两域三任务各一条拟合轨迹的 16 个窗口，每次仅将一侧一时距的归一化子目标首维加 0.1。"
        f"共 576 次首包响应，最大绝对通道变化的最小值 {effects.min():.7g}。"
        f"动作损失对各臂各时距子目标的最小梯度范数 {min(v['gradient'] for v in rows):.7g}。"
        "原版 INTACT 使用固定重复投影与示范动作代理，参数未变。检查表明存在计算依赖，无法证明动作方向正确。",
        f"既有 A12、R12、E12 的 {probe['baseline']} 个历史预测逐项复现。重放本轮全部权重与输入干预。"
        f"从原始缓存独立重建双臂标签，最大全量偏差 {max(errors):.7g}。"
        "身份检测器共用，关系掩码和位移独立复算。详情见[配对、分时距和逐种子附表](V22_tables.md)。",
        "## 五、问题分析",
        "**推断**　"+msg+"E−R 包含额外计算。只有 E−A 与 A−R 同时考察才能区分替代和追加。"
        "固定权重置零属于输入敏感性诊断，无法替代从头重训的视觉消融。视觉候选可能匹配到背景，"
        "三路颜色网格并未校准到共同世界坐标。受同一嵌套训练集和少量轨迹限制，不能跨版本直接归因。",
        "**证据边界**　实发反馈来源为主项目仿真训练记录。两域示范的真实动作下发、三维实例关系、目标区和终止意图仍不完整。"
        "未运行独立 MuJoCo 闭环、官方仿真整局或真机执行。预测误差不表示任务成功率。",
        "## 六、下一步计划",
        "**待验证假设**　用独立标注复核身份切换和物体对手、目标区关系，并将带时间戳的实发历史与实测状态分开建模后，"
        "视觉监督可能改善动作。下一轮先固定接口和真机基线，独立去除关系损失、腕视或动作史重训，再决定完整联合训练预算。",
        "评分账本 SHA-256 为 `"+doc["score_sha256"]+"`。"
    ])+"\n", "\n\n".join([
        "# Sim V2.2　真机内部复核附表",
        "[主报告](V22.md) · [配置](../../experiments/v2.2/configs/v22.json)",
        "## 双臂目标",
        "前三列为各时距双臂较大位置误差，左右臂单列一秒位置误差，单位 mm。其余为一秒双臂较大姿态测地误差和闭合度绝对偏差。",
        table("任务|方法|0.1 s|0.5 s|1 s|左臂|右臂|姿态 rad|闭合度",quality),
        "## 二维相对运动",
        "仅在主表列明的真机复核有效关系对上计算二维向量变化预测的欧氏误差，横纵分量按图宽、图高归一化，跨种子平均。"
        "此表按可见的窗口计数，不能推断语义身份正确率。",
        table("任务|方法|0.1 s|0.5 s|1 s",rel),
        "## 逐轨配对差与 95% 区间",
        "种子顺序 261270 至 261276，按左项减右项。short、half、goal 为 0.1、0.5、1 秒目标，packet 为五拍，left、right 分臂。"
        "no_wrist、no_vision、no_history 在各分支同样屏蔽后的跨方案差，与主表固定 A 的输入干预不同。"
        "angle 为弧度，closure 为闭合度，其余为 mm。最佳和最差按单轨先平均种子及窗口。未校正多重性。",
        table("任务|对比|配对差 [95%]|判断|七种子差|最佳 / 最差单轨",detail)
    ])+"\n"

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
    svg = ['<svg viewBox="0 0 940 490" role="img" aria-label="预训练差值与配对区间，单位毫米">',
           '<path stroke="#42697a" d="M400 26 V455"/>',
           '<text x="160" y="19">← 预训练误差更小</text><text x="396" y="19">0</text>',
           '<text x="508" y="19">误差更大 →</text>']
    for i,(label,q) in enumerate(groups):
        y = 48+i*35
        lo,hi = q["ci"]
        color = "#06755d" if hi<0 else "#ac401f" if lo>0 else "#576581"
        svg.extend([f'<text x="10" y="{y+5}">{label}</text>',
                    f'<line x1="{X(lo):.4f}" x2="{X(hi):.4f}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="3"/>',
                    f'<circle cx="{X(q["diff"]):.4f}" cy="{y}" r="5" fill="{color}"/>',
                    f'<text x="655" y="{y+5}">{fmt(q)}</text>'])
    svg.append('<text x="10" y="483">均值差及配对 95% 区间（mm）　绿色改善，橙色退化，灰色覆盖零</text></svg>')
    body = md.render(main).replace('href="V22_tables.md"','href="#appendix"')
    body = body.replace("<h2>三、实验方法", "".join(svg)+"<h2>三、实验方法")
    body += '<article id="appendix">'+md.render(extra).replace('href="V22.md"','href="#top"')+'</article>'
    body = re.sub('<a href="\\.\\./[^"]+">([^<]+)</a>',r"\1",body)
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Sim V2.2 监督链和迁移对照</title><style>
body{background:#f0f4f2;color:#193343;font:16px/1.8 system-ui;margin:0}
main{max-width:1050px;margin:auto;padding:3vw;background:white}h1,h2{line-height:1.4}
h2{color:#086854;border-top:1px solid #d1e0db;padding-top:18px}table{width:100%;border-collapse:collapse}
th,td{text-align:right;font-size:14px;padding:6px 8px;white-space:nowrap}
th{background:#123f50;color:white}tr:nth-child(even){background:#eff5f5}
section{overflow:auto}svg{width:100%;font:15px system-ui;margin:22px auto;background:#f4f8f8}
a{color:#0e6775}code{overflow-wrap:anywhere}</style><main id="top">"""+body.replace("<table>","<section><table>").replace("</table>","</table></section>")+"</main></html>"


def main(w):
    doc = read(w/"science.json")
    probe = read(w/"probe.json")
    errors = [read(w/f"audit_{t}.json")["error"] for t in TASKS]
    main,extra = build(doc,probe,errors)
    page = render(main,extra,doc)
    text = w/"publish/reports/v2.2"
    for name,data in ((text/"V22.md",main),(text/"V22_tables.md",extra),(w/"V22.html",page)):
        write(name,data)
        require(name.read_text(encoding="utf8")==data,"report bytes")
    doc = read(w/"science.json")
    require(build(doc,read(w/"probe.json"),errors)==(main,extra) and page==render(main,extra,doc),"claims")
    cells = re.findall(r"<t[dh]>([^<]*)</t[dh]>",page)
    values = [v for row in (main+extra).splitlines() if row.startswith("|") and not row.startswith("|---")
              for v in row[1:-1].split("|")]
    require(list(map(html.unescape,cells))==values and page.count("<table>")==8,"table coverage")
    points = [float(v) for v in re.findall(r'<circle cx="([^"]+)"',page)]
    rows = [doc["tasks"][t]["paired"][k] for t in TASKS for k in PRIMARY]
    limit = max(abs(a) for q in rows for a in q["ci"])*1.05 or 1
    np.testing.assert_allclose(points,[400+q["diff"]/limit*230 for q in rows],atol=.0001,rtol=0)
    write(w/"checks.json",read(w/"cohort.json"))
    print("verified cells",len(cells),"contrasts",len(rows),"hash",sha(w/"V22.html"))
