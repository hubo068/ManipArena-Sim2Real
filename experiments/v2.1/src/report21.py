"""V2.1 paired estimates, tables and checked SVG graphics."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"v1.1/src"))
from report11 import TASK, audit_tables, check, interval, num, read, result_text, table


from stats21 import SIZES, PAIRS, INTERACTIONS, PRIMARY, SOURCES, CASES


PREFIXES = {"":"真机示范目标","sim_":"仿真示范目标","tracking_":"无扰跟踪","recovery_":"恢复残差"}
COLORS = dict(R="#76529a", A="#0c5578", C="#cc5707", E="#02836b")
TITLES = dict(R="纯真机 200 步", A="纯真机 400 步", C="交错混合", E="先仿真后真机")
DENOM = dict(blocks=(72,99,11),fruit=(129,100,18),buttons=(107,132,15))


def label(key):
    if key in INTERACTIONS:
        return key[0]+"−"+key[2]+" 的规模交互"
    return "−".join(PAIRS[key])


def trials(tasks, prefix, kind, reference):
    groups = [[],[],[]]
    for t,title in TASK.items():
        for n in SIZES:
            q = tasks[t]["paired"][prefix+f"{kind}{n}_{reference}{n}"]
            lo,hi = q["ci"]
            groups[0 if hi<0 else 1 if lo>0 else 2].append(title+str(n)+"轨")
    return groups


def changes(tasks,prefix,kind,reference):
    better,worse,open_ = trials(tasks,prefix,kind,reference)
    return ["、".join(better) or "无","、".join(worse) or "无",len(open_)]


def study(doc,training):
    data = doc["tasks"]
    check(set(doc["decisions"])==set(PRIMARY) and len(PRIMARY)==17,"verdict coverage")
    verdicts = []
    for key in PRIMARY:
        supported = all(data[t]["paired"][key]["ci"][1]<0 for t in TASK)
        check(supported==doc["decisions"][key],"claim mismatch")
        if supported:
            verdicts.append(label(key))
    curves,fix,extra,closed,scale,check_rows = [],[],[],[],[],[]
    for t,title in TASK.items():
        result = data[t]
        q = result["paired"]
        check((result["real_n"],result["sim_n"],result["loop_n"])==DENOM[t]
              and len(q)==128,"denominator")
        for n in SIZES:
            keys = [k+str(n) for k in COLORS]
            curves.append([title,n,*(num(result["goals"]["real"][k]) for k in keys),
                           interval(q[f"A{n}_R{n}"])])
            for rows,ref in ((fix,"A"),(extra,"R")):
                rows.append([title,n,*(interval(q[f"{k}{n}_{ref}{n}"]) for k in "CE")])
            closed.append([title,n,*(num(result["sets"][k][CASES[0]]["mean"]) for k in keys),
                           *(num(result["sets"][k][CASES[1]]["residual"]) for k in keys)])
        scale.append([title,*(interval(q[k]) for k in ("A12_A6","A24_A12","A48_A24","A48_A6"))])
        check_rows.append([title,*(interval(q[k]) for k in INTERACTIONS)])
    b = training["bridge"]
    check(b["future_max"]==0 and b["updates"]==0 and b["action_shape"]==[12,5,5,14]
          and b["pred_shape"]==[12,2,4,96] and min(b["gradients"].values())>0,"causality")
    effects = [[name,f'{b[k]:.6f}'] for k,name in (
        ("future_max","替换未来观测与标签"),("goal_effect","目标换成当前状态"),
        ("image_effect","清空当前物体槽"),("history_effect","清空动作史与夹爪增量"),
        ("rollout_effect","替换递推方式"))]
    total = "、".join(verdicts) or "无"
    compare = [[k+"−"+ref,*changes(data,"",k,ref)] for ref in "AR" for k in "CE"]
    def evidence(k):
        return "、".join(TASK[t]+" "+num(data[t]["paired"][k]["diff"],True) for t in TASK)
    def summary(ref):
        return "，".join(k+" 在 "+str(len(trials(data,"",k,ref)[0]))+" 个条件改善、"+
                         str(len(trials(data,"",k,ref)[1]))+" 个条件退化" for k in "CE")
    return "\n\n".join([
        "# Sim V2.1｜增加真机示范后，仿真数据还能带来多少收益？",
        "## 摘要",
        "三个任务各用 6、12、24、48 条真机训练轨迹，仿真固定 12 条。纯真机训练 400 步，"
        "从 6 轨增加至 48 轨后，一秒目标误差变化为 "+evidence("A48_A6")+" mm。负值表示改善。",
        "每个方案有 12 个任务与规模组合。固定总更新次数时，"+summary("A")+"。"
        "保持真机样本呈现量并增加等量仿真时，"+summary("R")+"。"
        "其余组合的配对区间覆盖零。C 为交错混合，E 为仿真预训练后真机微调。",
        "主项目 H-JEPA 规划器和原版 INTACT 核心已在两域训练窗口上完成前向和反向验证。"
        "下轮应分别验证完整网络训练和增加独立轨迹的作用。"
        "本轮学习曲线只适用于固定的轻量预测器，闭环只覆盖独立 MuJoCo 一秒无接触运动。",
        "## 一、实验目的",
        "在[上轮](../v2.0/V20.md)基础上分别检验三个问题。增加独立真机轨迹是否降低误差，"
        "用仿真替代部分训练是否值得，以及原真机样本全部保留时追加仿真能带来多少变化。"
        "另行核查感知、预测和动作核心之间的因果性与梯度传递。",
        "## 二、整体结论",
        f"**实测**　17 项主检验中，按三任务的 95% 区间上界均小于零判定，支持 {len(verdicts)} 项。"
        "获得支持的比较为 "+total+"。全部差值均为前者减后者，单位 mm。",
        "逐任务和规模读数见下表。改善和退化分别要求 95% 配对区间完全低于、高于零。未做多重性校正，"
        "同一轨迹多次用于不同对照，计数不等同于独立重复。",
        table("真机示范目标|改善条件|退化条件|区间覆盖零的条件数",compare),
        "## 三、实验方法",
        "沿用[预先冻结的协议](../../experiments/v2.1/PROTOCOL.md)。积木、水果、按钮的真机示范内部复核"
        "分别为 72、129、107 轨，仿真分别为 99、100、132 轨，每轨一个起点。"
        "原 45 条验证与 45 条盲测完全封存。各域按整轨隔离，核对视频摘要和帧时钟。复核轨在前版使用过，"
        "不能据此估计未知根布局泛化。",
        "每任务从既有 12 轨先取前 6 轨，在剩余拟合池中依序增加 12 和 24 轨，组成四个嵌套规模。"
        "每轨固定 64 个窗口。仿真固定同一组 12 轨。七个种子共享轨迹集合。"
        "样本呈现包括重复抽取。R 和 A 来自同一训练过程。C、E 和 R 的真机窗口与视图序列完全相同，"
        "C、E 的仿真序列也相同。",
        table("方案|更新步|真机呈现|仿真呈现|用途",[
            ["R 纯真机中点",200,51200,0,"固定真机呈现的对照"],
            ["A 纯真机终点",400,102400,0,"固定总预算的对照"],
            ["C 各半交错",400,51200,51200,"每批两域各半"],
            ["E 仿真后真机",400,51200,51200,"前后各 200 步"]]),
        "主实验采用 V2.0 的 247→32→6 预测器，固定随机初值、输入尺度和优化器。"
        "从本体、物体槽、图像网格中等概率抽取训练视图，评价统一使用物体槽。"
        "20 Hz 观测只取当前及过去，仿真关节滞后一行，真机当行。三帧关联只提供二维候选。"
        "目标是双臂一秒后位置，误差取两臂较大的欧氏距离。先在整轨和种子上配对，再重抽 4000 次。",
        "独立闭环选真机示范的 11、18、15 个固定起点。每秒 30 拍、300 Hz 积分，15 拍变速周期只取零相位。"
        "无扰与 20 mm 连续波成对。首包保持，后续三包线性引导，逐臂限幅 50 mm，限幅样本全部计分。"
        "无扰跟踪是执行相对示范的 30 拍均值。受扰指令误差相对名义指令。恢复残差取最后十拍相对自身无扰执行的位置差。",
        "## 四、实验结果",
        "### 1. 真机示范学习曲线",
        "每行同一任务、同一训练轨数。前四列误差越低越好。末列为继续用真机训练 200 步的配对差和 95% 区间。",
        table("任务|训练轨|R|A|C|E|A−R [95% 区间]",curves),
        "<!-- plots -->",
        "固定 A 的 400 步数改变独立轨数。相邻规模差与首尾差均以较大规模减较小规模。",
        table("任务|12−6|24−12|48−24|48−6",scale),
        "### 2. 固定总训练预算",
        "每个方案同为 400 步。用一半仿真呈现替换真机，目标误差的 95% 配对区间如下。",
        table("任务|训练轨|C−A|E−A",fix),
        "### 3. 固定真机样本呈现量",
        "保留全部 51200 次真机呈现，加入 51200 次仿真呈现。差异同时包含训练步数增加的效果。",
        table("任务|训练轨|C−R|E−R",extra),
        "### 4. 仿真贡献随真机规模的变化",
        "分别用 48 轨的方法差减去 6 轨的方法差。负值说明扩大真机规模后仿真方案的相对优势增加。"
        "区间覆盖零时，尚不能断言两端的效应不同。",
        table("任务|C−A 变化|E−A 变化|C−R 变化|E−R 变化",check_rows),
        "### 5. 独立 MuJoCo 回放",
        "每格均为 mm，按起点和七种子等权。示范跟踪和恢复使用不同参照。受扰指令误差和限幅次数见附表。",
        table("任务|训练轨|R 跟踪|A 跟踪|C 跟踪|E 跟踪|R 恢复|A 恢复|C 恢复|E 恢复",closed),
        "### 6. H-JEPA 与 INTACT 接入",
        "从真实训练和仿真训练各取每任务两条轨迹，共 12 个窗口。只读加载主项目网络定义。"
        f"规划器 {b['parameters']['planner']:,} 个参数，INTACT 核心 {b['parameters']['core']:,} 个，"
        f"适配层 {b['parameters']['adapters']:,} 个。预测张量为 12×2×4×96，动作代理为 12×5×5×14。"
        "输入由物体槽、本体和历史增量构成，保持与匀速延续作为两个候选。使用实测末端增量代理历史动作。"
        f"96 个观测时刻中有 {b['stale']} 个视觉输入超过 10 拍，已按约定遮蔽。",
        "对同一初值替换输入，列出归一化动作张量的最大绝对变化。该量只反映依赖关系。"
        "未使用预训练图像编码器，未优化或执行动作。",
        table("干预|最大绝对变化",effects),
        f"动作损失对高层预测表征的梯度范数为 {b['gradients']['latent']:.7f}，"
        f"总损失对动作头的梯度范数为 {b['gradients']['actor']:.7f}。"
        "未来观测与标签只用于损失，替换后当前动作逐项一致。参数与缓冲区前后摘要相同。",
        "## 五、问题分析",
        "**实测**　A48 相对 A6 的真机目标为"+result_text(data,"A48_A6")+"，"
        "无扰跟踪为"+result_text(data,"tracking_A48_A6")+"，恢复为"+result_text(data,"recovery_A48_A6")+"。"
        "E48 相对 C48 的真机目标为"+result_text(data,"E48_C48")+"。",
        "**推断**　若相对 R 改善但相对 A 没有优势，应优先考虑额外更新的贡献。"
        "若离线收益未传递到闭环，首包保持、反馈限幅、目标方向和起点子集都可能压缩差异。"
        "E 与 C 的区别还包括每批域组成。单一嵌套样本集合无法量化换一组训练轨后的波动。",
        "**证据边界**　学习曲线的固定预算仅适用于本轮小型网络。网络接入只验证前向、损失、反向和递推，"
        "不能据此评价完整模型的训练表现。未进行官方仿真整局与真机执行，不能由目标精度推算任务成功率。",
        "## 六、下一步计划",
        "**待验证假设**　按整轨独立重复抽取训练集后，规模趋势仍可复现。"
        "下一轮优先复核同计算量下仿真与继续真机训练的差异，补充真实动作标签和视觉编码器，再单独冻结完整网络训练预算。",
        "[逐种子、跨域与控制明细](V21_tables.md)　评分账本 SHA-256 为 "+doc["score_sha256"]+"。"
    ])+"\n"


def appendix(doc,training,models):
    check(training["heads"]==252 and training["snapshots"]==84 and training["steps"]==100800,
          "training budget")
    goals,controls,pairs,losses = [],[],[],[]
    for t,title in TASK.items():
        task = doc["tasks"][t]
        for name in SOURCES:
            goals.append([title,name,*(num(task["goals"][k][name]) for k in ("real","sim"))])
            for j,case in enumerate(CASES):
                z = task["sets"][name][case]
                count = z["count"]
                controls.append([title,name,("无扰","受扰")[j],count,*(num(z[k]) for k in
                    ("mean","end","follow","drift","residual","p95_ms")),
                    f'{z["ik"]}/{count*30}',f'{z["caps"]}/{count*3}'])
            if name.startswith("old"):
                continue
            values = [models[t,seed]["models"][name] for seed in doc["seeds"]]
            real = 102400 if name[0]=="A" else 51200
            sim = 51200 if name[0] in "CE" else 0
            check(all(v["samples"]==real+sim and v["parameters"]==8134 and
                      v["episodes"]==dict(real=int(name[1:]),sim=12 if sim else 0)
                      and v["presentations"]==dict(real=real,sim=sim) for v in values),"presentations")
            losses.append([title,name,real,sim," / ".join(f'{v["loss"][-1]:.5f}' for v in values)])
        for prefix,metric in PREFIXES.items():
            for key in (*PAIRS,*INTERACTIONS):
                p = task["paired"][prefix+key]
                pairs.append([title,metric,label(key),interval(p),f'{p["seed_win"]}/7',
                              " / ".join(num(x,True) for x in p["seeds"]),
                              num(p["best"],True)+" / "+num(p["worst"],True)])
    return "\n\n".join([
        "# Sim V2.1｜逐条件与逐种子证据",
        "[返回主报告](V21.md)",
        "## 目标误差",
        "R 和 A 分别为纯真机 200 步中点与 400 步终点，C 和 E 为 400 步的各半混合与仿真后微调。"
        "后缀为独立真机训练轨数。oldA、oldB、oldC、oldE 分别为 V2.0 纯真机、纯仿真、各半混合、"
        "先仿真后真机的 800 步历史复现，仅按旧协议核对。"
        "积木、水果、按钮在真机示范上的分母分别为 72/129/107 轨，仿真为 99/100/132 轨。",
        table("任务|方法|真机示范 mm|仿真示范 mm",goals),
        "## 训练量与损失",
        "每个条件在每个种子上的实际域呈现量。末 100 步平均损失按种子 261270 至 261276 升序排列。"
        "R 是 A 的同次中间快照，不另计更新。",
        table("任务|方法|真机呈现|仿真呈现|末段损失",losses),
        "## 配对差与区间",
        "共 384 组。单位 mm，前者减后者，规模交互为 48 轨差值减 6 轨差值。"
        "负值表示前者误差更小或相对优势增大。闭环分母按任务为 11/18/15 个起点。"
        "逐种子列按同一顺序，单轨极值先平均七个种子。",
        table("任务|量度|对照|均值差 [95% 区间]|改善种子|逐种子差|最小 / 最大单轨差",pairs),
        "## 独立闭环",
        "每格次数等于起点数乘 7。距离和偏移单位 mm。示范、名义指令取 30 拍均值。"
        "末拍为示范末点误差。指令偏移和恢复残差分别取自身无扰对照的末十拍指令和位置差。"
        "回调延时不含物理积分和传输，旧组保留旧计时。限幅样本全部计入。",
        table("任务|方法|工况|次数|示范|末拍|指令|指令偏移|恢复残差|回调 P95 ms|逆解触限/拍|修正触限/次",controls),
        "## 接入诊断",
        "初值和动作张量独立复算一致。以下为 12 个训练窗口的梯度范数，预测表征、关系、子目标、候选评分"
        "使用直接动作损失，其余为总损失。梯度不表示迁移效果。",
        table("路径|梯度范数",[[k,f"{v:.9g}"] for k,v in sorted(training["bridge"]["gradients"].items())])
    ])+"\n"


def frame(tasks,t):
    a = tasks[t]["goals"]["real"]
    values = [a[f"{k}{n}"] for k in COLORS for n in SIZES]
    lo,hi = math.floor(min(values)/5)*5-1,math.ceil(max(values)/5)*5+1
    return a,lo,hi


def figure(tasks,t):
    a,lo,hi = frame(tasks,t)
    title = TASK[t]+" · 一秒目标误差"
    svg = [f'<svg viewBox="0 0 910 365" role="img" aria-label="{title}">']
    for i in range(5):
        y = 64+60*i
        tick = hi-(hi-lo)*i/4
        svg.append(f'<path d="M78 {y}H862" stroke="#c7d8dc"/>'
                   f'<text x="66" y="{y+5}" text-anchor="end">{tick:g}</text>')
    for i,n in enumerate(SIZES):
        svg.append(f'<text x="{108+240*i}" y="335" text-anchor="middle">{n} 轨</text>')
    for j,(key,color) in enumerate(COLORS.items()):
        x = 70+205*j
        svg.append(f'<g id="{t}-{key}"><path d="M{x} 24h25" stroke="{color}" stroke-width="4"/>'
                   f'<text x="{x+34}" y="29">{key} {TITLES[key]}</text>')
        coords = [(108+240*i,64+240*(hi-a[key+str(n)])/(hi-lo)) for i,n in enumerate(SIZES)]
        points = " ".join(f"{x},{y:.7f}" for x,y in coords)
        svg.append(f'<polyline stroke="{color}" fill="none" stroke-width="2.6" points="{points}"/>')
        for n,(x,y) in zip(SIZES,coords):
            svg.append(f'<circle cx="{x}" cy="{y:.7f}" r="5" fill="{color}">'
                       f'<title>{key}{n} · {num(a[key+str(n)])} mm</title></circle>')
        svg.append("</g>")
    return ("<figure><figcaption>"+title+"（mm）</figcaption>"+"".join(svg)+
            "</svg><small>横轴每档训练轨数翻倍。各任务独立纵轴，圆点为七种子均值。精确读数见上表。</small></figure>")


def audit_figures(page,tasks):
    plots = re.findall(r"<svg .*?</svg>", page,re.S)
    check(len(plots)==3,"curve count")
    for t,raw in zip(TASK,plots,strict=True):
        a,lo,hi = frame(tasks,t)
        svg = ET.fromstring(raw)
        check(svg.get("aria-label")==TASK[t]+" · 一秒目标误差","task")
        labels = [v.text for v in svg.findall("text")]
        check([float(x) for x in labels[:5]]==[hi-(hi-lo)*i/4 for i in range(5)]
              and labels[5:]==[str(n)+" 轨" for n in SIZES],"axes")
        for k,g in zip(COLORS,svg.findall("g"),strict=True):
            line = g.find("polyline")
            check(g.get("id")==t+"-"+k and line.get("stroke")==COLORS[k] and
                  g.find("text").text==k+" "+TITLES[k],"legend")
            for j,(c,pt) in enumerate(zip(g.findall("circle"),line.get("points").split(),strict=True)):
                v = a[k+str(SIZES[j])]
                check(c.get("cx")+","+c.get("cy")==pt and int(c.get("cx"))==108+240*j and
                      abs(hi-(float(c.get("cy"))-64)/240*(hi-lo)-v)<1e-6 and
                      c.find("title").text==f"{k}{SIZES[j]} · {num(v)} mm","plotted mean")
            check(len(g.findall("circle"))==4,"missing scale")


def render(main, extra, tasks):
    from markdown_it import MarkdownIt
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    body = parser.render(main.replace("<!-- plots -->", "PLOTS"))
    body = body.replace("<p>PLOTS</p>", "".join(figure(tasks, k) for k in TASK))
    body = body.replace('href="V21_tables.md"', 'href="#extra"')
    body = re.sub(r'<a href="\.\./[^"]+">([^<]+)</a>', r'\1', body)
    other = parser.render(extra).replace('href="V21.md"', 'href="#study"')
    style = """body{background:#f5f6f2;color:#153242;margin:0;font:16px/1.8 system-ui,sans-serif}
nav{position:sticky;top:0;background:#113643;padding:12px;color:white;text-align:center}
nav a{margin:0 16px;color:white}main{max-width:1060px;margin:auto;padding:3vw;background:white}
h1,h2{line-height:1.35}h2{padding-top:26px;color:#075e66;border-top:1px solid #cee1df}
article{scroll-margin-top:80px}a{color:#00706f}table{border-collapse:collapse;min-width:100%;font-size:14px}
td,th{padding:7px;text-align:right;white-space:nowrap}td:first-child{text-align:left}
th{background:#164858;color:white}tr:nth-child(even){background:#eef4f3}
section,figure{overflow:auto;margin:20px 0}figure{background:#f2f7f6;padding:14px}
figcaption{font-weight:bold}svg{width:100%;min-width:680px;font-size:15px;display:block}
td,svg{font-variant-numeric:tabular-nums}code{overflow-wrap:anywhere}"""
    page = ('<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Sim V2.1 · 真机学习曲线与仿真贡献</title><style>'+style+'</style></head>'
            '<body><nav>MANIPARENA · SIM V2.1 <a href="#study">研究结果</a>'
            '<a href="#extra">配对明细</a></nav><main><article id="study">'+body+
            '</article><article id="extra">'+other+'</article></main></body></html>')
    return page.replace("<table>", "<section><table>").replace("</table>", "</table></section>")


def main(work):
    doc = read(work/"science.json")
    read_all = lambda: (read(work/"training.json"),
                        {(t, s): read(work/f"train_{t}_{s}.json") for t in TASK for s in doc["seeds"]})
    md, detail = study(doc, read_all()[0]), appendix(doc, *read_all())
    page = render(md, detail, doc["tasks"])
    folder = work/"publish/reports/v2.1"
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder/"V21.md", folder/"V21_tables.md", work/"V21.html", work/"checks.json"]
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
    print(json.dumps(dict(cells=cells, figures=len(TASK), tables=final.count("<table>"),
                          hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
