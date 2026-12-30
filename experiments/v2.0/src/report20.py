"""V2.0 paired estimates, tables and checked SVG graphics."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"v1.1/src"))
from report11 import TASK, audit_tables, check, interval, num, read, result_text, table


SOURCE = dict(d="历史原 D", visual="历史视觉 V", A="A 纯真机", B="B 纯仿真", C="C 各半",
              D="D 真机八成", E="E 仿真后真机", F="F 真机后恢复", A_state="A 本体",
              A_grid="A 网格", E_state="E 本体")
CTRL = dict(d_linear="原 D 线性",d_kine="原 D 运动学",d_adaptive="原 D 自适应",d_fixed="原 D 固定增益")
CTRL.update({k+"_linear":v for k,v in list(SOURCE.items())[2:]})
PERIODS = (15,)
CASE = {f"p{p}_{a}{s}":f"{p} 拍 {a}° {d}" for p in PERIODS for a in (0,120,240)
        for s,d in (("","无扰"),("_wave","连续波"))}
CLEAN = tuple(CASE)[::2]
PULSES = tuple(CASE)[1::2]
COUNTS = dict(blocks=(72,99,11),fruit=(129,100,18),buttons=(107,132,15))
DOMAINS = dict(real="真机示范", sim="仿真示范")
GOAL = {"B_A":("B","A"),"C_A":("C","A"),"D_A":("D","A"),"E_A":("E","A"),"F_A":("F","A"),"A_state":("A","A_state"),"A_grid":("A","A_grid"),"E_state":("E","E_state"),"E_C":("E","C"),"A_old":("A","d")}
PAIRS = {}
for prefix, label in (("", "真机示范"), ("sim_", "仿真示范")):
    for key,(a,b) in GOAL.items():
        PAIRS[prefix+key] = label+" · "+SOURCE[a]+"−"+SOURCE[b]
for name,i,j in (("B_A",5,4),("C_A",6,4),("D_A",7,4),("E_A",8,4),("F_A",9,4),("A_state",4,10),("A_grid",4,11),("E_state",8,12),("E_C",8,6),("d_fixed",3,0),("d_adaptive",2,0),("d_kine",1,0),("adaptive_fixed",2,3)):
    for metric,label in (("tracking","无扰示范"),("recovery","恢复"),("drift","指令偏移"),("follow","受扰指令")):
        PAIRS[metric+"_"+name] = label+" · "+list(CTRL.values())[i]+"−"+list(CTRL.values())[j]
PRIMARY = {k:PAIRS[k] for k in ("B_A","C_A","D_A","E_A","F_A","tracking_B_A","tracking_C_A","tracking_D_A","tracking_E_A","tracking_F_A","recovery_F_A","A_state","A_grid")}
NETWORKS = {k:(SOURCE[k],800,8134) for k in "ABCDEF"}


def contrast(v, k):
    return v["paired"][k]


def avg(sets, key, cases):
    return sum(sets[c][key] for c in cases)/len(cases)


def study(doc, training):
    data = doc["tasks"]
    check(set(data)==set(TASK) and set(doc["decisions"])==set(PRIMARY), "coverage")
    for key in PRIMARY:
        check(doc["decisions"][key]==all(data[t]["paired"][key]["ci"][1]<0 for t in TASK),
              "claim differs from intervals")
    def metric(t,k,field,cases):
        return num(avg(data[t]["sets"][k],field,cases))
    def measure(items):
        return [[label,CTRL[k],metric(t,k,"mean",CLEAN),metric(t,k,"follow",PULSES),
                 metric(t,k,"drift",PULSES),metric(t,k,"residual",PULSES)]
                for t,label in TASK.items() for k in items]
    signs = []
    for t,label in TASK.items():
        for k in "BCDEF":
            r = data[t]["paired"]
            signs.append([label,k,*(interval(r[p+k+"_A"]) for p in ("","tracking_","recovery_"))])
    gestures = []
    for t,label in TASK.items():
        a = data[t]
        check(set(a["goals"]["real"])==set(SOURCE) and set(a["paired"])==set(PAIRS)
              and (a["real_n"],a["sim_n"],a["loop_n"])==COUNTS[t],"sample counts")
        for dom,title in DOMAINS.items():
            gestures.append([label,title,*(num(a["goals"][dom][k]) for k in SOURCE)])
    rates = []
    for dom,title in DOMAINS.items():
        for condition,legend in (("original","原图"),("light","亮度七成"),("gray","灰度")):
            p = training["appearance"][dom][condition]
            check(p["fruit_n"]==31 and 0<=p["fruit_tracks"]<=p["fruit_hits"]<=31,"fruit annotation")
            rates.append([title,legend,p["fruit_hits"],p["fruit_tracks"],p["background_hits"],
                          p["fruit_lost"],p["fruit_gained"],p["empty"]])
    sims = (0,204800,102400,40960,102400,40960)
    samples = [[SOURCE[k],12 if j!=204800 else 0,12 if j else 0,204800-j,j]
               for k,j in zip("ABCDEF",sims)]
    hypotheses = [[label,"支持" if doc["decisions"][key] else "未获支持",result_text(data,key)]
                  for key,label in PRIMARY.items()]
    def summary(p):
        return "。".join(k+" 对 A "+result_text(data,p+k+"_A") for k in "BCDEF")+"。"
    a = "、".join(TASK[t]+" "+num(data[t]["goals"]["real"]["A"]) for t in TASK)
    shift = "、".join(label+" "+num(sum(training["tasks"][t]["shift"])/7) for t,label in TASK.items())
    supported = [v for k,v in PRIMARY.items() if doc["decisions"][k]]
    header = "任务|目标与控制|无扰跟踪|受扰指令误差|指令偏移|恢复残差"
    return "\n\n".join([
        "# Sim V2.0｜用纯真机训练检验仿真数据的贡献",
        "## 摘要",
        "纯真机 A 组每任务取 12 条整轨，从随机初值预测一秒后的双臂位置。真机训练区内互斥示范的目标误差为 "+a+" mm。"
        "固定训练步数后，"+summary(""),
        "独立 MuJoCo 只测一秒局部响应。无扰跟踪结果为 "+summary("tracking_")+
        "保留全部退化结果。下轮优先分开检验训练数据用量和控制限幅。",
        "## 一、实验目的",
        "在同一预算下，用仿真样本替代真机样本，逐任务检验目标精度、无扰跟踪和扰动恢复。"
        "对同一权重切换视觉输入，另在固定历史目标下比较四种控制器。"
        "为 H-JEPA 与 INTACT 预留状态和动作接口。本次使用小型预测网络，没有运行完整网络。",
        "## 二、整体结论",
        "**实测**　"+(f"13 项预设检验中，跨三任务达到标准的有 {len(supported)} 项，分别为 "+"、".join(supported)+"。"
                      if supported else "13 项预设检验均未同时满足三个任务的改善标准。")+
        "下表按配对差的 95% 区间分类。区间覆盖零代表证据不足。未作多重性校正。",
        table("主检验，前者减后者|跨任务结论|逐任务证据",hypotheses),
        "## 三、实验方法",
        "沿用[冻结协议](../../experiments/v2.0/PROTOCOL.md)。原 45 条验证和 45 条盲测均封存。"
        "只在原训练分区划分拟合和内部复核，核查整轨、视频哈希和起点。复核轨在历史版本使用过，无法核对根布局。"
        "按积木、水果、按钮顺序，真机示范 72/129/107 轨，仿真示范 99/100/132 轨，每轨一个起点。"
        "独立 MuJoCo 从真机示范中等距嵌套选 11/18/15 个起点。",
        "下表为每任务、每种子的实测训练用量。各组从随机初值独立训练，固定物理尺度，无预训练或跨域统计。"
        "每域每条训练轨取 64 个窗口。C、D 交错混合。E 先仿真 400 步再真机 400 步，F 先真机 640 步再仿真恢复 160 步。"
        "D 组指八成真机的混合训练。历史原 D 是另一项独立基准。",
        table("组别|独立真机轨|独立仿真轨|真机呈现|仿真呈现",samples),
        "输入 247 维，经 32 维 SiLU 隐层预测一秒位移，逐臂上限 400 mm。七个配对种子，每模型 800 步、批量 256，"
        "共 126 个模型、100800 步。训练时等概率抽取本体、8×6 网格和物体候选三种视图。"
        "各组主评估固定用物体视图，另对 A、E 做同权重输入干预。标签仅用于训练或评分。",
        "借鉴 [Best of Sim and Real](https://arxiv.org/html/2509.25747v1) 的模块分离方法，"
        "参考 [InSpatio-R2S2R](https://arxiv.org/html/2612.21930v1) 核查几何和外观。"
        "前视为 1280×720，按[既有标定检查](../../v03/reports/Sim_V0.3.md)沿用双臂规范坐标、米、弧度与记录夹爪量。"
        "20 Hz 下仿真关节取前一行，真机取当前行。52 维本体覆盖双臂末端、关节和历史差分。"
        "物体槽按三帧色块关联，最多 12 个，含归一化宽高与质心、颜色、两段图像速度、可见性和连续性。"
        "未匹配速度置零并标无效，连续性不代表概率。真机相机外参与工具中心缺少独立真值，三维物爪关系标无效。",
        "新组一律中性首包，后续三包按剩余间距线性引导，单臂每次限 50 mm。历史原 D 保留原首包及四控制器。"
        "驱动周期 15 拍，三相位各跑无扰和 20 mm 连续波。每段一秒、30 拍、300 Hz 积分。"
        "以每拍双臂较大欧氏距离计，先在轨内平均三相位，再按整轨和种子配对重抽 4000 次。",
        "## 四、实验结果",
        "### 1. 水果候选的可用性",
        "每域 32 组三帧中按既有标注评测 31 对水果与背景点。连续命中要求当帧命中框能回连前两帧。"
        "丢失和新增相对原图逐点计算。点落入框不证明识别了正确物体。",
        table("示范域|条件|水果命中|连续命中|背景命中|水果丢失|水果新增|无候选",rates),
        "### 2. 示范目标预测",
        "单位 mm，越低越好。每行按该域全体复核轨和七种子等权。前两列为不同训练范围的历史读数。",
        table("任务|示范域|"+"|".join(SOURCE.values()),gestures),
        "### 3. 替换真机样本后的配对变化",
        "前者减 A，单位 mm，方括号内为 95% 配对区间。目标来自真机示范。后两列来自独立 MuJoCo。"
        "无扰跟踪比较执行与示范。恢复残差比较受扰轨与同起点同相位的自身无扰轨，取末十拍均值。",
        table("任务|对 A|一秒目标|无扰跟踪|恢复残差",signs),
        "<!-- plots -->",
        "### 4. 固定控制器切换感知与数据",
        "以下两表均为 mm。受扰指令误差按 30 拍比较执行位置与名义指令。指令偏移为受扰相对无扰的末十拍名义指令差。"
        "全部限幅样本纳入统计。",
        table(header,measure(list(CTRL)[4:])),
        "### 5. 固定原 D 切换控制器",
        "复核 7392 条历史分支。与上表的首包和底层提案不同，仅在本表内比较控制贡献。",
        table(header,measure(list(CTRL)[:4])),
        "## 五、问题分析",
        "**实测**　同等两域呈现量下，E 相对 C 的真机示范目标为"+result_text(data,"E_C")+"。"
        "仅改变 A 的输入，物体相对本体为"+result_text(data,"A_state")+"，相对网格为"+result_text(data,"A_grid")+"。"
        "固定原 D 时，自适应相对固定增益的恢复为"+result_text(data,"recovery_adaptive_fixed")+"。",
        "**推断**　少量真机整轨仍可能过拟合。A 与 C 至 F 使用相同的独立真机轨数，呈现次数不同。"
        "这些比较估计固定总预算下的替代效果，无法量化保持 A 的真机呈现次数再追加仿真的净收益。"
        "灰度消除色度信号是检测规则的直接结果，不能据此推断语义理解。",
        "**证据边界**　F 用关节扰动、正运动学和原示范终点合成偏轨恢复，双臂较大位移均值为 "+shift+" mm。"
        "图像未重渲染，训练偏轨和闭环持续波不同。未观测抓取失败。D 与 F 同时改变采样顺序和扰动。"
        "离线 49203 条和独立无接触闭环 24024 条均不能换算为任务成功率。官方仿真整局与真机执行均未开展。",
        "## 六、下一步计划",
        "**待验证假设**　增加独立真机轨数或使用三维物体与夹爪关系，可能改变仿真替代效果。"
        "优先补充同真机呈现量对照、同顺序无扰 F 对照和独立标定。接入完整网络前检查时钟、遮挡与动作边界。",
        "[配对、训练与干预明细](V20_tables.md)　评分清单 SHA-256 为 "+doc["score_sha256"]+"。"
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
            sim = dict(A=0,B=204800,C=102400,D=40960,E=102400,F=40960)[k]
            check(all(v["presentations"]==dict(real=204800-sim,sim=sim)
                      and v["episodes"]==dict(real=12 if sim!=204800 else 0,sim=12 if sim else 0)
                      and v["samples"]==sum(v["views"])==204800 for v in vals),"training exposure")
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
              for r in doc["tasks"][t]["sets"]["d_fixed"].values()), "fixed gain deployment")
        constants.append([label,num(sum(fixed)/7)," / ".join(num(x) for x in fixed)])
    return "\n\n".join([
        "# Sim V2.0｜配对统计、分相位读数与训练记录",
        "## 预算与训练",
        "种子按 261270–261276 排列。末段损失为最后 100 步的均值。分阶段模型末段的数据来源不同。"
        "下表仅计从头训练的预测网络。",
        table("任务|网络|参数量|步数|逐种子末段损失",losses),
        table("任务|固定增益均值|逐种子固定增益",constants),
        "## 配对差",
        "目标和控制误差单位 mm。积木、水果、按钮的仿真、真机示范及闭环分母依次为 "
        "99/72/11、100/129/18、132/107/15 轨，各七种子。负差表示前者更低，极值取逐轨七种子平均差。"
        "各闭环差值按三个相位等权。",
        table("任务|对照|配对差 [95% 区间]|改善种子|逐种子差|最小 / 最大单轨差",pairs),
        "## 闭环逐组读数",
        "误差与偏移单位 mm。示范均值与名义指令误差按 30 拍统计。末拍相对示范，"
        "第 8 拍位置偏移、末十拍指令偏移与恢复残差相对同周期同相位的自身无扰执行。"
        "增益为三次更新的门值均值，线性和运动学增强头分别记为 0、1。"
        "每组次数为对应闭环轨迹数乘七种子，原 D 的四组保留历史首包，其余组使用中性首包。",
        table("任务|控制|工况|次数|示范均值|示范末拍|名义指令|第 8 拍偏移|指令偏移|恢复残差|增益",trials),
        "## 回调与干预",
        "复用分支保留历史计时，新增分支记录本轮计时。每次执行四次策略回调，不计物理积分和传输。"
        "逆解和修正分别按 30 拍与三次更新计。",
        table("任务|控制|工况|回调 P95，ms|逆解触限/拍|修正达限/更新",timed),
        "[返回主报告](V20.md)"
    ])+"\n"


def bounds(tasks, k):
    cap = max(abs(v) for t in TASK for v in (*contrast(tasks[t],k)["ci"],contrast(tasks[t],k)["diff"]))
    scale = 10
    return max(1/scale, math.ceil(cap*scale)/scale)


def figure(tasks, k):
    cap = bounds(tasks, k)
    title = PRIMARY[k]
    svg = [f'<svg viewBox="0 0 940 213" role="img" aria-label="{title}">',
           '<path d="M125 43H635 M380 36V200" stroke="#647786"/>']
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
    body = body.replace('href="V20_tables.md"', 'href="#extra"')
    body = re.sub(r'<a href="\.\./[^"]+">([^<]+)</a>', r'\1', body)
    other = parser.render(extra).replace('href="V20.md"', 'href="#study"')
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
            '<title>Sim V2.0 · 纯真机基线与仿真贡献</title><style>'+style+'</style></head>'
            '<body><nav>MANIPARENA · SIM V2.0 <a href="#study">研究结果</a>'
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
    folder = work/"publish/reports/v2.0"
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder/"V20.md", folder/"V20_tables.md", work/"V20.html", work/"checks.json"]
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
