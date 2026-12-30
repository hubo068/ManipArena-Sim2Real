"""Render V1.1 aggregate Markdown, appendices and a portable illustrated page."""
import hashlib
import html
import json
import math
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

TASK = dict(blocks="积木", fruit="水果", buttons="按钮")
SOURCE = dict(d="原 D", state="去图", vision="视觉")
CTRL = dict(linear_goal="线性引导", guided="学习型纠偏")
CASE = dict(clean="无扰", pulse="受扰")
PRIMARY = dict(visual="目标估计", tracking="无扰跟踪", recovery="受扰恢复")
CONTRAST = {}
for domain, label in (("", "真机示范"), ("sim_", "仿真示范")):
    for key, diff in (("visual", "视觉−去图"), ("visual_d", "视觉−D"), ("state_d", "去图−D")):
        CONTRAST[domain+key] = f"{label}目标 · {diff}"
for key, field in (("tracking", "无扰跟踪"), ("pulse", "受扰跟踪"), ("recovery", "恢复残差")):
    for name in SOURCE:
        CONTRAST[key+("" if name == "vision" else "_"+name)] = field+" · "+SOURCE[name]+"下学习−线性"
    for m in CTRL:
        CONTRAST[key+"_gain_"+m] = field+" · "+CTRL[m]+"下视觉−去图"
CONTRAST.update(interaction="跟踪交互", interaction_recovery="恢复交互")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def num(x, delta=False):
    check(math.isfinite(x), "nonfinite report value")
    return format(x, "+.3f" if delta else ".3f")


def interval(d):
    lo, hi = d["ci"]
    check(lo <= hi and abs(d["diff"]-sum(d["seeds"])/7) < 1e-7, "invalid contrast")
    return f'{num(d["diff"], True)} [{num(lo, True)}, {num(hi, True)}]'


def table(header, rows):
    names = header.split("|")
    out = [names, ["---"]*len(names)]
    for row in rows:
        check(len(row) == len(names), "table width")
        out.append([str(x) for x in row])
    return "\n".join("|"+"|".join(row)+"|" for row in out)


def result_text(tasks, name):
    groups = {"改善": [], "退化": [], "区间覆盖零": []}
    for t, label in TASK.items():
        lo, hi = tasks[t]["paired"][name]["ci"]
        groups["改善" if hi < 0 else "退化" if lo > 0 else "区间覆盖零"].append(label)
    return "，".join("、".join(names)+state for state, names in groups.items() if names)


def matrix(tasks, case):
    fields = ("mean", "end", "follow", "p95") if case == "clean" else (
        "mean", "follow", "arrival", "residual")
    header = ("相对示范均值|末拍|相对指令|轨迹 P95" if case == "clean" else
              "相对示范均值|相对指令|第 8 拍偏移|末十拍残差")
    rows = []
    for t, task in TASK.items():
        for s in SOURCE:
            for c in CTRL:
                d = tasks[t]["sets"][s][c][case]
                check(d["count"] == 7*tasks[t]["real_n"], "branch count")
                rows.append([task, SOURCE[s], CTRL[c], d["count"], *(num(d[k]) for k in fields)])
    return table("任务|目标|控制|次数|"+header, rows)


def study(doc):
    tasks = doc["tasks"]
    selected = {}
    decisions = doc["decisions"]
    for k in PRIMARY:
        selected[k] = [tasks[t]["paired"][k] for t in TASK]
        check(all(d["ci"][1] < 0 for d in selected[k]) == decisions[k], k+" verdict")
    verdict = {k: "支持" if decisions[k] else "未获支持" for k in PRIMARY}
    outcome = ("三任务上学习型纠偏均超过线性引导。" if decisions["tracking"] else
               "学习型纠偏未达到跨三任务超过线性引导的预设标准。")
    directions = "、".join(f'{TASK[t]} {num(tasks[t]["paired"]["tracking"]["diff"], True)}'
                          for t in TASK)
    goal_rows, decision_rows, interaction, layers, examples = [], [], [], [], []
    for i, (t, label) in enumerate(TASK.items()):
        a = tasks[t]
        p = a["paired"]
        for dom, tag, key in (("sim", "仿真示范", "sim_visual"), ("real", "真机示范", "visual")):
            goal_rows.append([label, tag, a[dom+"_n"], *(num(a["goals"][dom][s]) for s in SOURCE),
                              interval(p[key])])
        for k in PRIMARY:
            r = selected[k][i]
            check(r["better"]+r["equal"]+r["worse"] == a["real_n"], "paired episodes")
            decision_rows.append([label, PRIMARY[k], interval(r), f'{r["seed_win"]}/7',
                                  f'{r["better"]}/{r["equal"]}/{r["worse"]}'])
        for k, title in (("tracking", "跟踪"), ("recovery", "恢复")):
            interaction.append([label, title, interval(p[k+"_gain_linear_goal"]),
                                interval(p[k+"_gain_guided"]),
                                interval(p["interaction" if k == "tracking" else "interaction_recovery"])])
        q = a["strata"]
        layers.append([label, num(q["median"]), f'{q["low_n"]}/{a["real_n"]}',
                       *(num(q[k+"_"+g], True) for k in ("tracking", "recovery")
                         for g in ("low", "high")), num(p["tracking"]["worst"], True)])
        e = a["example"]
        for s in SOURCE:
            examples.append([label, SOURCE[s], num(e["goals"][s]),
                             *(num(e["sets"][s][c][f]) for f in ("clean", "residual") for c in CTRL)])
    text = [
        "# Sim V1.1｜视觉目标估计与闭环轨迹纠偏",
        "积木颜色匹配、水果入篮、顺序按钮　｜　A10 CPU　｜　单帧目标估计与独立 MuJoCo",
        "## 摘要",
        "**主要结论**　"+outcome+"固定视觉目标，学习减线性的一秒跟踪误差差值为"+directions+" mm。",
        "**证据**　真机示范的一秒视觉目标估计假设"+verdict["visual"]+"，受扰恢复假设"
        +verdict["recovery"]+"。两者独立判定。42 个等预算目标网络，30,667 项评分，未按成绩筛选种子。",
        "**边界**　真实示范提供观测与评分参考。控制只在一秒无接触仿真中进行。"
        "尚未评测完整操作或真实设备。下一轮先检查视觉目标及纠偏器的输入分布。",
        "[配对统计及资源附表](V11_tables.md) · [冻结协议](../../experiments/v1.1/PROTOCOL.md)"
        " · [执行代码](../../experiments/v1.1/src/control11.py)",
        "## 一、实验目的",
        "[Sim V1.0](../v1.0/V10.md) 的自预测目标未能稳定改善示范跟踪。"
        "本轮把两个问题分开。在相同预算和本体输入下，增加启动时的前视图能否减小一秒目标误差？"
        "给两种控制器完全相同的视觉目标，学习型纠偏能否降低跟踪误差和末十拍恢复残差？",
        "## 二、整体结论",
        "按未舍入的配对区间判定。三项任务的 95% 区间上界都小于零才支持该假设。"
        "表中改善指区间在零以下，退化指区间在零以上。",
        table("问题|差值方向|跨任务判定|实测分任务方向",
              [[PRIMARY[k], "视觉−去图" if k == "visual" else "学习−线性", verdict[k],
                result_text(tasks, k)] for k in PRIMARY]),
        "## 三、实验方法",
        "### 1. 数据与训练预算",
        "继承整轨划分和 V1.0 主起点。三任务各取 96 条仿真拟合轨迹，每轨取 64 个固定分段中点，"
        "合计 288 轨、18,432 个训练起点。离线复核用 331 条仿真留出轨迹及 308 条真机训练范围轨迹。"
        "每条复核轨迹只取一个起点。原 45 条验证和 45 条盲测保持封存。没有独立根布局标识。",
        "前视相机只取起点当前帧。缓存起点在轨内的行号加 2 得到源帧号。"
        "图像缩到 64 × 48，按 8 × 6 格提取三通道均值和亮度标准差。"
        "逐图消除通道空间均值，用仿真拟合样本做列标准化并截到 ±3。"
        "目标指双臂一秒后的六维末端位置，不含物体真值、姿态或夹爪。",
        "冻结 D 模型。网络输入含 52 个本体特征槽、6 个 D 位移值和 192 个图像槽。"
        "去图网络将图像槽清零后独立重训。两组使用相同初始化、样本和批次顺序，"
        "网络结构为 250 → 64 → 64 → 6，两个 SiLU 隐层，输出对 D 的位置修正。"
        "训练尺度 0.10 m，每臂目标最多平移 50 mm。每任务七个种子 261270–261276，"
        "AdamW、学习率 0.001、权重衰减 0.0001、Smooth L1，2,400 步 × 256。"
        "总计 100,800 步，只用最终权重。",
        "### 2. 解耦方法与时间轴",
        "两种目标分别交给冻结线性引导和 V1.0 学习型纠偏头。首包沿用 D，"
        "三次后续更新均使用该分支相同的绝对目标，按执行反馈修正五步位置。"
        "线性引导按剩余包数均分目标位移，学习头使用训练好的残差网络。"
        "低层不再训练。两组共用插值、伺服、限幅和初始状态，未使用在线选择器。",
        "20 Hz 观测、30 Hz 控制、300 Hz 积分，双臂在第 5–8 拍受到沿世界 y 轴相反的 20 mm 指令扰动。"
        "每条轨迹与每个种子运行 2 目标 × 2 控制 × 2 工况，共 17,248 个独立分支。"
        "另有 13,419 项离线目标估计评分。原 D 目标对照读取 V1.0 记录，每任务每种子首轨四个分支"
        "重新执行，共 84 次。预实验另用 4 个历史分支。上述核验不追加到评分分母。",
        "### 3. 计分和判据",
        "每拍取两臂三维位置欧氏误差的较大值，单位 mm。轨迹和种子等权。"
        "用种子 261281 分别重抽整轨与训练种子 4,000 次，所有配对共享抽样，给出 95% 百分位区间。"
        "各列先用原始精度计算再舍入。负差有利于前者。补充分析未校正多重比较。",
        "## 四、实验结果",
        "### 1. 主假设",
        "每任务均使用真机训练范围复核轨迹与 7 个种子的完整配对。轨迹好、平、差按七种子平均差的符号统计。"
        "第一项为离线估计。后二项在固定视觉目标的独立 MuJoCo 中测量。单位 mm。",
        table("任务|指标|配对差 [95% 区间]|改善种子|轨迹好/平/差", decision_rows),
        "<!-- plots -->",
        "### 2. 离线示范目标估计",
        "各格为目标位置与一秒示范末点的距离。每轨七个种子，单位 mm。原 D 是冻结状态预测器。",
        table("任务|数据|整轨|原 D|去图|视觉|视觉−去图 [95% 区间]", goal_rows),
        "### 3. 无扰动局部闭环",
        "均值取一秒 30 拍，末拍指第 30 拍相对示范误差。相对指令指执行与本方法名义指令的距离。"
        "轨迹 P95 先按轨迹平均 7 个种子与 30 拍的示范误差，再跨轨取分位数。单位 mm。原 D 来自历史记录。",
        matrix(tasks, "clean"),
        "### 4. 扰动后局部闭环",
        "前两项均值各用 30 拍。第 8 拍偏移与末十拍残差均以本方法无扰动分支为参考。"
        "残差更小只表明更接近自身原轨迹。单位 mm，分母与无扰动组相同。",
        matrix(tasks, "pulse"),
        "### 5. 目标与控制的交互",
        "固定各控制器，计算视觉减去图。最后一列取学习组该差减线性组该差。"
        "负交互代表图像信息在学习组的相对效应更有利。单位 mm，任务与种子同上。",
        table("任务|指标|在线性下的差|在学习下的差|交互 [95% 区间]", interaction),
        "### 6. 同起点示例与策略选择",
        "按冻结顺序取每任务首轨和首种子。每个执行格对应一次实测，单位 mm。"
        "同一行的控制器接收相同目标。原 D 为首轨重放已核对的历史对照。"
        "所有方法均按计划执行，无事后挑优，也无自主候选选择次数。",
        table("任务|目标|目标偏差|线性跟踪|学习跟踪|线性恢复|学习恢复", examples),
        "## 五、问题分析",
        "**实测分层。** 按每条轨迹七种子平均的视觉目标误差，以任务内中位数划分，低组含边界。"
        "跟踪与恢复均为固定视觉目标下学习减线性。末列为跟踪单轨最大差。单位 mm。"
        "该分层使用评分真值，只作事后诊断，未进入控制。",
        table("任务|中位数|低组/总数|低组跟踪|高组跟踪|低组恢复|高组恢复|最差单轨", layers),
        "**实测对照。** 视觉相对原 D 的目标误差在仿真侧为"+result_text(tasks, "sim_visual_d")+
        "，在真机示范侧为"+result_text(tasks, "visual_d")+"。同一视觉目标下，"
        "受扰时学习减线性的整秒示范误差为"+result_text(tasks, "pulse")+"。",
        "**推断。** 同一目标下的控制对照能够隔离两种冻结纠偏算法的差异。"
        "目标与控制的交互仍可能受到运动难度、目标偏差和执行阶段影响，分层本身不能给出因果结论。",
        "**待验证假设。** 单幅低分辨率特征可能不足以识别接触和任务顺序。"
        "学习型纠偏头训练时接收 D 目标，输入新的估计目标后还可能遇到分布变化。"
        "本轮没有以新目标重训低层，也没有接触、完整抓放、官方仿真整局或真机执行证据。",
        "## 六、下一步计划",
        "保留线性引导和原 D 参照。先在冻结低层上检验多帧或物体级视觉估计，再固定目标"
        "比较匹配目标分布训练的纠偏头。继续独立报告尾部、恢复和绝对误差，另行评价有接触的完整回合。",
        "复核范围为独立项目的低优先级 CPU 运行。统计输入 SHA-256 为 `"+doc["score_sha256"]+"`。",
    ]
    return "\n\n".join(text)+"\n"


def appendix(doc, training, models):
    tasks = doc["tasks"]
    losses, overhead, pairs = [], [], []
    for t, task in TASK.items():
        d = tasks[t]
        ms = num(training["tasks"][t]["goal_head_p95_ms"])
        for s in ("state", "vision"):
            vals = [models[t, i]["models"][s] for i in doc["seeds"]]
            check(all(v["steps"] == 2400 and len(v["loss"]) == 6 for v in vals), "fit budget")
            losses.append([task, SOURCE[s], vals[0]["parameters"],
                           " / ".join(f'{v["loss"][-1]:.5f}' for v in vals),
                           ms if s == "vision" else "未测"])
        for s in SOURCE:
            for c in CTRL:
                for k in CASE:
                    z = d["sets"][s][c][k]
                    n = z["count"]
                    overhead.append([task, SOURCE[s], CTRL[c], CASE[k], num(z["p95_ms"]),
                                     f'{z["ik"]}/{n*30}', f'{z["caps"]}/{n*3}'])
        for key, title in CONTRAST.items():
            z = d["paired"][key]
            pairs.append([task, title, interval(z), f'{z["seed_win"]}/7',
                          " / ".join(num(v, True) for v in z["seeds"]),
                          f'{num(z["best"], True)} / {num(z["worst"], True)}'])
    return "\n\n".join([
        "# Sim V1.1｜训练、配对差与控制记录",
        "## 训练与独立目标推理",
        "七个种子依次为 261270–261276。每模型最后 400 步平均损失，无量纲。"
        "视觉目标头 P95 为从预制矩阵推理及修正目标的耗时，不含相机、解码、预处理、D 与控制。",
        table("任务|目标|参数量|末段损失，逐种子|视觉目标头 P95，ms", losses),
        "## 配对方向与尾部",
        "目标估计只比较一秒末点。跟踪为相对示范整秒均值，恢复为末十拍相对自身无扰动分支的残差。"
        "交互为学习控制的视觉减去图差值再减线性控制的相应差值。负值有利于前者。"
        "仿真示范分母依次为 99、100、132 轨，真机示范为 72、129、107 轨。每轨七种子。"
        "单位 mm，极值按单轨七种子平均差。",
        table("任务|对照|差 [95% 区间]|改善种子|逐种子差|最佳 / 最差单轨", pairs),
        "## 控制回调和干预",
        "P95 按每次执行四次策略回调的全部样本计。逆运动学触限按 30 拍，修正限幅按后续 3 次更新计。"
        "该时间不含视频处理、目标头、物理积分或传输。原 D 耗时取历史记录，不作同机实时速度优劣判断。",
        table("任务|目标|控制|工况|回调 P95，ms|逆解触限/拍|修正达限/更新", overhead),
        "[返回主报告](V11.md)"
    ])+"\n"


def bounds(tasks, k):
    cap = max(abs(v) for t in TASK for v in tasks[t]["paired"][k]["ci"])
    return max(.01, math.ceil(cap*10)/10)


def figure(tasks, k):
    cap = bounds(tasks, k)
    title = PRIMARY[k]+(" · 视觉减去图" if k == "visual" else " · 学习减线性")
    svg = [f'<svg viewBox="0 0 940 213" role="img" aria-label="{title}">',
           '<path d="M125 43H635 M380 36V190" stroke="#647786"/>']
    for i in range(-2, 3):
        x = 380+127.5*i
        svg.append(f'<text x="{x}" y="27" text-anchor="middle">{cap*i/2:g}</text>')
    for i, (t, name) in enumerate(TASK.items()):
        d = tasks[t]["paired"][k]
        lo, hi, mid = (380+v/cap*255 for v in (*d["ci"], d["diff"]))
        y = 72+i*48
        svg.append(f'<g id="{k}-{t}"><text x="18" y="{y+5}">{name}</text>'
                   f'<line x1="{lo:.5f}" x2="{hi:.5f}" y1="{y}" y2="{y}" stroke="#157b75" stroke-width="4"/>'
                   f'<circle cx="{mid:.5f}" cy="{y}" r="6" fill="#103c54"/>'
                   f'<text x="656" y="{y+5}">{interval(d)}</text></g>')
    return ('<figure><figcaption>'+title+'</figcaption>'+"".join(svg)+
            '</svg><small>单位 mm。圆点为均值差，线段为配对 95% 区间，各图横轴范围独立。</small></figure>')


def render(main, extra, tasks):
    from markdown_it import MarkdownIt
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    body = parser.render(main.replace("<!-- plots -->", "PLOTS"))
    body = body.replace("<p>PLOTS</p>", "".join(figure(tasks, k) for k in PRIMARY))
    body = body.replace('href="V11_tables.md"', 'href="#extra"')
    body = re.sub(r'<a href="\.\./[^"]+">([^<]+)</a>', r'\1', body)
    other = parser.render(extra).replace('href="V11.md"', 'href="#study"')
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
            '<title>Sim V1.1 · 视觉目标与闭环纠偏</title><style>'+style+'</style></head>'
            '<body><nav>MANIPARENA · SIM V1.1 <a href="#study">研究结果</a>'
            '<a href="#extra">配对明细</a></nav><main><article id="study">'+body+
            '</article><article id="extra">'+other+'</article></main></body></html>')
    return page.replace("<table>", "<section><table>").replace("</table>", "</table></section>")


def audit_figures(page, tasks):
    plots = re.findall(r"<svg .*?</svg>", page, re.S)
    check(len(plots) == len(PRIMARY), "figure count")
    for k, raw in zip(PRIMARY, plots):
        groups = ET.fromstring(raw).findall("g")
        check(len(groups) == 3, "task count")
        for t, g in zip(TASK, groups):
            d = tasks[t]["paired"][k]
            line = g.find("line")
            points = (line.get("x1"), line.get("x2"), g.find("circle").get("cx"))
            check(g.get("id") == k+"-"+t and g.findall("text")[0].text == TASK[t]
                  and g.findall("text")[1].text == interval(d), "plot label")
            for x, v in zip(points, (*d["ci"], d["diff"])):
                check(abs((float(x)-380)/255*bounds(tasks, k) - v) < 1.e-6, "plot geometry")


def audit_tables(page, sources):
    expected = [s.strip() for src in sources for line in src.splitlines()
                if line.startswith("|") and not line.startswith("|---") for s in line[1:-1].split("|")]
    cells = [html.unescape(v).strip() for v in re.findall(r"<t[hd]>(.*?)</t[hd]>", page, re.S)]
    check(len(expected) > 0 and cells == expected, "table cell mismatch")
    return len(cells)


def main(work):
    doc = read(work/"science.json")
    check(doc["seeds"] == list(range(261270, 261277)), "seeds")
    check(doc["bootstrap"] == 4000 and doc["bootstrap_seed"] == 261281, "paired bootstrap")
    read_all = lambda: (read(work/"training.json"),
                        {(t, s): read(work/f"train_{t}_{s}.json") for t in TASK for s in doc["seeds"]})
    md, detail = study(doc), appendix(doc, *read_all())
    page = render(md, detail, doc["tasks"])
    folder = work/"publish/reports/v1.1"
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder/"V11.md", folder/"V11_tables.md", work/"V11.html", work/"checks.json"]
    for p, data in zip(files, (md.encode(), detail.encode(), page.encode(), (work/"cohort.json").read_bytes())):
        check(p.resolve() == p, "linked output")
        with p.open("xb") as out:
            out.write(data)
    body, extra, final = [p.read_text(encoding="utf8") for p in files[:3]]
    fresh = read(work/"science.json")
    check(body == study(fresh) and extra == appendix(fresh, *read_all()), "source report drift")
    check(final == render(body, extra, fresh["tasks"]), "stale illustrated page")
    audit_figures(final, fresh["tasks"])
    cells = audit_tables(final, [body, extra])
    print(json.dumps(dict(cells=cells, figures=len(PRIMARY), tables=final.count("<table>"),
                          hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
