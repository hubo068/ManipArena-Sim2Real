"""V1.2 paired estimates, tables and checked SVG graphics."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"v1.1/src"))
from report11 import TASK, CASE, audit_tables, check, interval, num, read, result_text, table

VISION = dict(single="单帧", multi="多帧", object="物体级")
SOURCE = dict(d="原 D", **VISION)
CTRL = dict(linear_goal="线性引导", unmatched="未匹配", matched="匹配", guided="历史学习头")
PRIMARY = dict(multi="真机示范目标 · 多帧−单帧", object="真机示范目标 · 物体级−单帧",
               matching="无扰跟踪 · 匹配−未匹配", linear="无扰跟踪 · 匹配−线性",
               recovery="恢复残差 · 匹配−未匹配")
COUNTS = dict(blocks=(72,99,32), fruit=(129,100,56), buttons=(107,132,47))
PAIRS = {}
for key, name in (("", "真机"), ("sim_", "仿真")):
    for s, label in VISION.items():
        if s != "single":
            PAIRS[key+s] = name+"目标 · "+label+"−单帧"
        PAIRS[key+s+"_d"] = name+"目标 · "+label+"−D"
for k, title in (("matching", "无扰跟踪"), ("pulse", "受扰跟踪"), ("recovery", "恢复残差")):
    for src, name in {"": "等权", **VISION}.items():
        suffix = "_"+src if src else ""
        PAIRS[k+suffix] = f"{name}{title} · 匹配−未匹配"
        PAIRS[("linear" if k == "matching" else "linear_"+k)+suffix] = f"{name}{title} · 匹配−线性"
for src in ("multi", "object"):
    PAIRS["interaction_"+src] = "跟踪交互 · "+VISION[src]+"−单帧"
    PAIRS["interaction_recovery_"+src] = "恢复交互 · "+VISION[src]+"−单帧"


def branches():
    for s in SOURCE:
        controls = ("linear_goal","guided") if s == "d" else ("linear_goal","unmatched","matched")
        for c in controls:
            yield s, c


def verify(doc):
    check(set(doc["tasks"]) == set(TASK) and set(doc["decisions"]) == set(PRIMARY), "coverage")
    for t, v in doc["tasks"].items():
        check(tuple(v[k] for k in ("real_n","sim_n","loop_n")) == COUNTS[t], "populations")
        for s, c in branches():
            for row in CASE:
                check(v["sets"][s][c][row]["count"] == v["loop_n"]*7, "branch denominator")
        p = v["paired"]
        for k in PAIRS:
            r = p[k]
            check(len(r["seeds"]) == 7 and sum(x < 0 for x in r["seeds"]) == r["seed_win"],
                  "seed count")
            interval(r)
        for k in PRIMARY:
            n = v["real_n"] if k in VISION else v["loop_n"]
            r = p[k]
            check(r["better"]+r["equal"]+r["worse"] == n, "paired count")
            if k in VISION:
                z = v["goals"]["real"]
                expected = z[k]-z["single"]
            else:
                case, metric = ("pulse", "residual") if k == "recovery" else ("clean", "mean")
                baseline = "linear_goal" if k == "linear" else "unmatched"
                expected = sum(v["sets"][s]["matched"][case][metric]-
                               v["sets"][s][baseline][case][metric] for s in VISION)/3
            check(abs(expected-r["diff"]) < 1e-7, "primary sign or aggregation")
    for k in PRIMARY:
        passed = all(v["paired"][k]["ci"][1] < 0 for v in doc["tasks"].values())
        check(doc["decisions"][k] is passed, k+" verdict")


def matrix(tasks, case):
    fields = ("mean", "end", "follow", "p95") if case == "clean" else (
        "mean", "follow", "arrival", "residual")
    header = ("相对示范均值|末拍|相对指令|轨迹 P95" if case == "clean" else
              "相对示范均值|相对指令|第 8 拍偏移|末十拍残差")
    rows = []
    for t, name in TASK.items():
        for s, c in branches():
            r = tasks[t]["sets"][s][c][case]
            rows.append([name, SOURCE[s], CTRL[c], r["count"], *(num(r[k]) for k in fields)])
    return table("任务|目标|控制|次数|"+header, rows)


def study(doc, training):
    verify(doc)
    tasks = doc["tasks"]
    decisions = doc["decisions"]
    verdict = {k: "支持" if decisions[k] else "未获支持" for k in PRIMARY}
    goals, zones, rows, diagnostics, controls = [], [], [], [], []
    for t, name in TASK.items():
        a = tasks[t]
        p, z = a["paired"], a["goals"]
        for k, label in PRIMARY.items():
            r = p[k]
            rows.append([name, label, interval(r), f'{r["seed_win"]}/7',
                         f'{r["better"]}/{r["equal"]}/{r["worse"]}'])
        for dom, label in (("sim","仿真示范"), ("real","真机示范")):
            goals.append([name, label, a[dom+"_n"], *(num(z[dom][s]) for s in SOURCE)])
        zones.append([name, *(num(z["real"][s]-z["sim"][s], True) for s in SOURCE)])
        for s, label in VISION.items():
            q = training["tasks"][t]["diagnostics"][s]
            diagnostics.append([name,label,*(num(q[d]["clip_pct"]) for d in ("sim","real")),
                                *(num(q[d]["active"]) if s == "object" else "—" for d in ("sim","real"))])
            controls.append([name, label, *(interval(p[k+"_"+s]) for k in ("matching","linear","recovery"))])
    text = [
        "# Sim V1.2｜视觉目标的跨域稳定性与纠偏器目标分布匹配",
        "积木颜色匹配、水果入篮、顺序按钮　｜　A10 CPU　｜　示范预测与独立 MuJoCo",
        "## 摘要",
        "**视觉目标**　对照同预算单帧，真机示范末点误差的多帧改善假设"+verdict["multi"]+
        "，物体级改善假设"+verdict["object"]+"。多帧在仿真示范上"+result_text(tasks,"sim_multi")+
        "，在真机示范上"+result_text(tasks,"multi")+"。物体级在仿真示范上"+result_text(tasks,"sim_object")+
        "，在真机示范上"+result_text(tasks,"object")+"。",
        "**匹配训练**　对同一批视觉目标，匹配头降低无扰跟踪误差的假设相对未匹配头"+
        verdict["matching"]+"，相对线性引导"+verdict["linear"]+"。相对未匹配头降低恢复残差的假设"+
        verdict["recovery"]+"。三项分别判断。",
        "**无扰跟踪**　以三种目标等权计，匹配头相对线性引导的平均误差变化为"+
        "、".join(TASK[t]+" "+num(tasks[t]["paired"]["linear"]["diff"], True)+" mm" for t in TASK)+
        "。负值表示匹配头更接近示范。",
        "**证据边界**　105 个新网络，34,902 项评分。闭环限一秒无接触仿真。"
        "真机示范只提供起始信息与评分参考，没有官方仿真整局或真机执行结果。",
        "[训练与配对附表](V12_tables.md) · [冻结协议](../../experiments/v1.2/PROTOCOL.md)"
        " · [复现说明](../../experiments/v1.2/README.md)",
        "## 一、实验目的",
        "[V1.1](../v1.1/V11.md) 中，相对等预算去图对照，单帧视觉增加了三项真机示范的末点估计误差。"
        "本轮分别检验短时视觉变化和物体级候选能否改善跨域目标估计，"
        "以及用部署时同类目标训练纠偏器能否改善跟踪与恢复，并保留原 D 和线性引导。",
        "## 二、整体结论",
        "按未舍入数据判定。三项任务的配对 95% 区间上界均小于零，才支持对应假设。"
        "误差越低越好。表中改善指区间全为负，退化指区间全为正。",
        table("问题和差值方向|跨三任务判定|分任务实测",
              [[v,verdict[k],result_text(tasks,k)] for k,v in PRIMARY.items()]),
        "## 三、实验方法",
        "### 1. 数据与视觉方案",
        "沿用 V1.1 的整轨分区和取样点。每任务 96 条仿真拟合轨迹，每轨 64 个起点。"
        "按冻结顺序每三轨前两轨拟合目标估计器，末轨训练纠偏头。"
        "原 45 条验证和 45 条盲测保持封存。没有独立根布局标识，不能推断未见布局泛化。",
        "单帧取前视图 8×6 格 RGB 均值与亮度标准差。多帧使用当前及前两帧，跨度 100 ms，"
        "提取格内三帧 RGB 均值和当前亮度与前两帧平均亮度之差。二者按图消除通道空间均值。"
        "物体级用当前 160×90 图像的色度与形态学连通域，按面积取前 12 个候选，"
        "每个 16 维，含存在、位置、大小、颜色及形状，空位补零。"
        "候选没有类别标注，可能混入背景和机械臂。三者均为 192 维，只用目标拟合轨迹逐列标准化，将结果截断至 ±3。",
        "### 2. 训练对照",
        "目标网络接收 52 个本体特征槽、6 个冻结 D 位移值和视觉特征。"
        "三个 250→64→64→6 网络各训练 800 步，修正一秒末端位置，每臂最多 50 mm。"
        "单帧重新训练，不能将本轮与 V1.1 的 2,400 步直接作等预算比较。",
        "两种 67→64→64→6 纠偏器各训练 1,200 步。每任务另用 32 轨的 2,048 个起点，"
        "各含三个更新相位与三种目标来源。匹配头接收三种视觉估计器在这些轨迹上生成的目标，"
        "未匹配头接收原 D 目标。共享 12 mm 高斯平移采样、标签、初始化和批次顺序。",
        "每任务七个种子 261270–261276，AdamW、学习率 0.001、权重衰减 0.0001、"
        "Smooth L1，批量 256。总计 100,800 步，仅用最终权重，未按成绩筛选。",
        "### 3. 评价和时间轴",
        "离线示范每轨取一个起点，331 条仿真留出轨迹与 308 条真机训练范围复核轨迹，"
        "四类目标共 17,892 项评分。按真机示范复核顺序等分取中点，积木、水果、按钮分别取 32、56、47 轨。"
        "每起点执行三种视觉目标 × 三种控制 × 两种工况 × 七种子，共 17,010 条新分支。"
        "另核对 V1.0 同子集 3,780 条历史分支。84 次历史首轨复现和 4 次预试不追加计分。",
        "第一包使用原 D，随后三次更新使用启动时的固定目标与实际反馈。线性引导按剩余包数均分目标位移。"
        "20 Hz 观测、30 Hz 控制、300 Hz 积分。第 5–8 拍双臂沿世界 y 轴反向加入 20 mm 指令扰动。"
        "每拍取两臂位置欧氏误差较大值。先在同轨同种子内等权平均三种视觉方案，再作控制主比较。"
        "整轨与种子等权，用 261282 分别有放回重抽 4,000 次，报告百分位区间，未作多重比较校正。",
        "## 四、实验结果",
        "### 1. 主假设",
        "每项单位 mm。前两项按真机示范复核轨迹，后三项按独立 MuJoCo 子集。"
        "好、平、差取逐轨七种子平均差的符号。负差有利于前者。",
        table("任务|指标|配对差 [95% 区间]|改善种子|轨迹好/平/差",rows),
        "<!-- plots -->",
        "### 2. 一秒末点估计",
        "各格为相对示范末点的平均距离，单位 mm，每轨七个种子。",
        table("任务|示范|整轨|原 D|单帧|多帧|物体级",goals),
        "以下为真机示范均值减仿真示范均值，单位 mm。两域轨迹不配对，场景与动作难度也会影响差值。",
        table("任务|原 D|单帧|多帧|物体级",zones),
        "### 3. 无扰动局部闭环",
        "示范跟踪、名义指令跟随分别取 30 拍均值，末拍相对示范。轨迹 P95 按每轨七种子平均跟踪误差计算。"
        "单位 mm，原 D 指同一起点的 V1.0 历史对照。",
        matrix(tasks,"clean"),
        "### 4. 受扰局部闭环",
        "前两项取 30 拍均值。第 8 拍偏移与恢复残差均相对各自无扰执行，后者取末十拍平均，单位 mm。"
        "残差更小表示更接近自身原轨迹，不能据此推算恢复时间。",
        matrix(tasks,"pulse"),
        "### 5. 按视觉方案分解",
        "固定视觉来源后比较控制器。前两列差值为无扰示范跟踪，第三列为受扰恢复残差。"
        "单位 mm，方括号为配对 95% 区间。分母同上。",
        table("任务|目标|匹配−未匹配|匹配−线性|恢复 · 匹配−未匹配",controls),
        "## 五、问题分析",
        "**实测**　各域每帧 192 维分量中绝对标准分超过 3 的比例，百分数。"
        "物体级空槽计入分母。后两列为每帧保留的平均候选数。按帧统计，不按种子重复。",
        table("任务|方案|仿真截断 %|真机截断 %|仿真候选|真机候选",diagnostics),
        "**实测对照**　真机示范目标相对原 D，单帧"+result_text(tasks,"single_d")+"，多帧"+
        result_text(tasks,"multi_d")+"，物体级"+result_text(tasks,"object_d")+"。"
        "匹配头相对线性引导的扰动恢复残差"+result_text(tasks,"linear_recovery")+"。",
        "**推断**　同目标下比较能隔离控制器差异。训练时匹配的是仿真目标来源，"
        "真实图像特征与仿真仍可能存在分布偏移。截断率和候选数量本身无法证明误差的成因。",
        "**待验证假设**　短时运动线索可能受相机噪声影响。按面积排序也可能使候选位置随遮挡跳变。"
        "本轮没有物体真值、接触任务及完整抓放证据。",
        "## 六、下一步计划",
        "保留原 D 与线性参照。先在仿真留出轨迹核查跨帧候选的一致性和目标误差尾部，"
        "再单独验证纠偏头对目标偏差和遮挡的敏感性。继续将局部反馈和整局操作分开评价。",
        "评分清单 SHA-256 为 "+doc["score_sha256"]+"。"
    ]
    return "\n\n".join(text)+"\n"


def appendix(doc, training, models):
    check(training["heads"] == 105 and training["steps"] == 100800, "budget")
    losses, pairs, timed, examples = [], [], [], []
    for t, label in TASK.items():
        a = doc["tasks"][t]
        for k in (*VISION,"unmatched","matched"):
            steps, n = (800,20614) if k in VISION else (1200,8902)
            vals = [models[t,i]["models"][k] for i in doc["seeds"]]
            check(all(v["parameters"] == n and v["steps"] == steps and
                      len(v["loss"]) == steps//400 for v in vals), "training records")
            losses.append([label, SOURCE[k] if k in VISION else CTRL[k], n, steps,
                           " / ".join(f'{v["loss"][-1]:.5f}' for v in vals)])
        for k, title in PAIRS.items():
            z = a["paired"][k]
            pairs.append([label,title,interval(z),f'{z["seed_win"]}/7',
                          " / ".join(num(x,True) for x in z["seeds"]),
                          num(z["best"],True)+" / "+num(z["worst"],True)])
        for s,c in branches():
            ex = a["example"]
            examples.append([label,SOURCE[s],CTRL[c],num(ex["goals"][s]),
                             *(num(ex["sets"][s][c][k]) for k in ("clean","pulse","residual"))])
            for k in CASE:
                d = a["sets"][s][c][k]
                n = d["count"]
                timed.append([label,SOURCE[s],CTRL[c],CASE[k],num(d["p95_ms"]),
                              f'{d["ik"]}/{n*30}',f'{d["caps"]}/{n*3}'])
    return "\n\n".join([
        "# Sim V1.2｜配对统计与训练记录",
        "## 预算与训练",
        "七个种子依次为 261270–261276，末段为终点之前最后 400 步的平均损失，无量纲。",
        table("任务|网络|参数量|步数|逐种子末段损失",losses),
        "## 配对差",
        "单位 mm。积木、水果、按钮的仿真、真机示范及闭环分母依次为 99/72/32、100/129/56、132/107/47 轨，各七种子。"
        "等权指每轨每种子内先平均三种视觉方案。交互为相应视觉条件下匹配减未匹配之差再减单帧的相应差。"
        "极值取逐轨七种子平均差。负差表示前者误差更小。",
        table("任务|比较|配对差 [95% 区间]|改善种子|逐种子差|最小 / 最大单轨差",pairs),
        "## 同起点实例",
        "每任务按冻结顺序取首个闭环起点和首种子，每格一个执行结果，单位 mm。未按成绩筛选。"
        "原 D 使用 V1.0 记录。跟踪相对示范，恢复相对自身无扰轨迹。",
        table("任务|目标|控制|估计误差|无扰跟踪|受扰跟踪|恢复残差",examples),
        "## 回调与干预",
        "每次执行四次策略回调，未计视觉、物理积分与传输。原 D 为历史计时。逆解和修正分别按 30 拍与三次更新计。",
        table("任务|目标|控制|工况|回调 P95，ms|逆解触限/拍|修正达限/更新",timed),
        "[返回主报告](V12.md)"
    ])+"\n"


def bounds(tasks, k):
    cap = max(abs(v) for t in TASK for v in tasks[t]["paired"][k]["ci"])
    return max(.01, math.ceil(cap*10)/10)


def figure(tasks, k):
    cap = bounds(tasks, k)
    title = PRIMARY[k]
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
    body = body.replace('href="V12_tables.md"', 'href="#extra"')
    body = re.sub(r'<a href="\.\./[^"]+">([^<]+)</a>', r'\1', body)
    other = parser.render(extra).replace('href="V12.md"', 'href="#study"')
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
            '<title>Sim V1.2 · 跨域目标与纠偏匹配</title><style>'+style+'</style></head>'
            '<body><nav>MANIPARENA · SIM V1.2 <a href="#study">研究结果</a>'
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
            d = tasks[t]["paired"][k]
            line = g.find("line")
            points = (line.get("x1"), line.get("x2"), g.find("circle").get("cx"))
            check(g.get("id") == k+"-"+t and g.findall("text")[0].text == TASK[t]
                  and g.findall("text")[1].text == interval(d), "plot label")
            for x, v in zip(points, (*d["ci"], d["diff"])):
                check(abs((float(x)-380)/255*bounds(tasks, k) - v) < 1.e-6, "plot geometry")


def main(work):
    doc = read(work/"science.json")
    check(doc["seeds"] == list(range(261270, 261277)), "seeds")
    check(doc["bootstrap"] == 4000 and doc["bootstrap_seed"] == 261282, "paired bootstrap")
    read_all = lambda: (read(work/"training.json"),
                        {(t, s): read(work/f"train_{t}_{s}.json") for t in TASK for s in doc["seeds"]})
    md, detail = study(doc, read_all()[0]), appendix(doc, *read_all())
    page = render(md, detail, doc["tasks"])
    folder = work/"publish/reports/v1.2"
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder/"V12.md", folder/"V12_tables.md", work/"V12.html", work/"checks.json"]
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
