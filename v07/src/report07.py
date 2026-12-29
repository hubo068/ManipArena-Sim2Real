"""Rebuild the public aggregate appendix and local illustrated study."""
import argparse
import re
from markdown_it import MarkdownIt
from base07 import CFG, ROOT, check, conditions, key, publish
from verify07 import audit
from report02 import style
from report03 import bars

DIR = ROOT/"reports"
T = dict(blocks="积木", fruit="水果", buttons="按钮")
D = dict(new_check="仿真复核", real_check="真机复核", real_fit="真机补充")
KEYS = [(t+"_"+d, n+g) for d, g in D.items() for t, n in T.items()]
M = dict(ee="末端", dq="加角差", aligned="完整关节", mask_ee="遮蔽末端",
         mask_dq="遮蔽加角差", cv="匀速")
H = dict(linear="线性", hermite="包内连续", carry="接续 250", short="接续 100")
B = dict(clean="原始", bias="共同偏移", minus="初值−", plus="初值+", spike="尖峰",
         step="持续偏移", drop="缺失")
F = dict(first="首帧", median="前缀中位数", guard="中位数与过滤")
S = dict(all="全部", slow="慢", mid="中", fast="快", inside="角差常规",
         outside="角差尾部", early="仿真前段", late="仿真后段")


def num(v, d=3):
    return "—" if v is None else f"{v:.{d}f}"


def nums(values, d=3):
    return " / ".join(num(v, d) for v in values)


def tables(meta, run, out):
    z, r, b, f, kin = (out[k] for k in ("results", "replay", "buttons", "fallback", "kinematics"))
    body = ["# Sim V0.7　配对训练、跨域分层与回放明细",
            "位置 mm，旋转 °，角度输入 rad，夹爪使用原始读数。真机列均为原训练范围示范。横线表示无数据或没有计算。"]
    def part(title, note, head, rows):
        width = head.count("|")+1
        data = ["| "+head+" |", "|"+"---|"*width]
        for row in rows:
            check(len(row) == width, title)
            data.append("| "+" | ".join(map(str, row))+" |")
        body.extend(["## "+title, note, "\n".join(data)])

    rows = []
    for t, name in T.items():
        a = meta["sets"][t+"_new_fit"]
        seen = [run["models"][key(t, s, "ee")]["distinct"] for s in CFG["seeds"]]
        rows.append([name, a["episodes"], a["windows"], nums(seen, 0), 3*len(conditions(t))])
    part("固定预算", "逐模型检查相同任务、相同种子的初始化和批次摘要。",
         "任务 | 仿真训练轨迹 | 起点 | 分种子实际不同起点数 | 模型数", rows)
    rows = []
    for t, name in T.items():
        for m in conditions(t):
            records = [run["models"][key(t, s, m)]["loss"] for s in CFG["seeds"]]
            rows.append([name, M[m], *(num(sum(q)/3, 6) for q in zip(*records))])
    part("训练曲线", "标准化 Smooth L1，每 400 次更新取均值，再平均三个种子。遮蔽仅指当前夹爪列。",
         "任务 | 条件 | 400 | 800 | 1200 | 1600 | 2000 | 2400", rows)
    for d, tag in D.items():
        rows = []
        for t, name in T.items():
            a = z[t+"_"+d]["scores"]
            for m, v in a.items():
                rows.append([name, M[m], *(nums(tup, 5) for tup in v["mean"]),
                             nums([q[2] for q in v["seed_xyz"]])])
        part(tag+"的锚点预测", "每格依次为位置 / 旋转 / 夹爪误差，双臂取较大侧，再对轨迹等权。匀速基线只计一次。",
             "任务 | 方法 | 50 ms | 250 ms | 500 ms | 1,000 ms | 十步位置分种子", rows)
    rows = []
    for k, name in KEYS:
        a = z[k]["strata"]
        rows.append([name, nums(a["speed_cut"]), num(a["dq_cut"]), *(num(a["p95"][m]) for m in CFG["common"])])
    part("分层阈值与十步尾部误差", "速度由过去 50 ms 较大侧位移表示，切点为仿真训练两处分位。角差为标准化十二维均方根的 P95。末三列为各种子全部窗口的 P95 再平均。",
         "组别 | 速度切点 | 角差阈值 | 末端 | 加角差 | 完整关节", rows)
    for d, tag in D.items():
        rows = []
        for t, name in T.items():
            for kind, a in z[t+"_"+d]["strata"]["rows"].items():
                rows.append([name, S[kind], a["n"], a["windows"], *(num(a[m]) for m in CFG["common"]),
                             num(a["diff"]), nums(a["ci"]), nums(a["seeds"]), num(a["win"], 1)])
        part(tag+"的十步配对差", "加角差减末端，负值代表加角差更准。只平均层内有起点的轨迹。先平均种子再按整轨配对重采样 2,000 次。胜率按严格小于计算。",
             "任务 | 层 | 轨迹 | 起点 | 末端 | 加角差 | 完整关节 | 差 | 95% 两端 | 分种子差 | 胜率 %", rows)
    rows = []
    for k, label in KEYS:
        a = r[k]
        rows.append([label, a["episodes"], z[k]["windows"], *(a[c] for c in
                     ("full", "full_episodes", "packets", "seven", "eight", "joins", "ticks", "omitted"))])
    part("回放时钟", "完整一秒评估每五步取一次可用起点。每包为五个 20 Hz 间隔，整轨重置时钟。尾段列仅指缓存内不足一包的间隔。",
         "来源 | 轨迹 | 训练格式起点 | 完整一秒起点 | 有完整秒的轨迹 | 包 | 七点包 | 八点包 | 交接 | 30 Hz 点 | 尾段", rows)
    for m in ("ee", "dq"):
        rows = []
        for k, name in KEYS:
            a = r[k]["models"][m]["whole"]
            rows.append([name, *(nums(a[c], 4) for c in ("model", "linear", "hermite"))])
        part(M[m]+"的 20 Hz 一秒预测", "每格为全段位置均值 / 前五步位置均值 / 第五步二阶位置差分误差，单位 mm。模型锚点之间线性插值，两个组合使用相同位置锚点。",
             "来源 | 纯模型 | 线性组合 | 三次组合", rows)
        rows = []
        for k, name in KEYS:
            a = r[k]["models"][m]
            for method, v in a["packet"].items():
                rows.append([name, H[method], *(num(v[c], 5) for c in
                             ("mean", "p95", "pos_jump", "vel_jump", "d2", "d2_error", "rotation", "jaw")),
                             nums(a["seeds"][method])])
        part(M[m]+"的 30 Hz 分包回放", "位置均值、旋转及夹爪误差按轨迹等权。其余为按点或按交接处的 P95，再平均种子。位置差与二阶差单位 mm，速度差 mm/s。接续数字表示修正消退时长 ms。",
             "来源 | 插值 | 位置均值 | 位置 P95 | 交接位置 | 交接速度 | 二阶差 | 二阶差误差 | 旋转 | 夹爪 | 分种子位置均值", rows)
    for d, tag in D.items():
        rows = []
        for scenario, opts in b[d].items():
            for m, a in opts.items():
                v, diag = a["scores"], a["stats"]
                e = v["dq"]
                extra = f[d].get(scenario, {}) if m == "guard" else {}
                rows.append([B[scenario], F[m], num(diag["trigger_pct"]), num(v["ee"]["mean"]),
                             num(e["mean"]), num(e["p95"]), num(e["event"]),
                             num(v.get("mask_dq", {}).get("mean")), num(extra.get("mean")),
                             num(extra.get("pct"))])
        part("按钮"+tag+"异常注入", "十步 XYZ。原始首帧、前缀中位数、过滤三种输入处理不更新模型。事件列只统计 t=10,30,… 及其后一帧，所有场景用相同位置。回退只在过滤后补查。过滤率不含原始首帧。",
             "故障 | 参考方式 | 过滤 % | 末端 | 加角差 | 加角差 P95 | 事件均值 | 遮蔽加角差 | 回退后 | 回退 %", rows)
    rows = []
    for j, shift in enumerate(kin["shift"]):
        rows.append(["R"+str(j+1), num(shift, 6), *(nums([kin[d]["axes"][j][c] for c in
                     ("mean", "sd", "p05", "p95")], 5) for d in ("sim", "real"))])
    part("水果右臂角度", "均值偏移使用真机补充减仿真训练，窗口等权。两复核组各列为等距采样的均值 / 标准差 / P05 / P95。单位 rad。",
         "轴 | 均值偏移 | 仿真复核 | 真机复核", rows)
    rows = []
    for domain, name in (("sim", "仿真"), ("real", "真机")):
        a = kin[domain]
        for way, label in (("aligned", "对齐"), ("relative", "相对首个缓存点"),
                           ("previous", "提前取前一行"), ("next", "取后一行"), ("shifted", "平移 R2 和 R6")):
            rows.append([name, a["episodes"], a["n"], label,
                         *(nums(a[way][q], 6) for q in ("median", "p95", "max"))])
    part("右臂正运动学残差", "每格为位置 mm / 旋转 °。前后行在已对齐的缓存内取。改动 R2 与 R6 时参考系和记录末端保持不动。",
         "组别 | 轨迹 | 采样点 | 角度条件 | 中位数 | P95 | 最大", rows)
    rows = []
    for k, name in (("xyz", "位置"), ("pose", "位置和旋转")):
        a = kin["match"][k]
        rows.append([name, a["n"], a["available"], num(a["pct"], 2), a["distinct_sim"],
                     nums(a["median"]) if a["median"] else "—",
                     *(nums(a[j], 4) if a[j] else "—" for j in ("before", "after", "abs_gap"))])
    part("右臂末端近邻匹配", "有放回。距离为位置 mm / 旋转 °。末三列按 R1–R6 排列，单位 rad，先在保留的真机子集和全部仿真点间比较均值，再与实际匹配点比较，绝对差按最短角。",
         "条件 | 保留 | 总数 | 覆盖 % | 不同仿真点 | 距离中位数 | 匹配前有符号差 | 匹配后有符号差 | 匹配后绝对差均值", rows)
    return "\n\n".join(body)+"\n"


def figures(out):
    z, r, b, f, kin = (out[k] for k in ("results", "replay", "buttons", "fallback", "kinematics"))
    groups = [(n, [z[t+"_real_check"]["strata"]["rows"]["all"][m] for m in CFG["common"]])
              for t, n in T.items()]
    charts = {"joint": bars("十步位置误差 · 真机复核", ["末端", "末端加关节角差", "末端加完整关节"],
                            groups, "单位 mm。双臂取较大侧，整轨与种子等权。")}
    for field, title in (("mean", "30 Hz 位置跟踪误差"), ("d2", "30 Hz 位置二阶差分 P95")):
        groups = [(n, [r[t+"_real_check"]["models"]["dq"]["packet"][m][field] for m in H])
                  for t, n in T.items()]
        charts[field] = bars(title, list(H.values()), groups,
                             "真机复核，末端加角差。单位 mm，接续数字为修正消退时长 ms。")
    groups = []
    for j in ("clean", "plus", "spike", "step"):
        vals = [b["real_check"][j][m]["scores"]["dq"]["mean"] for m in F]
        groups.append((B[j], vals+[f["real_check"][j]["mean"]]))
    charts["fault"] = bars("按钮输入扰动后的十步位置误差", [*F.values(), "过滤后回退"], groups,
                            "真机复核，末端加角差，单位 mm。回退为事后诊断。")
    groups = [(label, [kin[d][j]["p95"][0] for j in ("aligned", "previous", "next")])
              for d, label in (("sim", "仿真"), ("real", "真机"))]
    charts["pose"] = bars("水果右臂正运动学位置残差 P95", ["对齐", "前一行", "后一行"], groups,
                          "单位 mm。沿用官方 USD 的关节链，无需重新拟合外参。")
    return charts


def render(z, appendix):
    source = (DIR/"Sim_V0.7.md").read_text(encoding="utf8")
    check(len(re.findall(r"^## [1-6]　", source, re.M)) == 6 and "(tables07.md)" in source, "sections")
    charts = figures(z)
    for key in charts:
        token = "<!-- fig:"+key+" -->"
        check(source.count(token) == 1, "figure "+key)
        source = source.replace(token, "CHART"+key)
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    main = md.render(source).replace('href="tables07.md"', 'href="#tables"')
    for key, svg in charts.items():
        main = main.replace("<p>CHART"+key+"</p>", svg)
    body = ('<nav id="top"><b>MANIPARENA　/　SIM V0.7</b><a href="#study">回放与稳定性</a>'
            '<a href="#tables">配对明细</a></nav><main><article id="study">'+main+
            '<a href="#top">返回目录 ↑</a></article><article id="tables">'+md.render(appendix)+
            '<a href="#top">返回目录 ↑</a></article></main>')
    body = body.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
    check(body.count("<svg ") == 5 and body.count("<table>") >= 14 and "CHART" not in body, "render")
    for url in re.findall('href="([^"]+)"', body):
        check(url in ("#top", "#tables", "#study") or url.startswith("https://") or
              (url == "../README.md" and (ROOT/"README.md").is_file()), "broken link")
    return ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Sim V0.7 · 跨域稳定性与速度连续回放</title><style>'+style+
            'nav{flex-wrap:wrap}svg text{font-variant-numeric:tabular-nums}figcaption{margin-bottom:14px}'
            'td{min-width:65px}@media(max-width:700px){figure{overflow:auto}svg{min-width:700px}}'
            '</style></head><body>'+body+'</body></html>')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-tables", action="store_true")
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    meta, run, z = audit()
    appendix = tables(meta, run, z)
    path = DIR/"tables07.md"
    if opts.write_tables:
        publish(path, appendix)
    check(path.read_text(encoding="utf8") == appendix, "table mismatch")
    html = render(z, appendix)
    dest = DIR/"Sim_V0.7.html"
    if opts.check:
        check(html == dest.read_text(encoding="utf8"), "HTML mismatch")
    else:
        publish(dest, html)
    print("OK 5 figures,", html.count("<table>"), "tables, six sections and validated model pairs")
