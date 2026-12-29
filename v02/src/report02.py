"""Build the stage report or the complete report with validated measurement appendices.

The main Markdown may include standalone <!-- fig:bytes -->, <!-- fig:segments -->,
<!-- fig:duration --> and <!-- fig:gray -->. The last two require both measured links.
"""
import argparse
import csv
import html
import json
import math
import re
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

R=Path(__file__).resolve().parents[1]
D=R/'data'
P=R/'reports'
labels=['积木','水果','按钮']
colors=['#718292','#00786e','#c06029']
def graphs():
    svg=['<figure><figcaption>每条新版示范的文件总量，按任务内编号排列</figcaption>',
         '<svg viewBox="0 0 845 566" role="img" aria-label="三任务新版文件量及分段">']
    for j,(k,z) in enumerate(s.items()):
        a=[int(x['episode'])/1e6 for x in rows if x['version']=='new' and x['task']==k]
        cut=z['new']['episode']['first_later_index']
        x=lambda i:100+702*i/(len(a)-1)
        y=lambda v:149+j*188-10*v
        svg.append(f'<text x="3" y="{y(11)}" class="name">{labels[j]}</text>')
        for tick in [0,4,8,12]:
            svg.append(f'<path d="M100 {y(tick)}h702" stroke="#d5dfe2"/><text text-anchor="end" x="92" y="{y(tick)+4}">{tick}</text>')
        for i,v in enumerate(a):
            svg.append(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="1.65" fill="#00786e" opacity=".55"><title>{labels[j]} #{i} · {v:.3f} MB</title></circle>')
        svg.append(f'<path d="M{x(cut)} {y(12)}v120" stroke="#b04716" stroke-dasharray="5 3" stroke-width="1.8"/>')
        for n in [0,cut,len(a)-1]: svg.append(f'<text text-anchor="middle" x="{x(n)}" y="{y(0)+18}">{n}</text>')
    svg.append('</svg><small>每点代表一个 Parquet 和三路 MP4 的合计大小（MB）。虚线为两个常数水平的最小平方误差切点。编号从 0 开始。</small></figure>')
    return ''.join(svg)
def bars():
    a=['<figure><figcaption>单条轨迹文件总量中位数（MB）</figcaption><svg viewBox="0 0 845 285" role="img" aria-label="旧版、新版和真机文件量中位数对照">']
    for j,v in enumerate(t['tasks'].values()):
        a.append(f'<text x="4" y="{70+86*j}" class="name">{labels[j]}</text>')
        for i,(d,name) in enumerate(zip(['old','new','real'],['旧仿真','新仿真','真机'])):
            y=29+86*j+i*22
            value=v[d]['episode']['p50']/1e6
            a.append(f'<text x="90" y="{y+13}">{name}</text><rect x="150" y="{y}" width="{value*51:.2f}" height="15" rx="2" fill="{colors[i]}"/><text x="{158+value*51:.2f}" y="{y+13}">{value:.2f}</text>')
    return ''.join(a)+'</svg><small>新版数据来自官方索引。旧版和真机使用本地文件字节数。图中不包含任务元数据。</small></figure>'

def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_contrast(text, name, values):
    """Cross-check each rounded contrast against the aggregate used for plotting."""
    lines = [s for s in text.splitlines() if s.startswith(f"| {name} |")]
    require(len(lines) == 1, f"missing or duplicate interval row {name}")
    cells = lines[0].strip("|").split("|")[1:]
    require(len(cells) == 3, name)
    result = []
    for cell, expected in zip(cells, values):
        match = re.fullmatch(r"\s*([+-]\d+\.\d+) \[([+-]\d+\.\d+), ([+-]\d+\.\d+)\]\s*", cell)
        require(match, f"malformed interval {name}")
        point, lo, hi = map(float, match.groups())
        # V0.1 visual means are rounded to 5 places, interval tables to 2 places.
        require(abs(point-expected) <= .005011 and lo <= hi and math.isfinite(lo+hi),
                f"inconsistent interval {name}")
        result.append((expected, lo, hi))
    return result


def measurements(tables_text, intervals_text):
    import intervals02
    import tables02
    from baseline02 import CAMS, TASKS, group
    from profile02 import TASKS as aliases

    profile, old, rows = tables02.inputs()
    require(tables_text.strip() == tables02.generate(profile, old, rows).strip(),
            "tables02.md differs from verified summaries")
    require(intervals_text.strip() == intervals02.make_report().strip(),
            "intervals02.md differs from verified estimates")
    gaps = {(r["task"], r["camera"]): r for r in rows}
    durations, gray = [], []
    for k, alias in aliases.items():
        task = TASKS[alias]
        new = profile["tasks"][k]
        real_s, old_s = [old[group(alias, d)]["seconds"][2] for d in ("real", "sim")]
        new_s = new["seconds"][2]
        read_contrast(intervals_text, task, (old_s-real_s, new_s-real_s, new_s-old_s))
        durations.append((task, (old_s, new_s, real_s)))
        for cam, label in CAMS.items():
            gap = gaps[alias, cam]
            past = float(gap["gray_delta"])
            current = new["cameras"][cam]["episode_weighted_mean"][0] - float(gap["gray_real"])
            pair = read_contrast(intervals_text, task+label+" 灰度",
                                 (past, current, current-past))[:2]
            gray.append((task, label, pair))
    require(len(durations) == 3 and len(gray) == 9, "incomplete plot coverage")
    return durations, gray


def duration_plot(data):
    limit = max(max(vals) for _, vals in data)
    require(math.isfinite(limit) and limit > 0, "duration range")
    step = max(1, math.ceil(limit/5))
    scale = 535/(step*5)
    svg = ['<figure><figcaption>每条示范的时长中位数（秒）</figcaption>',
           '<svg viewBox="0 0 845 312" role="img" aria-label="三项任务的旧仿真、新仿真和真机示范时长中位数">']
    for i in range(6):
        x = 167 + i*107
        svg.append(f'<path d="M{x} 28V302" stroke="#d6deda"/>'
                   f'<text x="{x}" y="19" text-anchor="middle">{step*i}</text>')
    for j, (task, vals) in enumerate(data):
        svg.append(f'<text x="4" y="{79+91*j}" class="name">{task}</text>')
        for i, (domain, v) in enumerate(zip(("旧仿真", "新仿真", "真机"), vals)):
            y, width = 37 + j*91 + i*24, v*scale
            svg.append(f'<text x="88" y="{y+13}">{domain}</text>'
                       f'<rect x="167" y="{y}" width="{width:.3f}" height="16" rx="2" fill="{colors[i]}">'
                       f'<title>{task} · {domain} {v:.2f} 秒</title></rect>'
                       f'<text x="{176+width:.2f}" y="{y+13}">{v:.2f}</text>')
    svg.append('</svg><small>每条示范的行数除以该版本记录频率，按整轨取中位数。'
               '各任务的时长差及区间见<a href="#intervals">整轨区间</a>。</small></figure>')
    return ''.join(svg)


def gray_plot(data):
    ends = [v for _, _, pair in data for row in pair for v in row] + [0.]
    tick = max(1, math.ceil((max(ends)-min(ends))/5))
    left, right = math.floor(min(ends)/tick), math.ceil(max(ends)/tick)
    right = max(right, left+1)

    def x(v):
        return 146 + 472*(v/tick-left)/(right-left)

    svg = ['<figure><figcaption>仿真相对真机的平均灰度差，按任务和视角比较</figcaption>',
           '<svg viewBox="0 0 845 467" role="img" aria-label="各任务三路相机的新旧仿真减真机灰度差及整轨区间">',
           '<text x="4" y="22" class="name">任务与视角</text>',
           '<text text-anchor="end" x="726" y="22" class="name">旧减真</text>',
           '<text text-anchor="end" x="827" y="22" class="name">新减真</text>']
    for n in range(left, right+1):
        pos = x(n*tick)
        color = "#344d53" if n == 0 else "#d5dfe2"
        svg.append(f'<path d="M{pos:.2f} 31V455" stroke="{color}"/>'
                   f'<text text-anchor="middle" x="{pos:.2f}" y="22">{n*tick}</text>')
    for j, (task, cam, pair) in enumerate(data):
        y = 55 + 46*j
        if j in (3, 6):
            svg.append(f'<path d="M4 {y-23}H832" stroke="#b6c9c7"/>')
        svg.append(f'<text x="4" y="{y+5}">{task} · {cam}</text>')
        for i, (v, lo, hi) in enumerate(pair):
            mid, start, end = x(v), x(lo), x(hi)
            cy = y + (-6 if i == 0 else 6)
            marker = "m-4,-4h8v8h-8Z" if i == 0 else "m0,-5l5,5l-5,5l-5,-5Z"
            name = ("旧减真", "新减真")[i]
            svg.append(f'<g><title>{task}{cam} · {name} {v:+.2f} [{lo:+.2f}, {hi:+.2f}]</title>'
                       f'<path d="M{start:.2f} {cy}H{end:.2f}M{start:.2f} {cy-3}v6M{end:.2f} {cy-3}v6" '
                       f'stroke="{colors[i]}" stroke-width="2" fill="none"/>'
                       f'<path d="M{mid:.2f} {cy}{marker}" fill="{colors[i]}"/></g>'
                       f'<text text-anchor="end" x="{726+101*i}" y="{y+5}">{v:+.2f}</text>')
    svg.append('</svg><small>上方灰色方块为旧仿真，下方绿色菱形为新仿真。横线为按整轨重采样的 95% 区间。'
               '正值表示相对同一真机参照更亮，负值表示更暗。每个任务每域抽取 24 条轨迹，灰度范围 0–255。</small></figure>')
    return ''.join(svg)

style="""
*{box-sizing:border-box}body{margin:0;background:#f6f6f3;color:#1a3039;font:16px/1.85 "Microsoft YaHei",system-ui,sans-serif}
main{max-width:1080px;margin:auto;background:#fff;padding:32px 5% 64px;overflow-wrap:anywhere}
nav{display:flex;gap:22px;justify-content:center;padding:14px;background:#153643;color:#fff;font-size:14px}
nav a{color:#fff}a{color:#086664;text-underline-offset:4px}h1,h2,h3{line-height:1.42}h1{font-size:clamp(25px,3vw,36px)}
h2{font-size:23px;color:#075955;margin-top:40px;padding-top:22px;border-top:1px solid #d6dfdf}h3{font-size:20px;margin-top:30px}
.table{overflow:auto;margin:18px 0 24px}table{border-collapse:collapse;width:100%;font:14px/1.6 system-ui;font-variant-numeric:tabular-nums}
th,td{padding:9px;border-bottom:1px solid #dbe5e4;vertical-align:top}th{background:#164453;color:white;text-align:left}
tr:nth-child(even){background:#f3f6f5}article+article{border-top:4px solid #153643;margin-top:60px;padding-top:30px}
figure{margin:20px 0;background:#f4f8f7;padding:20px;break-inside:avoid}figcaption,.name{font-weight:bold}svg{display:block;width:100%;fill:#183d45;font:14px system-ui}
small{color:#405863}code{font:14px Consolas,monospace;background:#edf2f1;padding:3px}li{margin-bottom:8px}
@media(max-width:680px){main{padding:15px}table{min-width:640px}nav{flex-wrap:wrap;gap:12px}figure{padding:10px}}
@media print{nav{display:none}body{background:#fff;font-size:11pt}article+article{break-before:page}main{padding:0}tr{break-inside:avoid}th{color:#000;background:#eee}a{color:inherit}}
"""

# Keep raw HTML disabled in source Markdown. Only these standalone comments have meaning.
MARKER = re.compile(r"^[ \t]*<!--\s*fig:(bytes|segments|duration|gray)\s*-->[ \t]*$", re.M)
FALLBACK = {"bytes": "<p><strong>积木。</strong>", "segments": "<p><strong>实测。</strong> 按钮前段"}
LINKS = {"Sim_V0.2.md": ("main", "实验报告"), "baseline02.md": ("reference", "基线附录"),
         "tables02.md": ("tables", "三域对照"), "intervals02.md": ("intervals", "整轨区间")}


def token(key):
    return "SIM02PLACEHOLDER" + key.upper()


def inject(body, figures):
    for key in (*FALLBACK, "duration", "gray"):
        location = f"<p>{token(key)}</p>"
        require(body.count(location) <= 1, f"duplicate figure marker: {key}")
        if location in body:
            body = body.replace(location, figures.get(key, ""))
        elif key in FALLBACK:
            anchor = FALLBACK[key]
            require(anchor in body, f"add standalone <!-- fig:{key} --> to the main report")
            body = body.replace(anchor, figures[key] + anchor, 1)
        elif key in figures:
            body += figures[key]
    require("SIM02PLACEHOLDER" not in body, "figure marker must occupy its own paragraph")
    return body


def verify_html(doc, measured):
    ids = re.findall(r'\bid="([^"]+)"', doc)
    require(len(ids) == len(set(ids)), "duplicate HTML id")
    for attr in re.findall(r'\bhref="([^"]+)"', doc):
        link = urlsplit(html.unescape(attr))
        if link.scheme in ("http", "https"):
            continue
        require(not link.scheme and not link.netloc, f"unexpected link: {attr}")
        if link.path:
            dest = (P / unquote(link.path)).resolve()
            require(dest.is_relative_to(R) and dest.is_file(), f"missing local reference: {attr}")
            require(dest.name not in LINKS, f"appendix link was not internalized: {attr}")
        else:
            require(unquote(link.fragment) in ids, f"missing anchor: {attr}")
    require(doc.count("<svg ") == (4 if measured else 2) and doc.count("<circle ") == 1662,
            "unexpected chart or file observation count")
    require(doc.count("<article ") == (4 if measured else 2), "missing appendix")


def render():
    from markdown_it import MarkdownIt
    global rows, s, t
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    with (D/"episode_sizes.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    s = json.loads((D/"ordering.json").read_text(encoding="utf8"))
    t = json.loads((D/"comparison.json").read_text(encoding="utf8"))
    reports = {}
    for filename in ("Sim_V0.2.md", "baseline02.md"):
        source = (P/filename).read_text(encoding="utf8")
        if filename == "Sim_V0.2.md":
            source = MARKER.sub(lambda m: "\n\n"+token(m[1])+"\n\n", source)
        reports[filename] = md.render(source)
    main = reports["Sim_V0.2.md"]
    linked = set(re.findall(r'href="(?:\./)?((?:tables|intervals)02\.md)"', main))
    require(len(linked) in (0, 2), "link both tables02.md and intervals02.md or neither")
    figures = {"bytes": bars(), "segments": graphs()}
    if linked:
        sources = {fn: (P/fn).read_text(encoding="utf8") for fn in ("tables02.md", "intervals02.md")}
        duration, gray = measurements(sources["tables02.md"], sources["intervals02.md"])
        figures.update(duration=duration_plot(duration), gray=gray_plot(gray))
        reports.update({fn: md.render(text) for fn, text in sources.items()})
    reports["Sim_V0.2.md"] = inject(main, figures)
    nav = "".join(f'<a href="#{LINKS[fn][0]}">{LINKS[fn][1]}</a>' for fn in reports)
    head = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Sim V0.2 · ManipArena 新旧示范核查</title><style>'+style+
            'nav{flex-wrap:wrap}svg text{font-variant-numeric:tabular-nums}'
            '@media(max-width:680px){figure{overflow:auto}figure svg{min-width:680px}}'
            '</style><nav id="top"><b>MANIPARENA　/　SIM V0.2</b>'+nav+'</nav><main>')
    parts = [head]
    for fn, body in reports.items():
        for other in reports:
            for prefix in ("", "./"):
                body = body.replace(f'href="{prefix}{other}"', f'href="#{LINKS[other][0]}"')
        body = body.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
        parts.append(f'<article id="{LINKS[fn][0]}">{body}<a href="#top">返回目录 ↑</a></article>')
    doc = "".join(parts) + "</main></html>"
    verify_html(doc, bool(linked))
    return doc


def self_test():
    # Synthetic checks only, never publish a report or simulate verified input files.
    from xml.etree import ElementTree
    row = "| 检查 | +1.00 [+0.50, +1.50] | -1.00 [-2.00, +0.00] | -2.00 [-4.00, +0.00] |"
    pair = read_contrast(row, "检查", (1., -1., -2.))[:2]
    try:
        read_contrast(row, "检查", (2., -1., -2.))
    except ValueError:
        pass
    else:
        raise ValueError("accepted a plot/table disagreement")
    for fig in (duration_plot([("合成", (1., 2., 3.))]), gray_plot([("合成", "测试", pair)])):
        ElementTree.fromstring(fig)
    fallback = "".join(FALLBACK.values())
    require("XYZ" in inject(fallback, dict(bytes="XYZ", segments="ABC")), "legacy injection")
    fields = {key: key for key in ("bytes", "segments", "duration", "gray")}
    body = "".join(f"<p>{token(k)}</p>" for k in fields)
    require(inject(body, fields) == "".join(fields), "placeholder order")
    require(inject(body, dict(bytes="B", segments="S")) == "BS", "unverified measurement placeholder")
    print("OK in-memory SVG, legacy anchors, placeholders and inconsistent-value rejection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        doc = render()
        if not args.check_only:
            with tempfile.NamedTemporaryFile("wb", dir=P, delete=False) as f:
                f.write(doc.encode("utf8"))
            Path(f.name).replace(P/"Sim_V0.2.html")
        print("OK, links,", doc.count("<svg "), "figures, 1662 file-size observations,",
              doc.count("<table>"), "tables")
