"""Make a portable Chinese HTML report, keeping source references and local output links."""
from common import OUT,ROOT,check
import csv, json, re, html
from markdown_it import MarkdownIt
base=ROOT/'reports'
md=MarkdownIt('commonmark', {'html':True}).enable('table')
docs=[('Sim_V0.1','实验报告'),('releases','版本'),('cameras','相机与坐标'),('rules','计分'),('adapter','适配器'),('roadmap','路线')]
content={n:(base/(n+'.md')).read_text() for n,_ in docs}
def plot(title,labels,a,b,legend,limit,unit):
    assert len(labels)==len(a)==len(b)
    height=len(labels)*47+57
    out=[f'<figure><figcaption>{title}</figcaption><svg viewBox="0 0 760 {height}" role="img" aria-label="{title}">']
    for k in range(5):
        x=150+k*128
        out.append(f'<path d="M{x},28V{height-15}" stroke="#d9e0e6"/><text x="{x}" y="18" text-anchor="middle">{limit*k/4:g}</text>')
    colors=['#146d6a','#cb643a']
    for i,label in enumerate(labels):
        y=49+i*47
        out.append(f'<text x="1" y="{y+4}">{label}</text>')
        for j,value in enumerate([a[i],b[i]]):
            w=value*512/limit
            out.append(f'<rect x="150" y="{y-14+16*j}" width="{w:.2f}" height="11" rx="2" fill="{colors[j]}"/><text x="{157+w:.2f}" y="{y-4+16*j}">{value:.1f}</text>')
    out.append(f'</svg><small><b>{legend[0]}</b>　<em>{legend[1]}</em>　{unit}</small></figure>')
    return ''.join(out)
stats=json.loads((OUT/'metrics.json').read_text())
labels=['积木 · 真机训练','积木 · 真机验证','积木 · 旧仿真','水果 · 真机','水果 · 旧仿真','按钮 · 真机','按钮 · 旧仿真']

clock=plot('原第五步与 166.67 ms 时参考位置之差',labels,*[[g['advance_mm'][j] for g in stats.values()] for j in [2,3]],['中位数','第 95 百分位'],40,'双臂取较大值，单位 mm')
with (OUT/'vision_gap.csv').open() as f: rows=list(csv.DictReader(f))
labels=[t+' · '+c for t in ['积木','水果','按钮'] for c in ['前视','左腕','右腕']]
vision=plot('各任务三路图像的平均灰度',labels,*[[float(r[k]) for r in rows] for k in ['gray_real','gray_sim']],['真机','旧仿真'],220,'灰度范围 0–255，每组 24 条训练轨迹')
style="""
*{box-sizing:border-box}body{margin:0;background:#f6f6f2;color:#172c36;font:16px/1.85 "Microsoft YaHei",system-ui,sans-serif}nav{display:flex;flex-wrap:wrap;align-items:center;gap:18px;padding:12px max(4vw,calc((100vw - 1010px)/2));background:#112f3c;color:white;font-size:14px}nav strong{color:#97ddd0;letter-spacing:1px;margin-right:auto}nav a{color:#fff}a{color:#086664;text-underline-offset:4px}main{max-width:1080px;margin:0 auto;background:white;padding:30px 5% 72px}article{overflow-wrap:anywhere}article+article{margin-top:74px;border-top:4px solid #103746;padding-top:32px}h1,h2,h3{line-height:1.42;letter-spacing:-.02em}h1{font-size:clamp(25px,3vw,36px);margin:18px 0}h2{margin:42px 0 14px;border-top:1px solid #d5deda;padding-top:22px;color:#0b5656;font-size:23px}h3{margin:32px 0 12px;font-size:20px}p{margin:12px 0}li{margin:7px 0}code,pre{font:14px/1.65 Consolas,monospace;background:#edf2f1;padding:2px 4px}pre{padding:14px;overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;line-height:1.6}th{background:#164453;color:white;text-align:left}th,td{padding:9px 10px;border-bottom:1px solid #dbe5e4;vertical-align:top}tr:nth-child(even){background:#f3f6f5}.table{overflow:auto;margin:18px 0 24px}figure{padding:20px 26px 12px;margin:20px 0;background:#f5f8f7;break-inside:avoid}figcaption{font-weight:650;margin-bottom:20px}svg{display:block;width:100%;font:14px system-ui;fill:#203845}small{color:#516571}small b{color:#146d6a}em{color:#af5024;font-style:normal;font-weight:700}footer{padding-top:20px;font-size:14px}summary{cursor:pointer;color:#086664}
@media(max-width:680px){main{padding:18px 16px}nav{gap:10px}nav strong{width:100%}figure{padding:12px}table{min-width:650px}body{font-size:15px}}
@media print{nav,footer{display:none}main{padding:0}body{font-size:11pt;background:#fff}article+article{break-before:page}table{font-size:9pt}th{background:#eee;color:black}h1,h2,h3{break-after:avoid}tr{break-inside:avoid}a{color:inherit}}
"""
page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sim V0.1 · ManipArena 仿真到真机迁移</title><style>'+style+'</style><nav id="top"><strong>MANIPARENA　/　SIM V0.1</strong>']
for n,label in docs: page.append(f'<a href="#{n}">{label}</a>')
page.append('</nav><main>')
for n,_ in docs:
    body=md.render(content[n])
    for name,_ in docs: body=body.replace('href="'+name+'.md"','href="#'+name+'"')
    body=body.replace('<table>','<div class="table"><table>').replace('</table>','</table></div>')
    if n=='Sim_V0.1':
        body=body.replace('<p><strong>复核。</strong>',clock+'<p><strong>复核。</strong>')
        body=body.replace('<p><strong>解释边界。</strong>',vision+'<p><strong>解释边界。</strong>')
    page.append(f'<article id="{n}">{body}<footer><a href="#top">回到目录 ↑</a></footer></article>')
page.append('</main></html>')
doc=''.join(page)
for link in re.findall(r'href="([^"]+)"',doc):
    if link.startswith('#'): check('id="'+link[1:]+'"' in doc,link)
    elif not link.startswith(('http://','https://')): check((base/link.split('#')[0]).exists(),link)
check(doc.count('<svg ')==2 and doc.count('<article ')==6,'layout')
(base/'Sim_V0.1.html').write_text(doc)
print('Verified report links, 6 sections, 2 charts,',doc.count('<table>'),'tables')
