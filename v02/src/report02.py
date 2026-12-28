"""Render the versioned stage report with per-episode volume profiles and internal appendix."""
import csv,json,re
from pathlib import Path
from markdown_it import MarkdownIt
R=Path(__file__).resolve().parents[1]
D=R/'data'
P=R/'reports'
md=MarkdownIt('commonmark',{'html':False}).enable('table')
with (D/'episode_sizes.csv').open() as f:rows=list(csv.DictReader(f))
s=json.loads((D/'ordering.json').read_text())
t=json.loads((D/'comparison.json').read_text())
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
doc='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sim V0.2 · ManipArena 新旧示范核查</title><style>'+style+'</style><nav id="top"><b>MANIPARENA　/　SIM V0.2</b><a href="#main">实验报告</a><a href="#reference">基线附录</a></nav><main>'
for name,id_ in [('Sim_V0.2','main'),('baseline02','reference')]:
    b=md.render((P/(name+'.md')).read_text(encoding='utf8'))
    b=b.replace('href="baseline02.md"','href="#reference"').replace('<table>','<div class="table"><table>').replace('</table>','</table></div>')
    if id_=='main':
        b=b.replace('<p><strong>积木。</strong>',bars()+'<p><strong>积木。</strong>').replace('<p><strong>实测。</strong> 按钮前段',graphs()+'<p><strong>实测。</strong> 按钮前段')
    doc+=f'<article id="{id_}">'+b+'<a href="#top">返回目录 ↑</a></article>'
doc+='</main></html>'
for link in re.findall(r'href="([^"]+)"',doc):
    if link.startswith('#'):assert 'id="'+link[1:]+'"' in doc
    elif not link.startswith(('http://','https://')):assert (P/link).is_file(),link
assert doc.count('<svg ')==2 and doc.count('<circle ')==1662
(P/'Sim_V0.2.html').write_text(doc,encoding='utf8')
print('OK, links, 2 figures, 1662 file-size observations,',doc.count('<table>'),'tables')
