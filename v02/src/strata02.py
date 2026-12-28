"""File ordering diagnostics. These describe serialized bytes, not episode content."""
import csv,json,math,statistics as st,random,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1]
D=R/'data'
cfg=json.loads((R/'configs/v02.json').read_text())
with (D/'episode_sizes.csv').open() as f: rows=list(csv.DictReader(f))
def split(x):
    # Two constant levels, least-squares, exact integer sums. At least 30 episodes on either side.
    n=len(x)
    s=sum(x)
    denom=n*sum(v*v for v in x)-s*s
    if n<60 or not denom:return None
    scores=[]; a=0
    for i,v in enumerate(x,1):
        a+=v
        if 30<=i<=n-30:scores.append(((n*a-i*s)**2/(i*(n-i)*denom),i))
    score,i=max(scores)
    return dict(first_later_index=i,fraction_of_variance=score,p50_before=st.median(x[:i]),p50_after=st.median(x[i:]),
        min_before=min(x[:i]),max_before=max(x[:i]),min_after=min(x[i:]),max_after=max(x[i:]))
def audit(task):
    out={};
    for version in ['old','new','real']:
        group=sorted([r for r in rows if r['task']==task and r['version']==version],key=lambda x:int(x['id']))
        rec={k:split([int(r[k]) for r in group]) for k in ['episode','table','face','left','right']}
        n=len(group)
        if version=='new':
            assert [int(r['id']) for r in group]==list(range(n))
            cut=rec['episode']['first_later_index']
            rec['n_before_after']=[cut,n-cut]
            rec['slice_first_10pct_median']=st.median(int(r['episode']) for r in group[:math.ceil(n*.1)])
            rec['slice_last_10pct_median']=st.median(int(r['episode']) for r in group[-math.ceil(n*.1):])
            rec['last_decile_vs_all']=rec['slice_last_10pct_median']/st.median(int(r['episode']) for r in group)-1
        out[version]=rec
    return out
results={name:audit(name) for name in cfg['tasks']}
(D/'ordering.json').write_text(json.dumps(results,indent=2))
for name,levels in results.items():
    print(name,[(k, None if not v['episode'] else (v['episode']['first_later_index'],round(v['episode']['fraction_of_variance'],4))) for k,v in levels.items()],levels['new']['last_decile_vs_all'])
