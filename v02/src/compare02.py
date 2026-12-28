import os
"""Scoped audit against official public tree and protected local training-only references."""
from pathlib import Path
import json,sys,csv,hashlib,collections
import numpy as np
R=Path(__file__).resolve().parents[1]
V=R.parent
sys.path.insert(0,str(V/'src'))
from common import Boundary,check,sha,CAMS
D=R/'data'
cfg=json.loads((R/'configs/v02.json').read_text())
def save(n,obj):
    (D/n).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def write(n,rows):
    with (D/n).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def blob(s):
    return hashlib.sha1(b'blob '+str(len(s)).encode()+b'\0'+s).hexdigest()
def pointer(p,islfs):
    data=p.read_bytes()
    if islfs:
        digest=hashlib.sha256(data).hexdigest()
        data=('version https://git-lfs.github.com/spec/v1\noid sha256:'+digest+'\nsize '+str(len(data))+'\n').encode()
    return blob(data)
b=Boundary()
ref=V/'data/v01'
with (ref/'episodes.csv').open() as f:
    ep={(r['key'],int(r['episode'])):r for r in csv.DictReader(f) if not r['key'].endswith('_val')}
idx=json.loads((D/'official_index.json').read_text())
check(idx['sha']==cfg['new'],'rev')
online={p:(size,oid) for items in idx['tasks'].values() for p,size,oid in items}
with (D/'manifest.csv').open() as f: rows=list(csv.DictReader(f))
current={r['path']:(int(r['bytes']),r['git_oid']) for r in rows if r['version']=='new'}
check(current==online and len(current)==6660,'official tree mismatch')
names=dict(zip(cfg['tasks'],['blocks','fruit','buttons']))
groups=['table','face','left','right']
old=[r for r in rows if r['version']=='old']
check(len(old)==649,'old files')
oldoids=set()
for r in old:
    p=Path(os.environ['MANIPARENA_DATA']).resolve()/r['path']
    check(r['path'].startswith('sim/') and p.resolve().is_relative_to(Path(os.environ['MANIPARENA_DATA']).resolve()/'sim'),p)
    check(p.stat().st_size==int(r['bytes']) and pointer(p,r['lfs']=='True')==r['git_oid'],p)
    oldoids.add(r['git_oid'])
print('verified',len(old),'local objects and',len(online),'official file entries')
all_files=[]
def stats(x):
    x=np.asarray(x,dtype=np.int64)
    return {'bytes':int(x.sum()),'n':len(x),'min':int(x.min()),'p05':float(np.percentile(x,5)),'p50':float(np.median(x)),'p95':float(np.percentile(x,95)),'max':int(x.max())}
res={}
for task,alias in names.items():
    summary={};per={}
    for dom in ['old','new','real']:
        tab=collections.defaultdict(dict)
        if dom=='real':
            key=alias+'_real_'+('train' if alias=='blocks' else 'official_train')
            for i in sorted(b.allowed[key]):
                check((key,i) in ep,key)
                for group,cam in zip(groups,[None]+CAMS):
                    tab[i][group]=b.path(key,i,cam).stat().st_size
        else:
            for r in rows:
                if r['task']==task and r['version']==dom and r['group'] in groups:
                    i=int(Path(r['path']).stem.split('_')[-1])
                    tab[i][r['group']]=int(r['bytes'])
        check(all(set(v)==set(groups) for v in tab.values()),task)
        per[dom]=[]
        for i,v in sorted(tab.items()):
            d=dict(task=task,version=dom,id=i,**v,episode=sum(v.values()))
            per[dom].append(d);all_files.append(d)
        out={k:stats([x[k] for x in per[dom]]) for k in groups+['episode']}
        out['meta_bytes']=sum(int(r['bytes']) for r in rows if r['version']==dom and r['task']==task and r['group']=='meta') if dom!='real' else None
        out['front_video_fraction']=out['face']['bytes']/sum(out[k]['bytes'] for k in groups[1:])
        summary[dom]=out
    same={}
    for group in groups+['meta']:
        a={r['path']:r['git_oid'] for r in rows if r['task']==task and r['group']==group and r['version']=='old'}
        c={r['path']:r['git_oid'] for r in rows if r['task']==task and r['group']==group and r['version']=='new'}
        same[group]=dict(same_paths=len(a.keys()&c.keys()),same_path_same_object=sum(c.get(k)==v for k,v in a.items()),
                         shared_objects=len(set(a.values())&set(c.values())),new_unique=len(set(c.values())),new_files=len(c))
    summary['overlap']=same
    res[task]=summary
    print(task,'same',same,'episode median bytes', {d:summary[d]['episode']['p50'] for d in per})
write('episode_sizes.csv',all_files)
save('comparison.json',dict(tasks=res,old_files=len(old),new_files=len(online),all_new_bytes=sum(v[0] for v in online.values()),old_total_bytes=sum(int(r['bytes']) for r in old),
     shared_objects_any_path=len(oldoids & {x[1] for x in online.values()}),unique_new_objects=len(set(x[1] for x in online.values())),hashes=b.hashes,
     reference_hashes={k:sha(ref/k) for k in ['metrics.json','episodes.csv','inventory.json','vision_frames.csv','vision_gap.csv','verification.json']}))
check(b.hashes==Boundary().hashes,'partition changed')
print('OK',len(all_files))
