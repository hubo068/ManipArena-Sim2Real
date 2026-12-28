"""Reconcile raw-read logs, published aggregates, blind boundary and physical timestamps."""
import csv, json
from collections import Counter
from common import Boundary,check,OUT,CAMS,save,CFG,ROOT,sha
from adapter import split_native,grid,resample
import numpy as np, pyarrow.parquet as pq

def read(n):
    return json.loads((OUT/n).read_text())
def rows(n):
    with (OUT/n).open() as f:
        return list(csv.DictReader(f))

b=Boundary()
inv=read('inventory.json')
check(inv['hashes']==b.hashes and inv['CUDA_VISIBLE_DEVICES']=='','reference or GPU')
m=read('metrics.json')
e=rows('episodes.csv')
v=rows('vision_frames.csv')
g=rows('vision_gap.csv')
chosen=read('vision_manifest.json')['episodes']
check(set(m)==set(b.allowed),'metrics')
check(len(g)==9 and len(v)==6*3*CFG['vision_episodes']*len(CFG['vision_fractions']),'vision count')
forbidden=0
for key in ['blocks_real_train','blocks_real_val']:
    for ep in b.blocked:
        try: b.path(key,ep)
        except ValueError: forbidden+=1
        else: raise ValueError('blind access')
check(forbidden==90,'boundary')
check(set(chosen)=={k for k in m if not k.endswith('_val')}, 'vision keys')
check({(x['task'],x['camera']) for x in g}=={(k,c) for k in CFG['tasks'] for c in CAMS},'gaps')
expected=set()
for key,allowed in b.allowed.items():
    z=[x for x in e if x['key']==key]
    check(len(z)==len(allowed)==m[key]['n'] and {int(x['episode']) for x in z}==allowed, key)
    check(sum(int(x['frames']) for x in z)==m[key]['frames'],'frames')
    check(m[key]['transitions']['transitions']==m[key]['frames']-len(z),'pairs')
    for c in CAMS:
        cam=m[key]['video'][c]
        check(sum(cam['formats'].values())==len(z) and min(map(int,cam['tail']))>=0,'video counts')
        check(cam['duplicates']==0 and cam['max_pts_error']<.025,'PTS')
    if key in chosen:
        ids=set(chosen[key])
        check(len(ids)==CFG['vision_episodes'] and ids<=allowed,'scope')
        for x in z:
            i=int(x['episode'])
            if i not in ids: continue
            for c in CAMS:
                for fraction in CFG['vision_fractions']:
                    expected.add((key,i,c,round((int(x['frames'])-1)*fraction)))
check(expected=={(x['key'],int(x['episode']),x['camera'],int(x['frame'])) for x in v},'visual sample ids')
for task in CFG['tasks']:
    for c in CAMS:
        row=next(x for x in g if x['task']==task and x['camera']==c)
        for feat in ['gray','contrast','sat','edges','white','black','red','green','blue']:
            vals=[]
            for d in ['real','sim']:
                avg=np.mean([float(x[feat]) for x in v if x['key'].startswith(task+'_'+d+'_') and x['camera']==c])
                check(abs(avg-float(row[feat+'_'+d]))<1e-5, 'visual means')
                vals.append(avg)
            check(abs(vals[1]-vals[0]-float(row[feat+'_delta']))<1e-5,'visual gap')
check(max(m['blocks_real_train']['norm_delta'].values())<1e-8, 'normalization drift')
check(read('usd.json')['sha256']=='74f3698c599df35ac38d8c853bcc1230aa5dfb7ca52381e8f7c2450454355e95','robot')
check(read('rules_check.json')=={'blocks':[True, False, False],'fruit':[True,True,False],
    'press':[[False,False,True],[False,False,True],[True],[False,False,False],[False,False,False]]},'rules')
# Validate the measured endpoint statistic through the adapter on entire validation episodes.
# Offline oracle check only. No measured future enters a deployable observation.
errors=[]; key='blocks_real_val'
for ep in sorted(b.allowed[key]):
    p=b.path(key,ep)
    table=pq.read_table(p,columns=['observation.state','action'],use_threads=False)
    s,a=[split_native(np.stack(table[k].to_numpy()),layout='real56_7x6')['ee'].astype(float) for k in table.column_names]
    # Mask uncalibrated jaws in this independent XYZ-only check.
    s[:,[6,13]]=0; a[:,[6,13]]=0
    for i in range(0,len(s)-5,5):
        xyz=[0,1,2,7,8,9]
        y=resample(s[i],a[i:i+5],grid(5,20),grid(5,30),jaw_mode='hold')
        errors.append(float(np.linalg.norm((y[-1,xyz]-a[i+4,xyz]).reshape(2,3),axis=1).max()*1000))
pcts=np.percentile(errors,[0,5,50,95,99,100])
check(len(errors)==m[key]['packets'] and np.allclose(pcts,m[key]['advance_mm'],rtol=0,atol=2e-5),'20 to 30')
result=dict(episodes=len(e),frames=sum(x['frames'] for x in m.values()),videos=3*len(e),
    transitions=sum(x['transitions']['transitions'] for x in m.values()),
    exact_next_state=sum(x['transitions']['next_whole'] for x in m.values()),
    sampled_frames=len(v),sampled_episodes=sum(len(x) for x in chosen.values()),
    val_packets_replayed=len(errors),val_xyz_mm=pcts.tolist(),blind_access_attempts_blocked_before_io=forbidden,
    reference_hashes=b.hashes,normalization_max_error=m['blocks_real_train']['norm_delta'])
save('verification.json',result)
print('OK',result)
