"""Full nonblind CPU audit for v0.1. Metrics are descriptive only."""
from common import Boundary, CAMS, CFG, check, sha, save, table, OUT, ROOT, MAIN
import numpy as np, pyarrow.parquet as pq, av, pyarrow, cv2, sys, scipy, os
from collections import Counter
import json
from scipy.spatial.transform import Rotation

def pct(x):
    return np.percentile(x,[0,5,50,95,99,100],axis=0).round(8).tolist()

def camera_header(path,t):
    with av.open(str(path)) as f:
        stream=f.streams.video[0]
        shape=f'{stream.width}x{stream.height}@{stream.average_rate}:{stream.codec_context.name}'
        pts=np.array(sorted(x.pts for x in f.demux(stream) if x.pts is not None))*float(stream.time_base)
        n=min(len(t),len(pts))
        check(n>0,path)
        return shape,len(pts)-len(t),float(abs(pts[:n]-t[:n]).max()),int(np.sum(np.diff(pts)<=0))

def rotation_deltas(x):
    r=Rotation.from_euler('xyz',x)
    return np.rad2deg((r[1:]*r[:-1].inv()).magnitude())

def extract(bound,key,records):
    real='_real_' in key
    dim=56 if real else 28
    q=[14,35 if real else 21]
    all_states=[]; all_actions=[]; movements=[]; offsets=[]; step=[]; first=[]; last=[]
    cameras={c:Counter() for c in CAMS}
    vals=Counter()
    tasks=Counter()
    p=CFG['packet']
    idx=p*CFG['record_hz']/CFG['control_hz']
    j=int(idx)
    for ep in sorted(bound.allowed[key]):
        file=bound.path(key,ep)
        a=pq.read_table(file,use_threads=False)
        n=len(a)
        t=a['timestamp'].to_numpy().astype(float)
        s,u=[np.stack(a[k].to_numpy()) for k in ['observation.state','action']]
        check(s.shape==u.shape==(n,dim) and n>p and np.isfinite([s,u]).all(),file)
        check(np.all(a['episode_index'].to_numpy()==ep) and np.array_equal(a['frame_index'].to_numpy(),np.arange(n)),file)
        check(np.isfinite(t).all() and np.all(np.diff(t)>0),file)
        task_id=a['task_index'].to_numpy()
        check(len(set(task_id))==1,file)
        tasks[int(task_id[0])]+=1
        r=dict(key=key,episode=ep,task_id=int(task_id[0]),frames=n,sha256=sha(file),
               dt_median=float(np.median(np.diff(t))),max_clock_err=float(abs(t-np.arange(n)/20).max()),
               zero14_start=int((s[0,:14]==0).all()),last_eq_state=int(np.array_equal(s[-1],u[-1])),
               same_mae_ee=float(abs(u[:-1,:14]-s[:-1,:14]).mean()),
               next_err_ee=float(abs(u[:-1,:14]-s[1:,:14]).max()),
               next_err_all=float(abs(u[:-1]-s[1:]).max()),
               jaw_error=float(max(abs(m[:,[6,13]]-m[:,[q[0]+6,q[1]+6]]).max() for m in [s,u])))
        for c in CAMS:
            shape,tail,err,dups=camera_header(bound.path(key,ep,c),t)
            cameras[c][shape]+=1
            r.update({c+'_tail':tail,c+'_err':err,c+'_duplicates':dups})
        records.append(r)
        start=np.arange(0,n-p,p)
        arm=[]
        for k,b in enumerate([0,7]):
            xyz=s[:,b:b+3].astype(float)
            delta=xyz[start+p]-((1-idx+j)*xyz[start+j]+(idx-j)*xyz[start+j+1])
            arm.append(np.linalg.norm(delta,axis=1)*1000)
        offsets.append(np.max(arm,axis=0))
        xyz_diff=np.diff(s[:,[0,1,2,7,8,9]].reshape(n,2,3),axis=0)
        rot=np.array([rotation_deltas(s[:,b:b+3]) for b in (3,10)]).T
        dq=np.diff(np.stack([s[:,b:b+6] for b in q],axis=1),axis=0)
        dq=(dq+np.pi)%(2*np.pi)-np.pi
        step.append(np.stack([np.linalg.norm(xyz_diff,axis=2).max(1)*1000,rot.max(1),
                              abs(np.diff(s[:,[6,13]],axis=0)).max(1),abs(dq).max((1,2))],axis=1))
        movements.append(np.linalg.norm(xyz_diff,axis=2).sum(0))
        first.append(s[0]); last.append(s[-1])
        all_states.append(s); all_actions.append(u)
        vals['transitions']+=n-1
        vals['same_whole']+=int((u[:-1]==s[:-1]).all(1).sum())
        vals['next_whole']+=int((u[:-1]==s[1:]).all(1).sum())
        vals['next_ee']+=int((u[:-1,:14]==s[1:,:14]).all(1).sum())
    ss,aa,dd,errors=map(np.concatenate,[all_states,all_actions,step,offsets])
    group=[r for r in records if r['key']==key]
    stats=dict(n=len(group),frames=len(ss),dim=dim,task_index=dict(tasks),transitions=dict(vals),
        n_zero14=sum(r['zero14_start'] for r in group),last_eq_state=sum(r['last_eq_state'] for r in group),
        max_err={k:max(r[k] for r in group) for k in ['max_clock_err','next_err_ee','next_err_all','jaw_error']},
        video={c:dict(formats=dict(cameras[c]),tail=dict(Counter(r[c+'_tail'] for r in group)),
                      max_pts_error=max(r[c+'_err'] for r in group),duplicates=sum(r[c+'_duplicates'] for r in group)) for c in CAMS},
        seconds=pct([r['frames']/20 for r in group]),state=pct(ss),action=pct(aa),
        initial=pct(np.stack(first)),final=pct(np.stack(last)),path_m=pct(movements),
        step_mm_degree_jaw_joint=pct(dd),packets=len(errors),advance_mm=pct(errors),
        above10mm=float((errors>10).mean()),nonzero_std_cols=np.where(np.ptp(ss,axis=0)>0)[0].tolist())
    if real:
        stats['jaw_old_right_max_error']=float(abs(ss[:,13]-ss[:,39]).max())
        stats['nonzero_tail_frac']=(ss[:,50:]!=0).mean(0).tolist()
    if key=='blocks_real_train':
        stats['norm_delta']={}
        for k,m in [('state',ss),('action',aa)]:
            x=m[:,:14].astype(float)
            stats['norm_delta'][k]=max(float(abs(v-bound.norm[k][name]).max()) for name,v in
                                        [('mean',x.mean(0)),('std',x.std(0).clip(1e-6))])
    print(key,len(group),len(ss),stats['max_err'],stats['advance_mm'],flush=True)
    return stats

def main():
    b=Boundary()
    save('inventory.json',dict(config=CFG,hashes=b.hashes,sources=b.metadata,
         python=sys.version,versions={m.__name__:m.__version__ for m in [np,av,cv2,pyarrow,scipy]},
         CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),quantile_percent=[0,5,50,95,99,100]))
    stats={}; rows=[]
    for key in b.allowed:
        stats[key]=extract(b,key,rows)
        table('episodes.csv',rows); save('metrics.json',stats)
    check(Boundary().hashes==b.hashes,'reference changed')
    print('OK',len(rows),'episodes',sum(x['frames'] for x in rows),'frames')

if __name__=='__main__': main()
