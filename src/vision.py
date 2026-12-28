"""Descriptive visual statistics. No learned encoders. Only nonblind official training episodes."""
from common import Boundary,CAMS,CFG,check,save,table
import numpy as np, av, cv2
from scipy.spatial.distance import jensenshannon
import pyarrow.parquet as pq
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

def extract(path,frames):
    with av.open(str(path)) as f:
        stream=f.streams.video[0]
        stream.thread_count=1
        remaining=list(frames)
        for frame in f.decode(stream):
            if frame.pts is None: continue
            actual=frame.time*CFG['record_hz']
            if actual < remaining[0]-.5: continue
            idx=remaining.pop(0)
            check(abs(actual-idx)<.5, (path,actual,idx))
            rgb=frame.to_ndarray(format='rgb24')
            image=cv2.resize(rgb,(320,240),interpolation=cv2.INTER_AREA)
            hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
            y=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
            h=cv2.calcHist([hsv],[0,1],None,[18,8],[0,180,0,256])
            v=cv2.calcHist([y],[0],None,[32],[0,256])
            row=dict(frame=idx,pts=frame.time,w=frame.width,h=frame.height,
                red=float(image[...,0].mean()),green=float(image[...,1].mean()),blue=float(image[...,2].mean()),
                gray=float(y.mean()),contrast=float(y.std()),sat=float(hsv[...,1].mean()),
                edges=float((cv2.Canny(y,50,150)>0).mean()*100),
                white=float((y>=245).mean()*100),black=float((y<10).mean()*100))
            yield row,h.flatten()/h.sum(),v.flatten()/v.sum()
            if not remaining: break
        check(not remaining, (path,remaining))

def main():
    b=Boundary()
    rng=np.random.default_rng(CFG['seed'])
    ids={}
    for k,allowed in b.allowed.items():
        if k.endswith('_val'): continue
        ids[k]=sorted(rng.choice(sorted(allowed),CFG['vision_episodes'],replace=False).tolist())
    save('vision_manifest.json',dict(episodes=ids,seed=CFG['seed'],fractions=CFG['vision_fractions']))
    rows=[]; features={}; gaps=[]
    cols=['gray','contrast','sat','edges','white','black','red','green','blue']
    for key,sample in ids.items():
        for c in CAMS:
            feats=[]
            for ep in sample:
                length=pq.read_metadata(b.path(key,ep)).num_rows
                frames=[round((length-1)*p) for p in CFG['vision_fractions']]
                episode=[]
                for row,h,y in extract(b.path(key,ep,c),frames):
                    rows.append(dict(key=key,episode=ep,camera=c,**row))
                    episode.append(np.r_[[row[x] for x in cols],h,y])
                feats.append(np.mean(episode,axis=0))
            features[key,c]=np.asarray(feats)
            print(key,c,len(rows),flush=True)
        table('vision_frames.csv',rows)
    for task in CFG['tasks']:
        for c in CAMS:
            a,bm=[features[next(k for k in ids if k.startswith(task+'_'+d+'_')),c] for d in ['real','sim']]
            diff=np.mean(bm,axis=0)-np.mean(a,axis=0)
            def boot(m):
                m=m[:,:len(cols)]
                return m[rng.integers(len(m),size=(2000,len(m)))].mean(1)
            lo,hi=np.quantile(boot(bm)-boot(a),[.025,.975],axis=0)
            row=dict(task=task,camera=c,n_per_domain=len(a))
            for j,k in enumerate(cols):
                for prefix,val in [('real',a[:,j].mean()),('sim',bm[:,j].mean()),('delta',diff[j]),('lo',lo[j]),('hi',hi[j])]:
                    row[k+'_'+prefix]=round(float(val),5)
            for name,sl in [('hs',slice(len(cols),-32)),('gray',slice(-32,None))]:
                row[name+'_jsd_bits']=float(jensenshannon(a[:,sl].mean(0),bm[:,sl].mean(0),base=2)**2)
            gaps.append(row)
            print(task,c,row['gray_delta'],row['sat_delta'],row['edges_delta'],row['hs_jsd_bits'])
    table('vision_gap.csv',gaps)
    print('OK',len(rows),'frames')

if __name__=='__main__': main()
