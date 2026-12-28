import os
"""List public sim tree only, for both published revisions. No credentials."""
import csv,json,re,requests,time
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'data'
out.mkdir(exist_ok=True)
cfg=json.loads((ROOT/'configs/v02.json').read_text())
cache=ROOT/'cache'/'public_index'
cache.mkdir(exist_ok=True,parents=True)
def check(ok,msg):
    if not ok: raise ValueError(msg)
def read_tree(rev,task,section):
    base='sim/'+task+'/'+section
    f=cache/(rev+'_'+task+'_'+section.replace('/','-')+'.json')
    if f.is_file(): return json.loads(f.read_text())
    url=cfg['public_index']+'/api/datasets/'+cfg['repo']+'/tree/'+rev+'/'+base
    for attempt in range(4):
        try:
            r=requests.get(url,timeout=(10,25));r.raise_for_status()
            data=r.json()
            check(isinstance(data,list) and all(p['path'].startswith(base+'/') and p['type']=='file' for p in data),base)
            check(not r.links.get('next'),base+' pagination')
            f.write_text(json.dumps(data))
            return data
        except Exception as e:
            print(type(e).__name__,base,attempt,flush=True)
            if attempt==3:raise
            time.sleep(3*(attempt+1))
def main():
    allrows=[]
    for j,tag in enumerate(['old','new']):
        rev=cfg[tag]
        for name,counts in cfg['tasks'].items():
            n=counts[j]
            for group,sub in [('meta','meta'),('table','data/chunk-000')]+[(k,'videos/chunk-000/observation.images.'+k+'Img') for k in ('face','left','right')]:
                tree=read_tree(rev,name,sub)
                if group!='meta':
                    suffix='.parquet' if group=='table' else '.mp4'
                    check({p['path'].split('/')[-1] for p in tree}=={f'episode_{i:06d}'+suffix for i in range(n)} and len(tree)==n,sub)
                else:
                    check({p['path'].split('/')[-1] for p in tree}=={'info.json','tasks.jsonl','episodes.jsonl'}|({'episodes_stats.jsonl'} if j else set()),'meta')
                for item in tree:
                    path=item['path']
                    check('..' not in path and re.fullmatch('[a-zA-Z0-9._/-]+',path) and re.fullmatch('[a-f0-9]{40}',item['oid']) and item['size']>0,path)
                    if tag=='old': check((Path(os.environ['MANIPARENA_DATA']).resolve()/path).stat().st_size==item['size'],path)
                    allrows.append(dict(version=tag,task=name,group=group,path=path,bytes=item['size'],git_oid=item['oid'],lfs='lfs' in item))
                print(tag,name,group,len(tree),sum(x['size'] for x in tree),flush=True)
    new=[r for r in allrows if r['version']=='new']
    if not (out/'sim_file_list.json').is_file():
        meta=requests.get(cfg['public_index']+'/api/datasets/'+cfg['repo']+'/revision/'+cfg['new'],timeout=(10,40))
        meta.raise_for_status()
        full=meta.json()
        check(full["sha"]==cfg["new"],"wrong revision")
        files=[x for x in full["siblings"] if x["rfilename"].startswith("sim/")]
        (out/'sim_file_list.json').write_text(json.dumps(dict(sha=full["sha"],updated=full["lastModified"],gated=full["gated"],files=files),indent=1))
    idx=json.loads((out/'sim_file_list.json').read_text())
    check(cfg['new']==idx['sha'] and sorted(r['path'] for r in new)==sorted(r['rfilename'] for r in idx['files']),'sim list mismatch')
    with (out/'manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(allrows[0]));w.writeheader();w.writerows(allrows)
    print('OK',len(allrows),len(new),'new bytes',sum(r['bytes'] for r in new))
if __name__=='__main__':main()
