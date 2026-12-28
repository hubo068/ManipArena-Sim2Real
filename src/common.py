"""Read-only data boundary. No reads of held-out trajectories, even for image sampling."""
from pathlib import Path
import hashlib, json, csv, os

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'configs/v01.json').read_text())
BASE = Path(os.path.expandvars(CFG['base'])).expanduser().resolve()
MAIN = Path(os.path.expandvars(CFG['main'])).expanduser().resolve()
OUT = ROOT/'data/v01'
OUT.mkdir(parents=True, exist_ok=True)
CAMS = ['faceImg','leftImg','rightImg']

def check(condition, msg):
    if not condition: raise ValueError(msg)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(name, data):
    p = OUT/name
    tmp = p.with_suffix('.part')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(p)

def table(name, rows):
    with (OUT/name).open('w', newline='') as f:
        w=csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

class Boundary:
    def __init__(self):
        check(os.getenv("MANIPARENA_DATA") and os.getenv("HJEPA_ROOT"),"Set MANIPARENA_DATA and HJEPA_ROOT")
        p = MAIN/'artifacts/v01'
        files = {k:sha(p/(k+'.json')) for k in ['split','norm']}
        for k,v in files.items(): check(v==CFG[k+'_sha256'],k+' changed')
        s=json.loads((p/'split.json').read_text())
        self.groups=s['partitions']
        check(s['task']=='put_blocks_to_color' and self.groups.keys()=={'train','val','test'},'split task')
        check([len(self.groups[k]) for k in ['train','val','test']]==[361,45,45],'split sizes')
        check(sorted(sum(self.groups.values(),[]))==list(range(451)), 'duplicate or missing ids')
        check(sha(BASE/'real'/CFG['tasks']['blocks']/'meta/episodes.jsonl')==s['meta_sha256'],'metadata drift')
        self.hashes=files
        self.norm=json.loads((p/'norm.json').read_text())
        self.blocked=frozenset(self.groups['test'])
        self.allowed={}
        self.paths={}
        self.metadata={}
        for task,sub in CFG['tasks'].items():
            for dom in ['real','sim']:
                rel=Path('real')/sub if dom=='real' else Path('sim')/Path(sub).name
                p=BASE/rel
                info=json.loads((p/'meta/info.json').read_text())
                n=info['total_episodes']
                check(info['fps']==CFG['record_hz'] and info['splits']=={'train':f'0:{n}'}, (p,info['splits']))
                dim=56 if dom=='real' else 28
                check(all(info['features'][k]['shape']==[dim] for k in ['observation.state','action']),p)
                check(info['total_chunks']==1 and info['chunks_size']>=n,'chunk')
                stamp=BASE/'.cache/huggingface/download'/rel/'meta/info.json.metadata'
                self.metadata[task+'_'+dom]=dict(source=str(rel),info_sha256=sha(p/'meta/info.json'),
                    revision=stamp.read_text().splitlines()[0] if stamp.is_file() else None,
                    info=info,tasks=[json.loads(line) for line in (p/'meta/tasks.jsonl').read_text().splitlines()])
                if dom=='real' and task=='blocks':
                    check(n==451,p)
                    parts={k:self.groups[k] for k in ['train','val']}
                else: parts={'official_train':range(n)}
                for part,ids in parts.items():
                    key=f'{task}_{dom}_{part}'
                    self.allowed[key]=frozenset(ids)
                    self.paths[key]=p
    def path(self,key,i,cam=None):
        if key.startswith('blocks_real_'):
            check(i not in self.blocked, 'blind trajectory blocked')
        check(i in self.allowed[key], 'wrong partition')
        p=self.paths[key]
        if cam is None:
            out=p/f'data/chunk-000/episode_{i:06d}.parquet'
        else:
            check(cam in CAMS, 'invalid camera')
            out=p/f'videos/chunk-000/observation.images.{cam}/episode_{i:06d}.mp4'
        check(out.resolve()==out, 'unexpected symlink')
        return out
