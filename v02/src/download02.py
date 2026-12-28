"""Only the pinned sim subset. No service keys in logs; credentials go to huggingface.co only."""
from pathlib import Path
from urllib.request import Request,build_opener,HTTPRedirectHandler
from urllib.error import HTTPError,URLError
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor
from getpass import getpass
from collections import Counter
import json,os,sys,re,hashlib,time,threading,shutil,argparse,datetime
root=Path(__file__).resolve().parents[1]
cfg=json.loads((root/'configs/v02.json').read_text())
index=json.loads((root/'data/official_index.json').read_text())
rev='2bbd124d4554bccbf12a2ec115176cca09612c55'
if not __debug__:raise SystemExit("Run without -O")
assert rev==cfg['new']==index['sha'] and cfg['repo']=='ManipArena/maniparena-dataset'
base=root/'raw'/rev
host='https://huggingface.co/datasets/ManipArena/maniparena-dataset/resolve/'+rev+'/'
stop=threading.Event()
class SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        if urlparse(newurl).scheme!='https': raise ValueError('non-HTTPS redirect')
        result=super().redirect_request(req,fp,code,msg,headers,newurl)
        if result is not None and urlparse(newurl).netloc!='huggingface.co':
            result.remove_header('Authorization')
        return result
def oid(data):
    return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\x00'+data).hexdigest()
def valid(data,n,expected):
    if len(data)!=n:return False
    ptr=('version https://git-lfs.github.com/spec/v1\noid sha256:'+hashlib.sha256(data).hexdigest()+'\nsize '+str(n)+'\n').encode('ascii')
    return oid(ptr)==expected or oid(data)==expected
def in_scope(rel):
    return '..' not in rel and re.fullmatch(r'sim/(pick_fruits_into_basket|press_button_in_order|put_blocks_to_color)/(meta/(info\.json|(episodes|episodes_stats|tasks)\.jsonl)|data/chunk-000/episode_[0-9]{6}\.parquet|videos/chunk-000/observation\.images\.(face|left|right)Img/episode_[0-9]{6}\.mp4)',rel)
def auth(prompt):
    if prompt:return getpass('Hugging Face read token (not stored): ').strip()
    try:
        from huggingface_hub import get_token
        return get_token()
    except ImportError:
        t=os.getenv('HF_TOKEN') or os.getenv('HUGGING_FACE_HUB_TOKEN')
        if t:return t.strip()
        # Official hf auth login token file; never print or forward it.
        file=Path(os.environ.get('HF_HOME',Path.home()/'.cache/huggingface'))/'token'
        return file.read_text().strip() if file.is_file() else None
def fetch(item):
    rel,n,h=item
    if stop.is_set():return 'skipped'
    target=base/rel
    if target.resolve()!=target: raise ValueError('unexpected link')
    if target.is_file():
        if valid(target.read_bytes(),n,h):return 'verified_existing'
        return 'invalid_existing'
    if args.check:return 'missing'
    status='unavailable'
    for attempt in range(1 if args.probe else 4):
        try:
            req=Request(host+rel,headers={'User-Agent':'ManipArena-Research-02/1.0'})
            if token:req.add_unredirected_header('Authorization','Bearer '+token)
            with build_opener(SafeRedirect()).open(req,timeout=9 if args.probe else 50) as response:
                data=response.read(n+1)
                if not valid(data,n,h):return 'invalid_response'
            target.parent.mkdir(parents=True,exist_ok=True)
            part=target.with_suffix(target.suffix+'.part'+str(os.getpid()))
            with part.open('xb') as out:out.write(data)
            try:os.link(part,target)
            finally:part.unlink(missing_ok=True)
            return 'verified_new'
        except HTTPError as e:
            status='HTTP_'+str(e.code)
            if e.code in [401,403]:
                if not args.probe:stop.set()
                return status
            if e.code not in [429,500,502,503,504]:return status
        except (TimeoutError,URLError,ConnectionError) as e:
            status=type(getattr(e,'reason',e)).__name__
        except Exception as e:return type(e).__name__
        if attempt<3 and not args.probe:time.sleep(2**(1+attempt))
    return status
def main():
    global token,args
    ap=argparse.ArgumentParser()
    cmd=ap.add_mutually_exclusive_group()
    cmd.add_argument('--check',action='store_true')
    cmd.add_argument('--probe',action='store_true')
    ap.add_argument('--prompt',action='store_true')
    ap.add_argument('--workers',type=int,default=3,choices=range(1,5))
    args=ap.parse_args()
    token=None if args.check else auth(args.prompt)
    items=[tuple(item) for group in index['tasks'].values() for item in group]
    if len(items)!=6660 or len({x[0] for x in items})!=6660 or not all(in_scope(x[0]) for x in items):raise ValueError('invalid manifest')
    first=[x for x in items if x[0].endswith('meta/info.json')]
    items=sorted(items,key=lambda x: (0 if '/meta/' in x[0] else 1 if '/data/' in x[0] else 2,x[0]))
    assert len(first)==3
    if args.probe:items=first
    if not args.check and not args.probe:
        if not token:raise SystemExit('Official read access is required. Use hf auth login or --prompt.')
        if shutil.disk_usage(root).free<sum(n for p,n,_ in items if not (base/p).exists())+2**30:raise SystemExit('Insufficient space')
        for item in first:
            status=fetch(item)
            if not status.startswith('verified'):raise SystemExit('Preflight: '+status)
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
    name='probe' if args.probe else 'on_disk' if args.check else 'transfer'
    result=dict(timestamp=stamp,repo=cfg['repo'],revision=rev,mode=name,requested=len(items),results={},verified_bytes=0)
    counts=Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i,(item,s) in enumerate(zip(items,pool.map(fetch,items)),1):
            counts[s]+=1
            if s.startswith('verified'):result['verified_bytes']+=item[1]
            if not s.startswith('verified'):result['results'][item[0]]=s
            if i%200==0 and not args.check:print(i,dict(counts),flush=True)
    result['counts']=dict(counts)
    (root/'data'/(name+'.json')).write_text(json.dumps(result,indent=1))
    print(name,dict(counts),result['verified_bytes'],flush=True)
    if result['results'] and not args.probe:raise SystemExit(2)
if __name__=='__main__':main()
