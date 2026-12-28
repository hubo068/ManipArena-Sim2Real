"""Independent HTTPS check on the desktop, no credentials required. No trajectory bodies."""
from urllib.request import urlopen
from urllib.error import HTTPError
from pathlib import Path
import json,time
root=Path(__file__).resolve().parents[1]
cfg=json.loads((root/'configs/v02.json').read_text())
base='https://huggingface.co/api/datasets/'+cfg['repo']
def request(url):
    for i in range(3):
        try:
            with urlopen(url,timeout=26) as r:return json.load(r)
        except HTTPError as e:
            if e.code in (401,403,404):raise
            if i==2:raise
        except OSError:
            if i==2:raise
        time.sleep(2+i)
d=request(base+'/revision/'+cfg['new'])
assert d['sha']==cfg['new']
target=root/'data/official_index.json'
target.parent.mkdir(parents=True,exist_ok=True)
result=dict(sha=d['sha'],last_modified=d['lastModified'],gated=d['gated'],anonymous_request={},tasks={})
for name in cfg['tasks']:
    try:
        r=request("https://huggingface.co/datasets/"+cfg['repo']+"/resolve/"+cfg['new']+"/sim/"+name+"/meta/info.json")
        result['anonymous_request'][name]=200
    except HTTPError as e: result['anonymous_request'][name]=e.code
    table=[]
    for sub in ['meta','data/chunk-000']+['videos/chunk-000/observation.images.'+c+'Img' for c in ['face','left','right']]:
        files=request(base+'/tree/'+cfg['new']+'/sim/'+name+'/'+sub)
        table.extend([[f['path'],f['size'],f['oid']] for f in files])
    result['tasks'][name]=table
    print(name,len(table),result['anonymous_request'][name],flush=True)
    target.write_text(json.dumps(result,ensure_ascii=False))
assert {f['rfilename'] for f in d['siblings'] if f['rfilename'].startswith('sim/')}=={i[0] for rows in result['tasks'].values() for i in rows}
print('OK', d['sha'])
