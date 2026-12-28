"""Validate V0.2 scope, inventory, old provenance, reference split and summary without raw reads."""
import os,sys,json,csv,hashlib,statistics,collections
from pathlib import Path
if not __debug__: raise SystemExit('Do not run verification with -O')
R=Path(__file__).resolve().parents[1]
D=R/'data'
sys.path.insert(0,str(R/'src'))
from download02 import valid,oid,in_scope,rev
from baseline02 import TRAIN_IDS,SPLIT,NORM
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(n):return json.loads((D/n).read_text())
def rows(n):
    with (D/n).open() as f:return list(csv.DictReader(f))
C=get('comparison.json')
O=get('official_index.json')
X=get('ordering.json')
M=rows('manifest.csv')
E=rows('episode_sizes.csv')
assert len(M)==7309 and len(E)==3366 and C['new_files']==6660
assert C['hashes']=={'split':SPLIT,'norm':NORM}
assert not in_scope('real/semantic_reasoning/press_button_in_order/data/chunk-000/episode_000001.parquet')
assert not in_scope('sim/put_blocks_to_color/meta/../../../../other')
assert all(in_scope(x['path']) for x in M)
assert len(set((x['version'],x['path']) for x in M))==7309
old={r['git_oid'] for r in M if r['version']=='old'}
new={r['path']:(r['git_oid'],int(r['bytes'])) for r in M if r['version']=='new'}
assert new=={p:(o,n) for group in O['tasks'].values() for p,n,o in group}
assert not old.intersection(o for o,n in new.values())
assert len(set(o for o,n in new.values()))==6660 and O['sha']==rev
assert sum(n for o,n in new.values())==C['all_new_bytes']==8548678463
for task,values in C['tasks'].items():
    for v in ['real','old','new']:
        entries=[x for x in E if x['task']==task and x['version']==v]
        assert len({x['id'] for x in entries})==len(entries)==values[v]['episode']['n']
        for k in ['episode','table','face','left','right']:
            a=[int(x[k]) for x in entries]
            assert sum(a)==values[v][k]['bytes'] and statistics.median(a)==values[v][k]['p50']
            if v=='new':
                split=X[task][v][k]['first_later_index']
                assert statistics.median(a[:split])==X[task][v][k]['p50_before']
                assert statistics.median(a[split:])==X[task][v][k]['p50_after']
        assert all(sum(int(x[k]) for k in ['table','face','left','right'])==int(x['episode']) for x in entries)
        if v!='real':
            assert [int(r['id']) for r in entries]==list(range(len(entries)))
assert valid(b'abc',3,oid(b'abc')) and not valid(b'bad',3,oid(b'abc'))
ptr=b'version https://git-lfs.github.com/spec/v1\noid sha256:'+hashlib.sha256(b'abc').hexdigest().encode()+b'\nsize 3\n'
assert valid(b'abc',3,oid(ptr)) and not valid(b'abc',2,oid(ptr))
if __debug__:
    base=R.parent/'data/v01'
    assert all(digest(base/f)==h for f,h in C['reference_hashes'].items())
    q=Path(os.environ['HJEPA_ROOT'])/'artifacts/v01'
    assert digest(q/'split.json')==SPLIT and digest(q/'norm.json')==NORM
    parts=json.loads((q/'split.json').read_text())['partitions']
    ids=sorted(int(x['id']) for x in E if x['task']=='put_blocks_to_color' and x['version']=='real')
    assert ids==sorted(parts['train']) and len(ids)==361 and not set(ids).intersection(parts['test']+parts['val'])
totals=collections.Counter((r['version'] for r in E))
assert totals=={'new':1662,'old':160,'real':1544}
print('OK',dict(totals),'episode records; matched dual-source index, file sums, medians, scopes, download integrity tests, reference hashes')
print('On disk',get('on_disk.json')['counts'])
