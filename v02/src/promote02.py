"""Verify a separately staged upload on A10 before linking. No raw file replacement."""
from download02 import base,root,valid,index,in_scope,rev
from pathlib import Path
import os,re,sys
if Path.cwd().resolve()!=root or not (root/'configs/v02.json').is_file():raise SystemExit('Run only from v02/')
if len(sys.argv)!=2 or not re.fullmatch('inbox_[0-9a-f]{32}',sys.argv[1]):raise SystemExit('missing staging id')
upload=root/sys.argv[1]/'sim'
files=[x for g in index['tasks'].values() for x in g]
if len(files)!=6660 or not all(in_scope(x[0]) for x in files):raise ValueError('scope')
for p,n,h in files:
    src=upload.parent/p; dest=base/p
    if src.resolve()!=src or dest.resolve()!=dest or not valid(src.read_bytes(),n,h):raise ValueError(p)
    if dest.exists() and not valid(dest.read_bytes(),n,h):raise ValueError('existing file differs: '+p)
for p,n,h in files:
    src=upload.parent/p;dest=base/p
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():os.link(src,dest)
print('verified and linked',len(files),'files in',base)
