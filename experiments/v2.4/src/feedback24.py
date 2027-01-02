"""Offline history interface. Never fill a missing issued field from a measured or planned action."""
import numpy as np


def packet(clock, state, cutoff, *, command=None, valid=None, received=None):
    t = np.asarray(clock)
    x = np.asarray(state)
    if (t.shape!=(5,) or not np.isfinite(t).all() or not np.isfinite(cutoff)
            or not np.all(np.diff(t)>0) or t[-1]>cutoff or x.shape!=(5,14)
            or not np.isfinite(x).all()):
        raise ValueError("one strictly ordered observed history required")
    buf = np.zeros_like(x,dtype=float)
    use = np.zeros(5,dtype=bool)
    if command is None:
        if valid is not None or received is not None:
            raise ValueError("command metadata without command")
    else:
        a,ok,seen = map(np.asarray,(command,valid,received))
        if (a.shape!=buf.shape or seen.shape!=ok.shape or ok.shape!=(5,) or ok.dtype!=bool
                or not np.isfinite(seen[ok]).all() or (seen[ok]<t[ok]).any()):
            raise ValueError("command provenance")
        use = ok & (seen<=cutoff)
        if not np.isfinite(a[use]).all():
            raise ValueError("nonfinite command")
        buf[use] = a[use]
    return dict(time=t.copy(),measured=x.copy(),issued=buf,issued_valid=use,
                difference=np.where(use[:,None],x-buf,0.))


def audit(rows):
    import os
    from pathlib import Path
    import native22
    from data22 import ROOT, read, record, require, sha
    from diagnostics23 import align
    demos = pairs = 0
    for row in rows:
        c = record(row)
        pairs += align(c)
        for t in c["t"]:
            at = np.arange(t-4,t+1)/20
            h = packet(at,c["x"][t-4:t+1,:14],t/20)
            require(not h["issued_valid"].any() and not h["issued"].any()
                    and np.array_equal(h["measured"],c["action"][t-5:t]),"proxy is not a command")
            demos += 1
    diag = native22.measure()
    main = Path(os.path.expandvars(read(ROOT/"configs/v01.json")["main"])).expanduser()
    p = main/"cache/v055c/train00.npz"
    require(sha(p)==native22.PIN,"training source")
    with np.load(p,allow_pickle=False) as f:
        obs = f["robot"][...,:14]*native22.SCALE
        issue = f["prev"]*native22.SCALE
        expected = f["robot"][...,14:]*native22.DELTA
    maximum = 0.
    for layout in range(10):
        for i in range(114):
            t = (16+i*5+np.arange(5))/30
            # Synchronous simulation log only. There is no hardware arrival stamp.
            h = packet(t,obs[layout,i],t[-1],command=issue[layout,i],
                       received=t,valid=np.ones(5,bool))
            maximum = max(maximum,float(np.max(abs(h["difference"]-expected[layout,i]))))
            require(h["issued_valid"].all(),"dropped synchronous record")
    require(maximum<=1e-6 and pairs==74607 and demos==2304,"history check")
    return dict(demo=demos,adjacent=pairs,issued_demo=0,native=diag["packets"],
                confirmed=diag["issued_pairs"],maximum=maximum)
