"""Paired frame-by-frame fruit annotation. No values in this file are policy inputs."""
import tarfile
import numpy as np
import semantic24

SIZE = np.array([320,180])
H = (1,5,10)
CLASSES = ("apple","banana","grapes","pear","other","unknown")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def panels(archive, rows, record):
    """Compare the exact pictures supplied to readers with the pinned video cache."""
    import cv2
    cv2.setNumThreads(1)
    fruit = {r["key"]:r for r in rows if r["task"]=="fruit"}
    check(len(fruit)==48,"fruit population")
    seen = set()
    with tarfile.open(archive,"r:gz") as bundle:
        for obj in bundle:
            if obj.isdir():
                continue
            stem = obj.name.split("/")[-1].removesuffix(".png")
            tag,k = stem.rsplit("_",1)
            check(obj.name=="frames25/"+stem+".png" and int(k)%4==0,"unknown image")
            panel = cv2.imdecode(np.frombuffer(bundle.extractfile(obj).read(),dtype=np.uint8),1)
            check(panel.shape==(1980,1280,3),"image size")
            for c in range(4):
                key = f"fruit_{tag}_{int(k)+c:02d}"
                check(key not in seen and key in fruit,"wrong trajectory")
                seen.add(key)
                z = record(fruit[key])
                start = int(z["t"][7])
                frames = z["faceImg"][start//2:start//2+11]
                col = panel[:,320*c:320*(c+1),::-1]
                check(start%2==0 and np.array_equal(col,np.vstack(frames).repeat(2,0).repeat(2,1)),
                      "frame, anchor or order mismatch")
    check(seen==set(fruit),"missing image")
    return 11*len(seen)


def _decode(track):
    name,box,frames = track
    check(name in CLASSES and len(frames)==11 and len(box)==4,"identity, frame or tray")
    box = np.asarray(box,float)
    check(np.isfinite(box).all() and (box[2:]>0).all() and (box[:2]>=box[2:]).all()
          and (box[:2]+box[2:]<SIZE).all(),"bbox")
    pts = np.empty((11,4,2))
    for i,row in enumerate(frames):
        check(len(row)==8 and row[6] in (0,1,2) and row[7] in (0,1,2),"state")
        check((row[0] is None)==(row[6]==0),"visibility conflict")
        for j,pair in enumerate((row[:2],box[:2],row[2:4],row[4:6])):
            x,y = pair
            check((x is None and y is None) or (x is not None and y is not None and
                  0<=x<320 and 0<=y<180),"partial/malformed point")
            pts[i,j] = pair
    return name,box,pts,np.array([row[6:] for row in frames],int)


def consent(a,b):
    i,bb,p,s = _decode(a)
    j,cc,q,t = _decode(b)
    valid = np.linalg.norm(p-q,axis=2)<=16
    # Local identity agreement, excluding catch-all classes.
    agree = i==j and i not in ("other","unknown")
    valid[:,0] &= agree
    valid[:,1] &= np.max(np.abs(bb[2:]-cc[2:]))<=16
    xy = np.where(valid[...,None],(p+q)/2,np.nan)
    # Unknown is neither negative contact nor verified occlusion.
    state = np.where((s==t)&agree,s,-1)
    state[~valid[:,0],1] = -1
    state[state[:,1]==2,1] = -1
    state[(state[:,0]>0)&~valid[:,0],0] = -1
    inside = np.full(11,-1,int)
    known = valid[:,0]&valid[:,1]
    inside[known] = (np.abs(xy[known,0]-xy[known,1]) <= (bb[2:]+cc[2:])/2).all(-1)
    return agree,xy,np.column_stack((state,inside)),(bb+cc)/2


def dense(tag,n,docs):
    y = np.zeros((n*16,3,6),np.float32)
    m = np.zeros_like(y,bool)
    agreed,tracks,states,boxes = [],[],[],[]
    for i in range(n):
        rows = [d[f"{tag}_{4*(i//4)}"][i%4] for d in docs]
        same,x,state,box = consent(*rows)
        agreed.append(same)
        tracks.append(x)
        states.append(state)
        boxes.append(box)
        present = np.isfinite(x).all(-1)
        for h,u in enumerate(H):
            # Require both ends and at least half of the intervening sequence,
            # counting the endpoints. A disappearance is never interpolated.
            good = present[0] & present[u] & (2*present[:u+1].sum(0)>=u+1)
            for j in range(3):
                if good[0] and good[j+1]:
                    sl = slice(2*j,2*j+2)
                    v = x[:,0]-x[:,j+1]
                    y[16*i+7,h,sl] = (v[u]-v[0])/SIZE
                    m[16*i+7,h,sl] = True
                    raw = (x[u,0]-x[0,0])-(x[u,j+1]-x[0,j+1])
                    np.testing.assert_allclose(raw,y[16*i+7,h,sl]*SIZE,atol=2e-5,rtol=0)
    states = np.stack(states)
    tracks = np.stack(tracks)
    def counts(idx,values):
        return [int(np.sum(states[:,:,idx]==v)) for v in values]
    available = np.isfinite(tracks).all(-1)
    aux = {"xy":np.nan_to_num(tracks,nan=-1.), "visible":available, "state":states, "box":np.stack(boxes)}
    details = dict(frames=n*11,agreed=sum(agreed),points=available.sum((0,1)).tolist(),
                   visibility=counts(0,[2,1,0,-1]),contact=counts(1,[1,0,-1]),zone=counts(2,[1,0,-1]))
    return y,m,aux,details


def fold(task,tag,n,marks,dense_docs,config):
    if task=="fruit":
        y,m,aux,info = dense(tag,n,dense_docs)
    else:
        y = np.zeros((n*16,3,6),np.float32)
        m = np.zeros_like(y,bool)
        raw,mask,quality = semantic24.fold(task,tag,n,marks,config)
        y[:,2] = raw
        m[:,2] = mask
        aux,info = {},dict(agreed=quality["agreed"])
    px = y.reshape(-1,3,3,2)*SIZE.astype(np.float32)
    valid = m[...,::2]
    moving = valid & (np.linalg.norm(px,axis=-1)>=8)
    info.update(episodes=n,active=int(valid.any((1,2)).sum()),counts=valid.sum(0).tolist(),
                moving=moving.sum((0,2)).tolist())
    return y,m,aux,info
