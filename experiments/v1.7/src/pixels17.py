"""Re-extract test-time RGB interventions before any charged run. No new splits."""
import fcntl
import json
import io
from pathlib import Path
from fractions import Fraction
import av
import cv2
import numpy as np
from frames11 import features, membership, video, store, sha
from frames12 import temporal, proposals, validate
from base17 import CFG, PREV, PIXELS, check, digest, rows

CONDITIONS = ("region","background","gray","light")


def candidate(rgb):
    rgb = cv2.resize(rgb, (160, 90), interpolation=cv2.INTER_AREA)
    hi = rgb.max(2).astype(np.float32)
    spread = hi-rgb.min(2)
    sat = spread/np.maximum(hi, 1)
    mask = ((spread > 40) & (sat > .25)).astype("uint8")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    selected = sorted((i for i in range(1, n) if 15 <= stats[i,4] <= 5040),
                      key=lambda i: (-stats[i,4], centers[i,0], centers[i,1]))
    keep = np.isin(labels, selected[:12]).astype("uint8")
    return cv2.resize(keep, (1280,720), interpolation=cv2.INTER_NEAREST)


def intervene(rgb):
    mask = candidate(rgb)
    region, background = rgb.copy(), rgb.copy()
    region[mask != 0] = CFG["fill"]
    background[mask == 0] = CFG["fill"]
    gray = cv2.cvtColor(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
    light = cv2.convertScaleAbs(rgb,alpha=CFG["light"])
    return (rgb,region,background,gray,light), mask.mean()


def decode(data, indices, length):
    check(len(indices) and 0 <= indices[0] and indices[-1] < length
          and np.all(np.diff(indices) > 0), "unsafe frame request")
    check(indices[0] >= 2, "history before start")
    check(len(indices) == 1, "one evaluation origin per trajectory")
    areas = []
    indices = np.unique(indices[:,None] + [-2,-1,0])
    values, results, recent = [], [], {}
    with av.open(io.BytesIO(data), format="mp4") as movie:
        stream = movie.streams.video[0]
        stream.thread_count = 1
        check(stream.average_rate == 20 and stream.frames == length and stream.start_time == 0
              and stream.codec.name == "h264", "video length, codec or rate")
        if indices[0] >= 250:
            movie.seek(int(Fraction(int(indices[0]), 20)/stream.time_base),
                       stream=stream, backward=True, any_frame=False)
        previous = -1
        for frame in movie.decode(stream):
            check(frame.pts is not None, "missing front PTS")
            tick = frame.pts * frame.time_base * 20
            want = int(indices[len(values)])
            check(previous < tick <= want and tick.denominator == 1, "front PTS drift")
            previous = tick
            if tick == want:
                rgb = frame.to_ndarray(format="rgb24")
                values.append(want)
                versions, area = intervene(rgb)
                areas.append(area)
                recent[want] = [features(v) for v in versions]
                if len(values) == len(indices):
                    for i,v in enumerate(versions):
                        history = np.stack([recent[j][i] for j in values])
                        results.append(np.stack([history[-1],temporal(history),proposals(v)]))
                    break
    check(len(values) == 3, "incomplete causal history")
    return np.stack(results),np.array(areas)



def source():
    return sha(Path(__file__).read_bytes())+"_"+av.__version__+"_"+cv2.__version__+"_"+np.__version__


def pixel_file(task,tag):
    check(task in CFG["tasks"] and tag in ("new_check","real_check"),"only internal review")
    return PIXELS/f"{task}_{tag}.npz"


def load(task,tag):
    path = pixel_file(task,tag)
    prev = PREV/f"frames_{task}_{tag}.npz"
    with np.load(path,allow_pickle=False) as a, np.load(prev,allow_pickle=False) as b:
        x,area = a["x"],a["area"]
        n = len(b["episode"])
        check(a["source"].item()==source() and a["prev"].item()==digest(prev)
              and np.array_equal(a["conditions"],CONDITIONS) and np.array_equal(x[:,0],b["x"])
              and x.shape==(n,5,3,192) and area.shape==(n,3)
              and np.all((0<=area)&(area<=1)), "pixel provenance")
        validate(x.reshape(-1,3,192),5*n)
        return dict(zip(CONDITIONS,x[:,1:].swapaxes(0,1),strict=True)),dict(
            n=area.size,mean=float(area.mean()),empty=int(np.count_nonzero(area==0)))


def build(task,tag,state):
    dest = pixel_file(task,tag)
    prev = PREV/f"frames_{task}_{tag}.npz"
    check(state["completed"]["pilot"]["outputs"][str(prev)] == digest(prev),"untrusted reference")
    if not dest.exists():
        ids,sizes,base,folder,objects = membership(task,tag)
        ix = rows(sizes,tag)
        frames = ix-(sizes.cumsum()-sizes)+2
        check(len(ix)==len(ids)==len(frames) and np.all((frames>=2)&(frames<=sizes+1)),
              "future margin or episode count")
        xs,areas = [],[]
        with np.load(prev,allow_pickle=False) as ref:
            check(all(np.array_equal(ref[k],val) for k,val in
                      [("rows",ix),("frame",frames),("episode",ids)]),"check list")
            hashes,names,lengths,original = [ref[k] for k in ("sha256","names","lengths","x")]
        for j,i in enumerate(ids):
            part = dest.parent/dest.stem/f"{j}.npz"
            key = source()+digest(prev)+str(hashes[j])
            if not part.exists():
                name,h,buf = video(task,tag,i,base,folder,objects)
                check(hashes[j]==h and names[j]==name and
                      lengths[j]==int(sizes[j])+22+int(tag=="real_check"),"media or clock drift")
                x,area = decode(buf,frames[j:j+1],int(lengths[j]))
                check(np.array_equal(x[0],original[j]),"RGB replay")
                store(part,key=key,x=x,area=area,checksum=sha(x.tobytes()+area.tobytes()))
            with np.load(part,allow_pickle=False) as z:
                x,area = z["x"],z["area"]
                check(z["key"].item()==key and z["checksum"].item()==sha(x.tobytes()+area.tobytes())
                      and np.array_equal(x[0],original[j]),"cache drift")
            xs.append(x)
            areas.append(area)
            if j%20==0:
                print(task,tag,j+1,len(ids),flush=True)
        store(dest,x=np.stack(xs),area=np.stack(areas),conditions=CONDITIONS,
              source=source(),prev=digest(prev))
    print(task,tag,load(task,tag)[1],digest(dest),flush=True)


if __name__=="__main__":
    check(digest(PREV/"state.json")==CFG["state16"] and PIXELS.resolve()==PIXELS,"V1.6 pin")
    state = json.loads((PREV/"state.json").read_bytes())
    PIXELS.mkdir(exist_ok=True,parents=True)
    with (PIXELS/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for task in ("fruit","blocks","buttons"):
            for tag in ("new_check","real_check"):
                build(task,tag,state)
