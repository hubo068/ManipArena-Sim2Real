"""Prepare a fixed review panel before annotation. Only authorized fruit check clips."""
import io
from fractions import Fraction
import json
from pathlib import Path
import av
import numpy as np
import cv2
from frames11 import features, membership, video, store, sha
from frames12 import temporal, proposals
from base17 import ROOT, check, digest, rows
from base11 import midpoint
import fcntl

PREV = ROOT/".sim-work/runs/sim17_matched_01"
CACHE = ROOT/".sim-work/cache/sim18_semantic_01"
STATE = "6173ebf94b44952f04ea1efd03df5137254efd0dcaf57129646aee2747cd9789"
TAGS = {"sim":"new_check","real":"real_check"}


def decode(data, indices, length):
    check(len(indices) and 0 <= indices[0] and indices[-1] < length
          and np.all(np.diff(indices) > 0), "unsafe frame request")
    check(indices[0] >= 2, "history before start")
    check(len(indices) == 1, "one evaluation origin per trajectory")
    indices = np.unique(indices[:,None] + [-2,-1,0])
    values, results = [], []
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
                results.append(rgb)
                if len(values)==3:
                    break
    check(len(values) == 3, "incomplete causal history")
    return np.stack(results)




def encode(rgb):
    history = np.stack([features(r) for r in rgb])
    return np.stack([history[-1],temporal(history),proposals(rgb[-1])])


def panel(dom,state):
    tag = TAGS[dom]
    ids,sizes,base,folder,objects = membership("fruit",tag)
    ix = rows(sizes,tag)
    frames = ix-(sizes.cumsum()-sizes)+2
    ref = PREV/f"frames_fruit_{tag}.npz"
    check(state["completed"]["pilot"]["outputs"][str(ref)]==digest(ref),"V17 media")
    with np.load(ref,allow_pickle=False) as z:
        check(all(np.array_equal(z[k],v) for k,v in [("episode",ids),("frame",frames),("rows",ix)]),
              "review roster")
        names,hashes,lengths,original = [z[k] for k in ("names","sha256","lengths","x")]
    canvas = np.zeros((720,1280,3),np.uint8)
    for j,i in enumerate(midpoint(len(ix),32)):
        dst = CACHE/f"{dom}_{j}.npz"
        if not dst.exists():
            name,h,buf = video("fruit",tag,ids[i],base,folder,objects)
            check(name==names[i] and h==hashes[i] and 2<=frames[i]<=sizes[i]+1,"wrong clip")
            rgb = decode(buf,frames[i:i+1],int(lengths[i]))
            check(np.array_equal(encode(rgb),original[i]),"original features")
            store(dst,rgb=rgb,anchor=i,video=h,key=sha(rgb.tobytes()))
        with np.load(dst,allow_pickle=False) as z:
            rgb = z["rgb"]
            check(z["key"].item()==sha(rgb.tobytes()) and z["video"].item()==hashes[i]
                  and z["anchor"].item()==i,"stale part")
        x,y = j%4*320,j%16//4*180
        tile = cv2.resize(rgb[-1],(320,180),interpolation=cv2.INTER_AREA)
        canvas[y:y+180,x:x+320] = tile
        if j%16==15:
            check(cv2.imwrite(str(CACHE/f"{dom}{j//16}.jpg"),canvas[:,:,::-1],
                              [cv2.IMWRITE_JPEG_QUALITY,97]),"contact sheet")
            print(dom,j+1)


if __name__=="__main__":
    check(digest(PREV/"state.json")==STATE and CACHE.resolve()==CACHE,"scope")
    CACHE.mkdir(exist_ok=True,parents=True)
    with (CACHE/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for dom in TAGS:
            panel(dom,json.loads((PREV/"state.json").read_bytes()))
