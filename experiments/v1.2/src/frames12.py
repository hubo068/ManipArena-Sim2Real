"""Causal 100 ms history, and class-free object proposals from current RGB only."""
import argparse
from fractions import Fraction
import io
import json
from pathlib import Path
import time
import numpy as np
import cv2
import av
from frames11 import features, membership, video, store, FOLDERS, SUBSETS, check, sha


def proposals(rgb):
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
    out = np.zeros((12, 16), dtype="f")
    for j, i in enumerate(selected[:12]):
        x, y, w, h, area = stats[i]
        cy, cx = np.s_[y:y+h], np.s_[x:x+w]
        keep = labels[cy,cx] == i
        pix = rgb[cy,cx][keep].astype("f")/255.
        avg = pix.mean(0)
        out[j] = (1, centers[i,0]/160, centers[i,1]/90, w/160, h/90, area/14400,
                  area/(w*h), *avg, *pix.std(0), sat[cy,cx][keep].mean(),
                  min(w,h)/max(w,h), w/(w+h))
    return out.ravel()


def temporal(history):
    check(history.shape == (3,192), "three ordered frames")
    cells = history.reshape(3,48,4)[:,:,:3]
    y = cells @ np.array([.299,.587,.114], dtype="f")
    return np.column_stack((cells.mean(0), y[2]-y[:2].mean(0))).ravel()


def validate(x, n):
    check(x.shape == (n,3,192) and x.dtype == np.float32 and np.isfinite(x).all()
          and x.min() >= -1.00001 and x.max() <= 1.00001, "damaged feature triplet")
    slots = x[:,2].reshape(n,12,16)
    check(np.isin(slots[:,:,0], [0,1]).all() and (slots[slots[:,:,0] == 0] == 0).all(),
          "proposal padding")


def decode(data, indices, length):
    check(len(indices) and 0 <= indices[0] and indices[-1] < length
          and np.all(np.diff(indices) > 0), "unsafe frame request")
    check(indices[0] >= 2, "history before start")
    current = set(indices.tolist())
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
                recent[want] = features(rgb)
                if want in current:
                    history = np.stack([recent[i] for i in (want-2,want-1,want)])
                    results.append(np.stack([history[-1], temporal(history), proposals(rgb)]))
                if len(values) == len(indices):
                    break
    check(len(values) == len(indices), "missing front frame")
    return np.stack(results)


def piece(path, data, indices, length, version, probe):
    key = sha(json.dumps([version, sha(data), length, indices.tolist()]).encode())
    if path.exists() and not probe:
        check(path.resolve() == path, "linked part")
        try:
            with np.load(path, allow_pickle=False) as z:
                x = z["x"]
                check(z["key"].item() == key and z["digest"].item() == sha(x.tobytes()),
                      "stale frame cache")
                validate(x, len(indices))
                return x
        except (OSError, ValueError, KeyError, EOFError):
            path.rename(path.with_suffix(f".{time.time_ns()}.invalid"))
    x = decode(data, indices, length)
    validate(x, len(indices))
    if not probe:
        store(path, x=x, key=key, digest=sha(x.tobytes()))
    return x


def extract(work, task, subset, probe=False):
    from base12 import rows, PREV
    check(task in FOLDERS and subset in SUBSETS and work.resolve() == work, "arguments")
    numbers, sizes, base, folder, objects = membership(task, subset)
    selected = rows(sizes, subset)
    ends = sizes.cumsum()
    check(selected.dtype == np.int64 and selected.ndim == 1 and len(selected)
          and 0 <= selected[0] and selected[-1] < ends[-1] and np.all(np.diff(selected)>0),
          "selection")
    seq = np.searchsorted(ends, selected, side="right")
    frames = selected - (ends-sizes)[seq] + 2
    version = sha(Path(__file__).read_bytes())+"_"+av.__version__+"_"+cv2.__version__+"_"+np.__version__
    output = work/f"frames_{task}_{subset}.npz"
    keys = np.unique(seq)
    names, digests, lengths, features_list = [], [], [], []
    for count,j in enumerate(keys, 1):
        i = numbers[j]
        name, h, buf = video(task, subset, i, base, folder, objects)
        indices = frames[seq == j]
        length = int(sizes[j])+22
        check(indices[-1] <= length-21, "future label margin")
        # Real recordings carry an additional trailing frame. Never request it.
        video_length = length + int(subset == "real_check")
        path = work/"image_parts"/output.stem/f"{j}.npz"
        x = piece(path, buf, indices[:1] if probe else indices, video_length, version, probe)
        if probe:
            print("probe", task, subset, x.shape, flush=True)
            return
        names.append(name)
        digests.append(h)
        lengths.append(video_length)
        features_list.append(x)
        if count % 12 == 0 or count == len(keys):
            print("verified", task, subset, count, "/", len(keys), flush=True)
    out = np.concatenate(features_list)
    validate(out, len(selected))
    with np.load(PREV/output.name, allow_pickle=False) as old:
        for key, value in [("x", out[:,0]), ("rows", selected), ("episode", np.array(numbers)[seq]),
                           ("frame", frames), ("names", names), ("sha256", digests), ("lengths", lengths)]:
            check(np.array_equal(old[key], value), "V1.1 current frame mismatch: "+key)
    store(output, x=out, rows=selected, frame=frames, episode=np.array(numbers)[seq],
          names=names, sha256=digests, lengths=lengths, version=version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("task", choices=FOLDERS)
    parser.add_argument("subset", choices=SUBSETS)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    extract(args.work.resolve(), args.task, args.subset, args.probe)
