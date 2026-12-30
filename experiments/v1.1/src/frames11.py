"""Isolated V1.1 current-frame front camera features. No video may be sampled
until its whole-trajectory assignment, provenance and frame clock are known.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import io
import json
import os
from pathlib import Path
import time

import av
import cv2
import numpy as np
from science10 import FOLDERS, RELEASE, check, population, read, sim_rows, split_ids, verified

PROJECT = Path(__file__).resolve().parents[3]
REAL = "5d8f49f5ea074c4a7f41661d4d97dfca11d555b4"
INPUTS = "4ac99fc5161de5d0d9ce18dbc0f3fb30d4bbbb40e1ff744c9bc59340f3f64dca"
META = dict(blocks="ec033865c0d057f1ad1929e4ea520fca04eeb835af3c393c3181b9bfb5e75e50",
            fruit="afd7299758323845f0e043b06f43c603cf2fc3ff9c3f29b0eec36dbc233293df",
            buttons="f35930459b4b4886a2e559c221c2eef6ea75567cf8f43972dba2eb4cb112f052")
SUBSETS = ("new_fit", "new_check", "real_check")
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def features(rgb):
    """8 x 6 non-overlapping spatial bins. 3 RGB means and luminance contrast."""
    check(rgb.shape == (720, 1280, 3) and rgb.dtype == np.uint8, "front RGB format")
    z = cv2.resize(rgb, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    cells = z.reshape(6, 8, 8, 8, 3).transpose(0, 2, 1, 3, 4)
    y = cells @ np.array([.299, .587, .114], dtype=np.float32)
    return np.concatenate((cells.mean((2, 3)), y.std((2, 3))[..., None]), axis=2).ravel()


def decode(data, indices, length):
    check(len(indices) and 0 <= indices[0] and indices[-1] < length
          and np.all(np.diff(indices) > 0), "unsafe frame request")
    values = []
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
                values.append(features(frame.to_ndarray(format="rgb24")))
                if len(values) == len(indices):
                    break
    check(len(values) == len(indices), "missing front frame")
    return np.stack(values)


def membership(task, subset):
    """Recreate V0.3's ordered cells. The same manifest determines V0.5 offsets."""
    info = read(verified(PROJECT/"v05/data/inputs.json", INPUTS))
    population(PROJECT, info)
    cfg = read(PROJECT/"v03/configs/v03.json")
    paths = read(PROJECT/"configs/v01.json")
    index = read(PROJECT/"v02/data/official_index.json")
    train = split_ids(read(verified(Path(os.path.expandvars(paths["main"])).expanduser()
                                    .resolve()/"artifacts/v01/split.json",
                                    info["references"]["split"]))["partitions"])
    cells, lengths = defaultdict(list), {}
    for j, t in enumerate(FOLDERS):
        cells[t, "real", "all", 0].extend(train if t == "blocks" else range(cfg["counts"]["real"][j]))
        labels = {r["task"]: r["task_index"] for r in sim_rows(PROJECT, index, t, "tasks")}
        for ep in sim_rows(PROJECT, index, t, "episodes"):
            i = ep["episode_index"]
            [label] = ep["tasks"]
            cells[t, "new", "early" if i < cfg["cut"][t] else "late", labels[label]].append(i)
            if t == task:
                lengths[i] = ep["length"]
    tag = []
    for (t, d, _, _), ids in sorted(cells.items()):
        order = sorted(ids, key=lambda i: hashlib.sha256(f"{cfg['seed']}/{t}/{d}/{i}".encode()).digest())
        tag.extend((t, d, i, "check" if k % cfg["check_every"] == 0 else "fit")
                   for k, i in enumerate(order, 1))
    check(sha(json.dumps(tag).encode()) == info["partition"], "episode order")
    numbers = [i for t, d, i, fold in tag if t == task and d+"_"+fold == subset]
    spec = info["sets"][task+"_"+subset]
    with np.load(verified(PROJECT/"v05/cache"/(task+"_"+subset+".npz"), spec["sha256"]),
                 allow_pickle=False) as z:
        sizes = z["sizes"]
    base = Path(os.path.expandvars(paths["base"])).expanduser().resolve()
    if subset == "real_check":
        check(task != "blocks" or set(numbers) <= set(train), "blocked real videos")
        meta = base/"real"/paths["tasks"][task]/"meta/episodes.jsonl"
        lengths = {r["episode_index"]: r["length"] for r in
                   map(json.loads, verified(meta, META[task]).read_bytes().splitlines())}
    check([lengths[i] for i in numbers] == (sizes+22).tolist(), "V0.5 episode path order")
    objects = {p:(n,h) for p,n,h in index["tasks"][FOLDERS[task]]}
    return numbers, sizes, base, paths["tasks"][task], objects


def video(task, subset, i, base, folder, objects):
    relative = f"videos/chunk-000/observation.images.faceImg/episode_{i:06d}.mp4"
    if subset == "real_check":
        name = "real/"+folder+"/"+relative
        p = base/name
        stamp = base/".cache/huggingface/download"/(name+".metadata")
        check(stamp.resolve() == stamp, "linked metadata")
        revision, expected = stamp.read_text().splitlines()[:2]
        check(revision == REAL, "real camera revision")
    else:
        name = "sim/"+FOLDERS[task]+"/"+relative
        p = PROJECT/"v02/raw"/RELEASE/name
        n, expected = objects[name]
    check(p.resolve() == p, "linked camera")
    data = p.read_bytes()
    actual = sha(data)
    if subset == "real_check":
        check(expected == actual, "real camera digest")
    else:
        ptr = f"version https://git-lfs.github.com/spec/v1\noid sha256:{actual}\nsize {n}\n".encode()
        check(len(data) == n and any(hashlib.sha1(f"blob {len(a)}\0".encode()+a).hexdigest()
                                     == expected for a in (ptr, data)), "simulation camera object")
    return name, actual, data


def store(path, **fields):
    check(path.resolve() == path, "linked cache")
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(f".{time.time_ns()}.part")
    with temp.open("xb") as f:
        np.savez(f, **fields)
    temp.replace(path)


def validate(x, n):
    check(x.shape == (n,192) and x.dtype == np.float32 and np.isfinite(x).all()
          and x.min() >= 0 and x.max() <= 1.00001, "invalid image features")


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
    from base11 import rows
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
