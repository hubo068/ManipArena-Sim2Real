"""Compare two front-camera resizes on exactly the frozen V0.1/V0.2 visual sample.

Run after download --check, profile, compare and verify. Only aggregate statistics
are published. --self-test uses synthetic frames, with no filesystem data inputs.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import cv2
import numpy as np
from scipy.spatial.distance import jensenshannon

from baseline02 import REV, group, read_v01
from profile02 import FRACTIONS, NEW, TASKS, check, load, paths, table_path, video_path
from tables02 import DATA, ROOT, V01, inputs, validate

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
CAM = "faceImg"
METRICS = ("gray", "sat", "edges_percent")
DOMAINS = ("real", "old", "new")
PAIRS = (("old", "real"), ("new", "real"), ("new", "old"))
MODES = ("stretch", "aspect")


def aspect_size(w, h):
    scale = 320 / max(w, h)
    return max(1, round(w * scale)), max(1, round(h * scale))


def features(rgb, size):
    image = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    y = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    edges = (cv2.Canny(y, 50, 150) > 0).mean() * 100
    hs = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    gray = cv2.calcHist([y], [0], None, [32], [0, 256])
    # Normalize each image separately. Equal weight for each progress point and episode.
    return np.r_[y.mean(), hsv[:, :, 1].mean(), edges,
                 hs.flatten() / hs.sum(), gray.flatten() / gray.sum()]


def divergences(a, b):
    return {name: float(jensenshannon(a[sl], b[sl], base=2) ** 2)
            for name, sl in (("hs_jsd_bits", slice(3, -32)), ("gray_jsd_bits", slice(-32, None)))}


def compare(vectors):
    means = {d: dict(zip(METRICS, vectors[d][:3].tolist())) for d in DOMAINS}
    gaps = {}
    for a, b in PAIRS:
        delta = (vectors[a][:3] - vectors[b][:3]).tolist()
        gaps[a + "_minus_" + b] = {**dict(zip(METRICS, delta)), **divergences(vectors[a], vectors[b])}
    return {"means": means, "contrasts": gaps}


def measure(frames, fps, targets):
    """Select each absolute PTS once. Do not subtract the first decoded timestamp."""
    check(np.isfinite(fps) and fps > 0 and len(targets) == len(FRACTIONS)
          and np.isfinite(targets).all() and (np.diff(targets) > 0).all(), "invalid target clock")
    values, errors = [], []
    previous = -np.inf
    for frame in frames:
        if frame.pts is None:
            continue
        pts = frame.time
        check(pts > previous, "duplicate or nonmonotone decoded PTS")
        previous = pts
        err = pts - targets[len(values)]
        if err < -.5 / fps:
            continue
        check(abs(err) < .5 / fps, "sample did not match absolute PTS within half a frame")
        rgb = frame.to_ndarray(format="rgb24")
        h, w = rgb.shape[:2]
        size = aspect_size(w, h)
        stretched = features(rgb, (320, 240))
        proportional = features(rgb, size) if size != (320, 240) else stretched
        values.append([stretched, proportional])
        errors.append(abs(err))
        if len(values) == len(targets):
            break
    check(len(values) == len(targets), "short video")
    return np.asarray(values), float(max(errors))


def one_video(path, targets):
    import av
    with path.open("rb") as handle, av.open(handle, format="mp4") as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        w, h = stream.width, stream.height
        aw, ah = aspect_size(w, h)
        observations, err = measure(container.decode(stream), float(stream.average_rate), targets)
        return observations, err, f"{w}x{h} -> {aw}x{ah}"


def new_inputs(task, ep, allowed):
    import pyarrow.parquet as pq
    root = ROOT / "raw" / NEW / "sim" / task
    table, video = root / table_path(ep), root / video_path(CAM, ep)
    for path in (table, video):
        check(path in allowed and path.resolve() == path and path.stat().st_size == allowed[path],
              "invalid new simulation input")
    with table.open("rb") as f:
        tbl = pq.ParquetFile(f).read(columns=["episode_index", "timestamp"], use_threads=False)
    t = tbl["timestamp"].to_numpy().astype(float)
    check((tbl["episode_index"].to_numpy() == ep).all() and len(t) > 1
          and np.isfinite(t).all() and (np.diff(t) > 0).all(), "invalid new simulation clock")
    return video, [t[round((len(t) - 1) * r)] for r in FRACTIONS]


def run():
    episodes, _, archived, manifest = read_v01(V01)
    profile, old, rows = inputs()
    gaps = validate(profile, old, rows)
    allowed = paths(load(ROOT / "configs/v02.json"), load(DATA / "official_index.json"))
    # Boundary is imported only for the real run. Never enumerate a raw data directory.
    sys.path.insert(0, str(ROOT.parent / "src"))
    from common import Boundary
    boundary = Boundary()
    for key, ids in manifest["episodes"].items():
        check(key.endswith("_train") and set(ids) <= boundary.allowed[key], "non-training sample")
    blocks = set(manifest["episodes"]["blocks_real_train"])
    check(blocks.isdisjoint(boundary.groups["test"] + boundary.groups["val"]), "held-out sample")
    result = dict(revisions={"old": REV, "new": NEW}, camera=CAM, progress=list(FRACTIONS),
                  resize={"stretch": "320x240", "aspect": "long side 320, no crop or padding"},
                  interpolation="INTER_AREA", edge_units="percent, differences in percentage points",
                  histograms="32 gray bins, 18x8 HS bins; equal frames within equal-weight episodes",
                  jsd="base 2 divergence between domain mean normalized histograms",
                  clips_per_domain_task=24, frames_per_clip=len(FRACTIONS), tasks={})
    for task, alias in TASKS.items():
        profile_task = profile["tasks"][task]
        camera = profile_task["cameras"][CAM]
        gap = gaps[alias, CAM]
        domains, qc = {}, {}
        for domain in DOMAINS:
            if domain == "new":
                ids = profile_task["sampled_episodes"]
                reference = np.asarray(camera["sample_means"])[:, [0, 2, 3]]
            else:
                key = group(alias, "real" if domain == "real" else "sim")
                ids = manifest["episodes"][key]
                reference = np.asarray([[[r[m] for m in ("gray", "sat", "edges")] for r in clip]
                                        for clip in archived[key, CAM]])
            clips, sizes, errors = [], Counter(), []
            for ep in ids:
                if domain == "new":
                    path, targets = new_inputs(task, ep, allowed)
                else:
                    path = boundary.path(key, ep, CAM)
                    n = int(episodes[key][ep]["frames"])
                    targets = [round((n - 1) * r) / 20 for r in FRACTIONS]
                values, error, size = one_video(path, targets)
                clips.append(values)
                sizes[size] += 1
                errors.append(error)
            x = np.asarray(clips)
            check(x.shape == (24, 4, 2, 179) and np.isfinite(x).all(), "bad visual sample")
            stretch = x[:, :, 0, :3]
            if domain == "new":
                check(np.allclose(stretch.mean(0), np.asarray(camera["mean_by_progress"])[:, [0, 2, 3]],
                                  atol=1e-7, rtol=0), "new progress means changed")
                residual = stretch.mean(1) - reference
            else:
                residual = stretch - reference
            check(np.abs(residual).max() < 1e-7, (alias, domain, "stretch reference mismatch"))
            domains[domain] = x.mean(1).mean(0)
            qc[domain] = dict(resize_counts=dict(sizes), max_abs_pts_error_s=max(errors),
                              max_abs_stretch_error=float(np.abs(residual).max()))
            print(alias, domain, len(ids), "front videos verified", flush=True)
        task_result = {mode: compare({d: domains[d][i] for d in DOMAINS})
                       for i, mode in enumerate(MODES)}
        before = task_result["stretch"]
        for name in ("hs_jsd_bits", "gray_jsd_bits"):
            check(abs(before["contrasts"]["old_minus_real"][name] - float(gap[name])) < 1e-7,
                  (alias, name, "V0.1 histogram mismatch"))
        for domain, col in (("real", "real"), ("old", "sim")):
            for metric, field in zip(METRICS, ("gray", "sat", "edges")):
                check(abs(before["means"][domain][metric] - float(gap[field + "_" + col])) < 5.01e-6,
                      "V0.1 table mismatch")
        task_result["aspect_minus_stretch"] = {
            field: {row: {metric: task_result["aspect"][field][row][metric] - value
                          for metric, value in vals.items()} for row, vals in group_rows.items()}
            for field, group_rows in before.items()}
        task_result["checks"] = qc
        result["tasks"][alias] = task_result
    target = DATA / "aspect02.json"
    check(target.resolve() == target, "linked output")
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=DATA, delete=False) as f:
        f.write(json.dumps(result, allow_nan=False, indent=2) + "\n")
    Path(f.name).replace(target)
    print("OK 216 front videos, 864 sampled frames, V0.1 and V0.2 stretch controls reproduced")


def self_test():
    from profile02 import visual
    check(aspect_size(1280, 720) == (320, 180) and aspect_size(640, 480) == (320, 240)
          and aspect_size(240, 320) == (240, 320), "aspect dimensions")
    image = np.random.default_rng(1).integers(0, 256, (360, 640, 3), dtype=np.uint8)
    original = np.asarray(visual(image))[[0, 2, 3]]

    class Frame:
        def __init__(self, i):
            self.pts, self.time = i, i / 20

        def to_ndarray(self, format):
            check(format == "rgb24", "RGB conversion")
            return image

    targets = [0., .15, .3, .45]
    x, err = measure(map(Frame, range(10)), 20, targets)
    check(err == 0 and np.allclose(x[:, 0, :3], original)
          and np.allclose(x[:, 1], features(image, (320, 180))), "two resizes and PTS")
    try:
        measure(map(Frame, range(1, 11)), 20, targets)
    except ValueError as exc:
        check("absolute PTS" in str(exc), "unexpected failure")
    else:
        raise AssertionError("offset hidden")
    black = features(np.zeros_like(image), (320, 240))
    red = features(np.full_like(image, (255, 0, 0)), (320, 180))
    q = compare({"real": black, "old": red, "new": black})["contrasts"]
    for key in ("gray_jsd_bits", "hs_jsd_bits"):
        check(np.isclose(q["old_minus_real"][key], 1.) and q["new_minus_real"][key] == 0.,
              "JSD in bits")
    print("OK synthetic geometry, absolute timestamps, stretch and histogram controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        run()
