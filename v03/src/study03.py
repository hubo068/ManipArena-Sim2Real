"""One validated, read-only stream of complete episodes for the V0.3 experiments."""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import importlib
from functools import lru_cache

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CFG = json.loads((ROOT / "configs/v03.json").read_text())
TASKS = ("blocks", "fruit", "buttons")
MODULES = ("coords", "jaw", "clock", "sampling", "wrist", "aperture")


@dataclass(frozen=True)
class Episode:
    task: str
    domain: str
    number: int
    order: int
    segment: str
    s: np.ndarray
    fold: str = ""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(key, obj):
    target = DATA / (key + ".json")
    part = target.with_suffix(".tmp")
    require(target.resolve() == target and part.resolve() == part, "linked output")
    part.write_text(json.dumps(obj, indent=2, allow_nan=False,
                               default=lambda v: v.tolist()) + "\n", encoding="utf8")
    part.replace(target)


def allocate(episodes):
    """Sort by a precommitted digest within cells, hold every fifth trajectory for checks."""
    from dataclasses import replace
    cells = defaultdict(list)
    for e in episodes:
        cells[e.task, e.domain, e.segment, e.order].append(e)
    result = []
    for key, rows in sorted(cells.items()):
        def rank(e):
            return hashlib.sha256(f"{CFG['seed']}/{e.task}/{e.domain}/{e.number}".encode()).digest()
        require(len(rows) >= CFG["check_every"], "undersized cell")
        for i, e in enumerate(sorted(rows, key=rank), 1):
            fold = "check" if i % CFG["check_every"] == 0 else "fit"
            result.append(replace(e, fold=fold))
    return result


def unpack(buf, task, domain, number):
    t = pq.ParquetFile(BytesIO(buf)).read(use_threads=False)
    n = len(t)
    col = lambda k: t[k].to_numpy()
    require(n > 5 and np.all(col("episode_index") == number)
            and np.array_equal(col("frame_index"), np.arange(n)), "row or episode index")
    require(np.max(np.abs(col("timestamp") - np.arange(n)/CFG["record_hz"])) < 1e-5, "clock")
    ids = np.unique(col("task_index"))
    require(len(ids) == 1, "task index changed")
    order = int(ids[0])
    require(0 <= order < (11 if task == "buttons" and domain == "new" else 1), "label")
    state, action = [np.stack(col(k)) for k in ("observation.state", "action")]
    width = 56 if domain == "real" else 28
    require(state.shape == action.shape == (n, width) and np.isfinite(state).all()
            and np.isfinite(action).all() and np.array_equal(state[1:], action[:-1]), "data contract")
    # Real joint position starts at 14 (left) and 35 (right). No speed/current as targets.
    s = (state[:, np.r_[0:21, 35:42]] if domain == "real" else state).astype(float)
    require(np.array_equal(s[:, [6, 13]], s[:, [20, 27]]), "jaw redundancy")
    s.flags.writeable = False
    segment = "all" if domain == "real" else ("early" if number < CFG["cut"][task] else "late")
    return Episode(task, domain, number, order, segment, s)


def load_data():
    from common import Boundary, OUT
    import profile02 as v2
    from download02 import valid, index, cfg
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    boundary = Boundary()
    sizes = v2.paths(cfg, index)
    prior = v2.load(v2.DATA / "on_disk.json")
    require(prior["revision"] == v2.NEW and prior["counts"] == {"verified_existing": 6660}
            and prior["verified_bytes"] == sum(sizes.values()), "V0.2 integrity check")
    with (OUT / "episodes.csv").open() as f:
        ref = {(r["key"], int(r["episode"])): r["sha256"] for r in csv.DictReader(f)
               if r["key"].endswith("_train") and "_real_" in r["key"]}
    episodes = []
    for j, task in enumerate(TASKS):
        group = task + ("_real_train" if task == "blocks" else "_real_official_train")
        ids = boundary.allowed[group]
        require(len(ids) == CFG["counts"]["real"][j], "real counts")
        if task == "blocks":
            require(ids == set(boundary.groups["train"]) and
                    ids.isdisjoint(boundary.groups["val"] + boundary.groups["test"]), "blocked partition")
        for i in sorted(ids):
            data = boundary.path(group, i).read_bytes()
            require(hashlib.sha256(data).hexdigest() == ref[group, i], "real table changed")
            episodes.append(unpack(data, task, "real", i))
        folder = next(k for k, v in v2.TASKS.items() if v == task)
        obj = {p: (size, h) for p, size, h in index["tasks"][folder]}
        for i in range(CFG["counts"]["new"][j]):
            name = "sim/" + folder + "/" + v2.table_path(i)
            file = v2.ROOT / "raw" / v2.NEW / name
            require(file.resolve() == file and file in sizes, "unexpected simulation file")
            data = file.read_bytes()
            require(valid(data, *obj[name]), "simulation table changed")
            episodes.append(unpack(data, task, "new", i))
        print("checked", task, "real train and V0.2")
    episodes = allocate(episodes)
    seen = set()
    rows = defaultdict(lambda: [0, 0])
    for e in episodes:
        sig = hashlib.sha256(e.s.tobytes()).digest()
        require(sig not in seen, "duplicated state trajectory")
        seen.add(sig)
        r = rows[e.task + "_" + e.domain + "_" + e.fold]
        r[0] += 1
        r[1] += len(e.s)
    require(len(seen) == 3206 and sum(r[1] for r in rows.values()) == 1767177, "row totals")
    tag = json.dumps([(e.task, e.domain, e.number, e.fold) for e in episodes])
    stamp = hashlib.sha256(tag.encode()).hexdigest()
    save("scope", dict(partition_sha256=stamp, counts=rows, references=boundary.hashes,
                       sim=v2.NEW, rows="episodes, frames"))
    print("checked folds", stamp, dict(rows))
    return episodes, stamp


@lru_cache(maxsize=1)
def wrist_sources():
    from common import Boundary
    from download02 import index
    return Boundary(), {p: (n, h) for files in index["tasks"].values() for p, n, h in files}


def wrist_path(e, side):
    import profile02 as v2
    from download02 import valid
    require(side in ("left", "right") and e.task in TASKS, "unexpected camera")
    boundary, sim = wrist_sources()
    if e.domain == "real":
        key = e.task + ("_real_train" if e.task == "blocks" else "_real_official_train")
        p = boundary.path(key, e.number, side+"Img")
        require(p.is_file(), "missing training video")
        return p
    require(e.domain == "new" and type(e.number) is int, "unknown wrist source")
    folder = next(k for k, v in v2.TASKS.items() if v == e.task)
    rel = "sim/" + folder + "/" + v2.video_path(side+"Img", e.number)
    p = v2.ROOT / "raw" / v2.NEW / rel
    require(rel in sim and p.resolve() == p and valid(p.read_bytes(), *sim[rel]), "video integrity")
    return p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("modules", nargs="*")
    names = parser.parse_args().modules or MODULES
    require(set(names) <= set(MODULES), "unknown analysis")
    episodes, stamp = load_data()
    for key in names:
        output = importlib.import_module(key + "03").run(episodes)
        save(key, dict(partition_sha256=stamp, result=output))
        print("OK", key)


if __name__ == "__main__":
    main()
