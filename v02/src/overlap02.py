"""Check if a new Parquet encoding masks exact reuse of old simulated motion."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from profile02 import DATA, ROOT, TASKS, check, table_path, NEW
from tables02 import SIZE, inputs, validate


def fingerprint(state, action):
    """Ignore storage encoding, task ID, episode number, and floating point signed zero."""
    out = []
    for arr in (state, action):
        x = np.array(arr, dtype="<f8", order="C", copy=True)
        check(x.ndim == 2 and x.shape == state.shape and x.shape[1] == 28
              and len(x) > 1 and np.isfinite(x).all(), "bad state/action")
        x[x == 0] = 0.
        out.append(x)
    return tuple(sha256(np.ascontiguousarray(arr).tobytes()).digest()
                 for arr in (out[0][:, :14], out[0], np.stack(out, axis=1)))


def compare(a, b):
    ca, cb = Counter(a), Counter(b)
    return dict(distinct_old=len(ca), distinct_new=len(cb),
                old_found=sum(ca[k] for k in ca.keys() & cb.keys()),
                new_found=sum(cb[k] for k in ca.keys() & cb.keys()),
                same_number=sum(x == y for x, y in zip(a, b)))


def scan(base, version, task, n, manifest):
    import pyarrow.parquet as pq
    from download02 import valid
    cols = ["observation.state", "action"]
    fingerprints = []
    for i in range(n):
        rel = f"sim/{task}/{table_path(i)}"
        src = base / rel
        check(src.resolve() == src, "linked input")
        data = src.read_bytes()
        check(valid(data, *manifest[version, rel]), "version or digest mismatch")
        tbl = pq.read_table(BytesIO(data), columns=cols, use_threads=False)
        fingerprints.append(fingerprint(*(np.stack(tbl[c].to_numpy()) for c in cols)))
    return list(zip(*fingerprints))


def audit(old_only):
    if not old_only:
        validate(*inputs())
    cfg = json.loads((ROOT / "configs/v02.json").read_text())
    original = Path(os.environ.get("MANIPARENA_DATA") or cfg["raw"]).resolve()
    with (DATA / "manifest.csv").open(encoding="utf8") as f:
        manifest = {(r["version"], r["path"]): (int(r["bytes"]), r["git_oid"])
                    for r in csv.DictReader(f) if r["group"] == "table"}
    check(len(manifest) == 1822, "unexpected table manifest")
    out = {}
    for task, label in TASKS.items():
        _, m, n = SIZE[label]
        a = scan(original, "old", task, m, manifest)
        print(label, "old episodes", m, "distinct EE/state/state+action", [len(set(x)) for x in a])
        if old_only:
            continue
        b = scan(ROOT / "raw" / NEW, "new", task, n, manifest)
        out[task] = dict(zip(("ee", "state", "state_action"),
                            [compare(x, y) for x, y in zip(a, b)]))
        print(label, out[task])
    if not old_only:
        with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=DATA, delete=False) as f:
            json.dump(dict(old=cfg["old"], new=NEW, tasks=out), f, indent=2)
        Path(f.name).replace(DATA / "overlap02.json")


def self_test():
    state = np.zeros((6, 28), dtype=np.float32)
    act = state.copy()
    x = fingerprint(state, act)
    state[1, 0] = -0.
    check(x == fingerprint(state.astype(float), act), "representation")
    act[1, 1] = 1.
    y = fingerprint(state, act)
    check(x[:2] == y[:2] and x[2] != y[2], "action")
    state[2, 26] = 1.
    z = fingerprint(state, act)
    check(y[0] == z[0] and y[1] != z[1], "joints")
    check(compare([1, 2, 3], [2, 1, 1, 4]) == dict(distinct_old=3, distinct_new=3,
          old_found=2, new_found=3, same_number=0), "reordering")
    print("OK simulation-only content comparison, duplicate and reordered episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--old-only", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        audit(args.old_only)
