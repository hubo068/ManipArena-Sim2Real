"""Describe motion by the pre-existing file-size cuts and by named button order.

Follows the V0.1 convention for path and step length. No evaluation or fitting.
Read only fixed simulation tables, their metadata, and the verified training baseline.
"""
import argparse
import csv
from contextlib import nullcontext
from io import BytesIO
import json
from pathlib import Path
import re
from statistics import median
import tempfile
from zipfile import ZipFile

import numpy as np

from baseline02 import REV, group
from metadata02 import summarize
import numeric02
from profile02 import DATA, META, NEW, ROOT, TASKS, check, table_path
import profile02

COLORS = re.compile(r"\b(blue|pink|green|yellow)\b", re.I)


def order(text):
    result = [x.lower() for x in COLORS.findall(text)]
    check(len(result) == len(set(result)) == 3, "unrecognized button sequence")
    return "-".join(result)


def aggregate(rows):
    check(len(rows) > 0, "empty group")
    s = [r[0] for r in rows]
    path = np.stack([r[1] for r in rows])
    motion = np.concatenate([r[2] for r in rows])
    lag = np.concatenate([r[3] for r in rows])
    return dict(n=len(rows), seconds=float(median(s)), range_s=[min(s), max(s)],
                median_path_m=np.median(path, axis=0).tolist(),
                median_total_path_m=float(np.median(path.sum(1))),
                step_p95=np.percentile(motion, 95, axis=0).tolist(),
                shift_p95_mm=float(np.percentile(lag, 95)),
                over10_pct=float(100*(lag > 10).mean()))


def simulated_groups(name, read):
    import pyarrow.parquet as pq
    meta = {f: read(f"sim/{name}/meta/{f}") for f in META}
    checks = summarize(name, meta)
    eps = list(map(json.loads, meta["episodes.jsonl"].splitlines()))
    labels = {x["task_index"]: x for x in map(json.loads, meta["tasks.jsonl"].splitlines())}
    cut = checks["file_size_cut"]["first_later_index"]
    records, groups = [], {}
    for i, e in enumerate(eps):
        table = pq.read_table(BytesIO(read(f"sim/{name}/{table_path(i)}")), use_threads=False)
        key, t, s, _ = profile02.check_table(table, i, e, labels)
        check(abs(t - np.arange(len(t))/20).max() < .025, "not a 20 Hz recording")
        path, steps = profile02.motion(s)
        row = (len(t)/20, path, steps, numeric02.advance(s))
        records.append(row)
        if TASKS[name] == "buttons":
            code = order(labels[key]["task"])
            groups.setdefault(code, []).append(row[0])
    result = dict(cut=cut, before=aggregate(records[:cut]), after=aggregate(records[cut:]))
    if groups:
        result["orders"] = {k: dict(n=len(a), seconds=median(a)) for k, a in groups.items()}
    return result, groups


def button_reference(new):
    from hashlib import sha256
    prior = ROOT.parent / "data/v01"
    expected = json.loads((DATA / "comparison.json").read_bytes())["reference_hashes"]
    for name in ("inventory.json", "episodes.csv"):
        check(sha256((prior / name).read_bytes()).hexdigest() == expected[name], "reference changed")
    labels = json.loads((prior / "inventory.json").read_bytes())["sources"]["buttons_sim"]
    check(labels["revision"] == REV, "old release mismatch")
    orders = {r["task_index"]: order(r["task"]) for r in labels["tasks"]}
    values = {key: [] for key in orders.values()}
    with (prior / "episodes.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["key"] == group("buttons", "sim"):
                values[orders[int(row["task_id"])]].append(int(row["frames"])/20)
    check(sum(map(len, values.values())) == 60 and set(values) <= set(new), "old instructions")
    shared = [x for code in values for x in new[code]]
    return dict(old={k: dict(n=len(v), seconds=median(v)) for k, v in values.items()},
                new_shared_n=len(shared), new_shared_median_s=median(shared))


def run(preview):
    profile02.np = numeric02.np = np
    entries = numeric02.manifest()
    output = dict(new=NEW, old=REV, tasks={})
    if preview:
        check(numeric02.BUNDLE.resolve() == numeric02.BUNDLE, "linked archive")
    with (ZipFile(numeric02.BUNDLE) if preview else nullcontext()) as archive:
        if preview:
            paths = archive.namelist()
            check(len(paths) == len(entries) and set(paths) == entries.keys(), "unexpected file")
        for name, short in TASKS.items():
            result, orders = simulated_groups(name, lambda path: numeric02.content(archive, path, entries))
            output["tasks"][short] = result
            if short == "buttons":
                output["shared_orders"] = button_reference(orders)
            print(short, result["cut"], result["before"]["seconds"], result["after"]["seconds"])
    body = json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    interim = DATA / "groups_preview02.json"
    target = interim if preview else DATA / "groups02.json"
    if not preview and interim.exists():
        check(json.loads(body) == json.loads(interim.read_bytes()), "group statistics changed")
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=DATA, delete=False) as f:
        f.write(body)
    Path(f.name).replace(target)
    print("OK", target.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-bundle", action="store_true")
    run(parser.parse_args().from_bundle)
