"""Freeze observations before scoring; no future labels are in the input JSONL."""
import json
import numpy as np
from base10 import CFG, DATA, ROOT, CONFIG, cache, check, digest, publish, save, read, upstream, stamp
from loop09 import select
from control10 import SCHEMES
from train05 import setup


def lines(a):
    return "".join(json.dumps(x, separators=(",", ":"), allow_nan=False)+"\n" for x in a)


def branch_id(t, seed, i, case, mode):
    return f"{t}_{seed}_{i:03d}_{case}_{mode}"


def coordinates(t, z):
    sizes = z["sizes"]
    rng = np.random.default_rng([CFG["other_seed"], CFG["tasks"][t]])
    first = select(sizes)
    sign = rng.choice([-1, 1], len(first))
    result = []
    for i, (a, n, main) in enumerate(zip(sizes.cumsum()-sizes, sizes, first)):
        alt = np.arange(a, a+n-20)
        second = rng.choice(alt[np.abs(alt-main) >= 21])
        obs = {}
        for label, j in (("main", main), ("other", second)):
            obs[label] = dict(row=int(j), x=z["x"][j].tolist(), start=z["start"][j].tolist())
        result.append(dict(id=f"{t}_{i:03d}", task=t, index=i, sign=int(sign[i]), **obs))
    return result


def expected(obs):
    return [branch_id(o["task"], seed, o["index"], k, m) for o in obs
            for seed in CFG["seeds"] for k, ms in CFG["cases"].items() for m in ms]


def frozen():
    doc = read(DATA/"frozen.json")
    check(doc["config"] == digest(CONFIG) and doc["src"] == stamp("freeze", "control")
          and doc["protocol"] == digest(ROOT/"PROTOCOL.md"), "manifest mismatch")
    for path, h in doc["hash"].items():
        check(digest(DATA/path) == h, "frozen input "+path)
    return doc


def main():
    setup()
    meta, old = upstream()
    check(list(SCHEMES) == CFG["modes"], "methods")
    obs = []
    for t, n in CFG["tasks"].items():
        a = coordinates(t, cache(t, CFG["score"], meta))
        check(len(a) == n, "trajectory count")
        obs.extend(a)
    ids = expected(obs)
    check(len(set(ids)) == len(ids) == 38808, "branch count")
    files = {"input.jsonl": lines(obs), "expected.json": json.dumps(ids)+"\n"}
    if (DATA/"frozen.json").exists():
        frozen()
        for f, s in files.items():
            check((DATA/f).read_text() == s, "freeze repeat")
    else:
        for f, s in files.items():
            publish(DATA/f, s)
        save(DATA/"frozen.json", dict(run_id=CFG["run"], n=len(obs), branches=len(ids),
             src=stamp("freeze", "control"), config=digest(CONFIG), protocol=digest(ROOT/"PROTOCOL.md"),
             hash={f: digest(DATA/f) for f in files}))
    print("frozen", len(obs), len(ids), digest(DATA/"input.jsonl"))


if __name__ == "__main__":
    main()
