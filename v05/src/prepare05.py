"""Assemble only simulation-fit, simulation-check and both real training-range folds."""
import numpy as np
from base05 import CACHE, DATA, ROOT, CFG, CONFIG, check, digest, read, save
from features05 import build


def scales(task, z, frozen):
    x, y = z["x"], z["y"]
    xm = x.mean(0, dtype=float)
    xs = x.std(0, dtype=float)
    ym = y.mean(0, dtype=float)
    ys = y.std(0, dtype=float)
    # Consistent scales for both arms and horizons at near-zero excitation.
    floor = np.array(([CFG["xyz_floor_m"]]*3+[CFG["rot_floor_rad"]]*3+[CFG["jaw_floor"]])*2)
    xs = np.maximum(xs, np.r_[floor, np.full(12, .01), floor, np.full(12, .002)])
    ys = np.maximum(ys, np.tile(floor, 4))
    if task == "blocks":
        # Retain the original real train-only normalization for the 14 common
        # absolute channels. No new estimator sees a real row.
        xm[:14], xs[:14] = frozen["mean"], frozen["std"]
    check(np.all(xs > 0) and np.all(ys > 0), "normalization")
    r = x[:, [6, 13]] - z["start"]
    rm, rs = r.mean(0, dtype=float), np.maximum(r.std(0, dtype=float), CFG["jaw_floor"])
    return {k: a.astype(np.float32) for k, a in
            dict(xm=xm, xs=xs, ym=ym, ys=ys, rm=rm, rs=rs).items()}


def assemble(episodes, task, subset, frozen):
    allowed = {"new_fit", *CFG["evaluation"]}
    check(subset in allowed, "only simulation fit and internal checks")
    domain, fold = subset.split("_")
    rows = [e for e in episodes if (e.task, e.domain, e.fold) == (task, domain, fold)]
    check(rows and len({e.number for e in rows}) == len(rows), "invalid membership")
    z = dict(sizes=np.array([len(e.s)-22 for e in rows], dtype=np.int64),
             early=np.array([e.segment == "early" for e in rows], bool))
    n = int(z["sizes"].sum())
    check(z["sizes"].min() > 0, "short episode")
    for key in ("x", "start", "y"):
        z[key] = np.empty((n, {"x": 52, "start": 2, "y": 56}[key]), np.float32)
    offset = 0
    for size, ep in zip(z["sizes"], rows):
        b = build(ep.s, domain)
        for k in ("x", "start", "y"):
            z[k][offset:offset+size] = b[k]
        offset += size
    check(offset == n and all(np.isfinite(v).all() for v in z.values()), "window integrity")
    if subset == "new_fit":
        z.update(scales(task, z, frozen))
    name = task+"_"+subset
    target = CACHE/(name+".npz")
    tmp = target.with_suffix(".part")
    check(tmp.resolve() == tmp and target.resolve() == target, "linked cache")
    with tmp.open("wb") as f:
        np.savez(f, **z)
    tmp.replace(target)
    print("assembled", name, len(rows), n)
    return name, dict(episodes=len(rows), windows=n, sha256=digest(target))


def main():
    import study03
    from common import Boundary
    ref = read(ROOT.parent/"v03/data/scope.json")
    check(ref["partition_sha256"] == CFG["partition_sha256"], "V0.3 partition changed")
    # V0.3's loader also emits a scope file. Redirect it into this run.
    study03.DATA = DATA
    episodes, stamp = study03.load_data()
    check(stamp == CFG["partition_sha256"] and read(DATA/"scope.json") == ref, "scope drift")
    frozen = Boundary().norm["state"]
    check(study03.CFG["record_hz"] == CFG["record_hz"] and CFG["train_domain"] == "new"
          and CFG["horizons"] == [1, 5, 10, 20], "source clock")
    info = {"partition": stamp, "config": digest(CONFIG), "references": ref["references"],
            "source": {f: digest(ROOT/"src"/f) for f in
                       ("features05.py", "prepare05.py", "base05.py")}, "sets": {}}
    for task in CFG["tasks"]:
        for subset in ("new_fit", *CFG["evaluation"]):
            name, row = assemble(episodes, task, subset, frozen)
            count, frames = ref["counts"][name]
            check((count, frames-22*count) == (row["episodes"], row["windows"]), "window count")
            info["sets"][name] = row
    save(DATA/"inputs.json", info)


if __name__ == "__main__":
    main()
