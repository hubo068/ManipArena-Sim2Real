"""Recover a recorded coordinate convention from an independent USD kinematic chain."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from study03 import CFG, DATA, TASKS, require

SIDES = ("left", "right")


def geometry():
    doc = json.loads((DATA / "geometry.json").read_text())
    require(doc["asset"] == CFG["usd_sha256"], "wrong geometry")
    for side in SIDES:
        arm = doc["chains"][side + "_arm"]
        names = [j["name"] for j in arm if j["kind"] == "PhysicsRevoluteJoint"]
        require(names == [side + "_arm_joint" + str(i) for i in range(1, 7)], "joint order")
    return doc["chains"]


def anchor(pair):
    t = np.eye(4)
    t[:3, :3] = Rot.from_quat(pair[1]).as_matrix()
    t[:3, 3] = pair[0]
    return t


def fk(chain, q):
    """Column convention. Physics joint = anchor0 @ motion(q) @ inverse(anchor1)."""
    q = np.asarray(q, float)
    require(q.ndim == 2 and len(q) and np.isfinite(q).all(), "invalid joints")
    t = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    i = 0
    for j in chain:
        t = t @ anchor(j["a"])
        if j["kind"] == "PhysicsRevoluteJoint":
            require(i < q.shape[1], "missing joint")
            axis = np.eye(3)["XYZ".index(j["axis"])]
            t[:, :3, :3] = t[:, :3, :3] @ Rot.from_rotvec(q[:, i, None]*axis).as_matrix()
            i += 1
        else:
            require(j["kind"] == "PhysicsFixedJoint", "unknown joint")
        t = t @ np.linalg.inv(anchor(j["b"]))
    require(i == q.shape[1], "extra joint")
    return t


def tr(x):
    return x.swapaxes(-2, -1)


def check_r(r):
    require(r.shape[-2:] == (3, 3) and np.isfinite(r).all() and
            np.allclose(tr(r) @ r, np.eye(3), atol=1e-7, rtol=0)
            and np.all(np.linalg.det(r) > 0), "expected proper rotation")


def convert(p, r, p0, r0, axes, tcp, *, inverse=False):
    """Recorded relative pose <-> USD gripper-base pose. Explicit reference in base space.

    Forward takes USD p,r. Inverse takes recorded p,r. Linear units are metres.
    The constant offset tcp is expressed in the local gripper-base frame.
    """
    p, r, p0, r0, axes, tcp = [np.asarray(z, float) for z in (p, r, p0, r0, axes, tcp)]
    require(axes.shape == (3, 3) and tcp.shape == (3,) and p.shape[-1:] == (3,)
            and p0.shape[-1:] == (3,) and all(np.isfinite(z).all() for z in (p, p0, tcp)),
            "invalid coordinate parameters")
    for v in (r, r0, axes):
        check_r(v)
    if inverse:
        rot = axes.T @ r @ axes @ r0
        return p0 + p @ axes - (rot-r0) @ tcp, rot
    return (p-p0 + (r-r0) @ tcp) @ axes.T, axes @ r @ tr(r0) @ axes.T


def solve(p, r, p0, r0, observed, attitude):
    """Wahba fit on rotation logs, then solve the observable local lever arm."""
    v = Rot.from_matrix(r @ tr(r0)).as_rotvec()
    u = Rot.from_matrix(attitude).as_rotvec()
    use = (np.linalg.norm(v, axis=1) < 2.8) & (np.linalg.norm(u, axis=1) < 2.8)
    a, scale, b = np.linalg.svd(u[use].T @ v[use])
    require(scale[-1] > 1e-6, "insufficient orientation excitation")
    axes = a @ np.diag([1., 1., np.linalg.det(a @ b)]) @ b
    mat = (r - r0).reshape(-1, 3)
    d, _, rank, sv = np.linalg.lstsq(mat, (observed @ axes - (p-p0)).ravel(), rcond=None)
    require(rank == 3, "unobservable offset")
    return axes, d, dict(lever_condition=float(sv[0]/sv[-1]), log_pairs=int(use.sum()),
                         log_condition=float(scale[0]/scale[-1]))


def series(rows, chain, arm, count, offset):
    q, measures = [], []
    for e in rows:
        require(len(e.s) >= count, "too short for fixed sample")
        idx = np.linspace(-offset, len(e.s)-1, count).round().astype(int)
        s = e.s[idx]
        q.append(e.s[idx + offset, 14+7*arm:20+7*arm])
        measures.append(s[:, 7*arm:6+7*arm])
    meas = np.concatenate(measures)
    t = fk(chain, np.concatenate(q))
    home = fk(chain, np.zeros((1, 6)))[0]
    start = np.repeat(t[::count], count, axis=0)
    ref = {"zero": (home[:3, 3], home[:3, :3]), "start": (start[:, :3, 3], start[:, :3, :3])}
    return (t[:, :3, 3], t[:, :3, :3], ref, meas[:, :3], Rot.from_euler("xyz", meas[:, 3:]).as_matrix())


def error(p, r, q, s):
    return np.stack([np.linalg.norm(p-q, axis=-1)*1000,
                     np.rad2deg(Rot.from_matrix(r @ tr(s)).magnitude())], axis=1)


def stats(err):
    return dict(zip(("median", "p95", "max"), np.percentile(err, [50, 95, 100], axis=0).tolist()))


def align_proprioception(s, domain):
    """Produce a separate explicitly historical pose/joint view per episode.

    No action targets are accepted. Drop the first row in sim. Only the 12
    revolute channels move, never shift either jaw. Keep raw records intact.
    For policies predicting the next EE, do not also expose unlagged sim q.
    """
    require(s.ndim == 2 and s.shape[1] == 28 and len(s) > 1
            and np.isfinite(s).all() and domain in ("real", "new"), "invalid state")
    if domain == "real":
        return s.copy()
    aligned = s[1:].copy()
    for j in (14, 21):
        aligned[:, j:j+6] = s[:-1, j:j+6]
    return aligned


def scan(rows, chain, arm, refname):
    """Identical interior times for five offsets. No user-defined time warp."""
    q, pose, starts = [], [], []
    offsets = np.arange(-2, 3)
    for e in rows:
        idx = np.linspace(2, len(e.s)-3, CFG["calibration_samples"]).round().astype(int)
        j = 14+arm*7
        q.append(e.s[idx[:, None] + offsets, j:j+6])
        starts.append(e.s[0, j:j+6])
        pose.append(e.s[idx, arm*7:arm*7+6])
    x = np.concatenate(pose)
    s = Rot.from_euler("xyz", x[:, 3:]).as_matrix()
    initial = np.stack(starts)
    base = fk(chain, initial if refname == "start" else np.zeros_like(initial))
    base = np.repeat(base, len(idx), axis=0)
    t = fk(chain, np.concatenate(q).reshape(-1, 6)).reshape(-1, len(offsets), 4, 4)
    out = {}
    for k, offset in enumerate(offsets):
        z = t[:, k]
        err = error(z[:, :3, 3] - base[:, :3, 3], z[:, :3, :3] @ tr(base[:, :3, :3]),
                    x[:, :3], s)
        out[str(offset)] = stats(err)
    return out


def audit_all(rows, chain, arm, refname, shift):
    """Unmodified USD chain and the lag found in fit. Audit every usable row."""
    j, m = 14+arm*7, 7*arm
    errors, aligned, jaw, count = [], 0, 0, 0
    angular = dict(rows_above_1deg=0, rows_above_90deg=0, episodes_above_1deg=0,
                   above_1deg_near_pitch_90=0, jaw_mismatch_gt_1em5=0)
    home = fk(chain, np.zeros((1, 6)))[0]
    for i in range(0, len(rows), 32):
        block = rows[i:i+32]
        allq = np.concatenate([e.s[:, j:j+6] for e in block])
        transforms = fk(chain, allq)
        start = 0
        for e in block:
            z = transforms[start:start+len(e.s)]
            start += len(e.s)
            ref = z[0] if refname == "start" else home
            require(shift == (-1 if e.domain == "new" else 0), "unexpected offset")
            v = align_proprioception(e.s, e.domain)
            z = z[:len(v)]
            require(np.array_equal(v[:, j:j+6], e.s[:len(v), j:j+6]), "alignment")
            require(np.array_equal(v[:, m+6], v[:, j+6]), "jaw should stay current")
            y = v[:, m:m+6]
            err = error(z[:, :3, 3]-ref[:3, 3], z[:, :3, :3] @ ref[:3, :3].T,
                        y[:, :3], Rot.from_euler("xyz", y[:, 3:]).as_matrix())
            errors.append(err)
            bad = err[:, 1] > 1.
            angular["rows_above_1deg"] += int(bad.sum())
            angular["episodes_above_1deg"] += int(bad.any())
            angular["rows_above_90deg"] += int((err[:, 1] > 90.).sum())
            angular["above_1deg_near_pitch_90"] += int(
                np.sum(bad & (np.abs(np.cos(y[:, 4])) < np.sin(np.deg2rad(1.)))))
            angular["jaw_mismatch_gt_1em5"] += int(
                np.sum(np.abs(e.s[1:, m+6] - e.s[:-1, j+6]) > 1.e-5))
            aligned += int(np.sum((err[:, 0] < .01) & (err[:, 1] < .001)))
            jaw += int(np.sum(e.s[1:, m+6] != e.s[:-1, j+6]))
            count += len(e.s)-1
    err = np.concatenate(errors)
    return dict(n=len(err), below_10um_and_millideg=aligned, jaw_shift_disagreements=jaw,
                jaw_pairs=count, **angular, **stats(err))


def run(episodes):
    chains = geometry()
    count = CFG["calibration_samples"]
    out = dict(units=["mm", "deg"], samples=count, parameters={}, checks={}, wrists={}, scan_fit={}, scan_check={}, all_rows={})
    for arm, side in enumerate(SIDES):
        chain = chains[side + "_arm"]
        out["wrists"][side] = fk(chains[side + "_camera"], np.zeros((1, 0)))[0].tolist()
        for domain, chosen in (("new", "start"), ("real", "zero")):
            fit = [e for e in episodes if e.fold == "fit" and e.domain == domain and e.task != "buttons"]
            trial = scan(fit, chain, arm, chosen)
            out["scan_fit"][domain+"_"+side] = trial
            shift = int(min(trial, key=lambda k: trial[k]["p95"][0]))
            require(shift in (-1, 0), "unresolved timing")
            p, r, ref, q, s = series(fit, chain, arm, count, shift)
            axes, tcp, diag = solve(p, r, *ref[chosen], q, s)
            p0, r0 = ref[chosen]
            lever = np.linalg.lstsq((r-r0).reshape(-1, 3), (q-(p-p0)).ravel(), rcond=None)[0]
            out["parameters"][domain+"_"+side] = dict(
                axes=axes.tolist(), tcp_mm=(1000*tcp).tolist(), reference=chosen,
                axes_deg=float(np.rad2deg(Rot.from_matrix(axes).magnitude())),
                fit_episodes=len(fit), shift=shift, offset_only_mm=(1000*lever).tolist(), **diag)
            for task in TASKS:
                rows = [e for e in episodes if e.domain == domain and e.task == task and e.fold == "check"]
                key = task+"_"+domain+"_"+side
                out["scan_check"][key] = scan(rows, chain, arm, chosen)
                all_rows = [e for e in episodes if e.domain == domain and e.task == task]
                out["all_rows"][key] = audit_all(all_rows, chain, arm, chosen, shift)
                p, r, ref, q, s = series(rows, chain, arm, count, shift)
                p0, r0 = ref[chosen]
                trials = {}
                for k, (p_ref, r_ref) in ref.items():
                    trials[k] = stats(error(p-p_ref, r @ tr(r_ref), q, s))
                trials["body"] = stats(error(p-p0, tr(r0) @ r, q, s))
                trials["axes_only"] = stats(error(*convert(p, r, p0, r0, axes, np.zeros(3)), q, s))
                trials["offset_only"] = stats(error(*convert(p, r, p0, r0, np.eye(3), lever), q, s))
                pred = convert(p, r, p0, r0, axes, tcp)
                trials["calibrated"] = stats(error(*pred, q, s))
                inv = convert(q, s, p0, r0, axes, tcp, inverse=True)
                trials["inverse"] = stats(error(*inv, p, r))
                back = convert(*pred, p0, r0, axes, tcp, inverse=True)
                require(error(*back, p, r).max() < 1e-7, "roundtrip failure")
                out["checks"][task+"_"+domain+"_"+side] = dict(episodes=len(rows), **trials)
    return out
