"""Offline wrist hand-eye consistency, with fixed USD fisheye parameters.

Every comparison uses the same tracks. Nothing here measures physical hand-eye
accuracy: static-scene correspondences, clock alignment, lens model, joint
zero points and kinematic chain are assumptions. Never write images or IDs.
"""
import hashlib
import json
import numpy as np


def lens(cameras, side):
    (attrs,) = [v for name, v in cameras.items() if side + "_arm" in name]
    p = "omni:lensdistortion:opencvFisheye:"
    if attrs[p + "imageSize"] != "(640, 480)":
        raise ValueError("unexpected wrist size")
    return np.asarray([float(attrs[p + key]) for key in
                       ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4")])


def distort(theta, k):
    t = theta * theta
    a, b, c, d = k[4:]
    r = theta * (1 + t * (a + t * (b + t * (c + t * d))))
    dr = 1 + t * (3*a + t * (5*b + t * (7*c + t * 9*d)))
    return r, dr


def rays(uv, k):
    """OpenCV fisheye inverse to unit rays, including the optical axis."""
    xy = (uv - k[2:4]) / k[:2]
    rho = np.linalg.norm(xy, axis=-1)
    theta = rho.copy()
    for _ in range(8):
        radius, derivative = distort(theta, k)
        theta -= (radius - rho) / derivative
    if not np.all(np.abs(distort(theta, k)[0] - rho) < 1.e-8):
        raise ValueError("lens inversion failed")
    scale = np.sin(theta) / np.maximum(rho, 1.e-15)
    return np.concatenate((xy * scale[..., None], np.cos(theta)[..., None]), axis=-1)


def project(v, k):
    xy = v[..., :2]
    rho = np.linalg.norm(xy, axis=-1)
    r, _ = distort(np.arctan2(rho, v[..., 2]), k)
    return k[2:4] + k[:2] * xy * (r / np.maximum(rho, 1.e-15))[..., None]


def mv(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def prepare(pose, tracks, k):
    # pose: one base_from_gripper per track and view. Lens derivatives
    # convert unit-ray epipolar residuals to first-order native pixel distances.
    first = tracks[:, :2]
    jac = np.stack([(rays(first + d, k) - rays(first - d, k)) / .02
                    for d in np.eye(2) * .01], axis=-2)
    return pose, rays(first, k), jac, tracks[:, 2], k


def epipolar(batch, hand):
    pose, ray, jac, _, _ = batch
    camera = pose[:, :2] @ hand
    r = camera[:, :, :3, :3]
    world = mv(r, ray)
    v = camera[:, 1, :3, 3] - camera[:, 0, :3, 3]
    length = np.linalg.norm(v, axis=1)
    baseline = v / np.maximum(length[:, None], 1.e-9)
    # e = (u0 x u1) . baseline in a common frame.
    n1 = np.cross(baseline, world[:, 0])
    n0 = np.cross(world[:, 1], baseline)
    error = (world[:, 1] * n1).sum(axis=1)
    normals = mv(r.swapaxes(-1, -2), np.stack([n0, n1], axis=1))
    grad = np.linalg.norm(mv(jac, normals), axis=-1)
    inv = 1 / np.maximum(grad, 1.e-9)
    signed = error * np.sqrt((inv**2).mean(axis=1))
    return np.where(length > 1.e-6, signed, 1000.)


def reprojection(batch, hand):
    """Midpoint of closest points on the first two rays, then predict the third pixel."""
    pose, ray, _, target, k = batch
    cam = pose @ hand
    c0, c1, c2 = cam[:, :, :3, 3].transpose(1, 0, 2)
    u, v = mv(cam[:, :2, :3, :3], ray).transpose(1, 0, 2)
    base = c1 - c0
    cosine = np.sum(u*v, axis=1)
    a, b = (base*u).sum(axis=1), (base*v).sum(axis=1)
    denom = np.maximum(1 - cosine**2, 1.e-12)
    s, t = (a - cosine*b)/denom, (cosine*a - b)/denom
    point = .5 * (c0 + s[:, None]*u + c1 + t[:, None]*v)
    view = mv(cam[:, 2, :3, :3].swapaxes(-1, -2), point - c2)
    ok = ((denom > np.sin(np.deg2rad(.5))**2) & (s > .02) & (t > .02) &
          (s < 5.) & (t < 5.) & (view[:, 2] > 0))
    return np.linalg.norm(project(view, k) - target, axis=1), ok


def choose(poses, hand):
    """Preselect by nominal translation only, with 100 ms between views."""
    c = (poses @ hand)[:, :3, 3]
    delta = np.linalg.norm(c[2:] - c[:-2], axis=1)
    d = np.column_stack((delta[:-2], delta[2:]))
    windows = []
    for part in np.array_split(np.arange(len(d)), 5):
        valid = part[((d[part] >= .005) & (d[part] <= .06)).all(axis=1)]
        if valid.size:
            i = valid[np.argmin(np.sum((d[valid] - .02)**2, axis=1))]
            windows.append([int(i), int(i+2), int(i+4)])
    return windows


def video(path, requested):
    """Only accept absolute display times within 1/4 of the 20 Hz period."""
    import av
    selected = {}
    worst_ms = 0.
    if not requested:
        return selected, worst_ms
    with path.open("rb") as source, av.open(source, format="mp4") as clip:
        stream = clip.streams.video[0]
        stream.thread_count = 1
        if (stream.width, stream.height) != (640, 480) or float(stream.average_rate) != 20:
            raise ValueError("wrist stream profile")
        for frame in clip.decode(stream):
            if frame.pts is None:
                raise ValueError("missing display timestamp")
            timestamp = float(frame.pts * frame.time_base)
            i = round(timestamp * 20)
            if i in requested:
                err = abs(timestamp - i / 20)
                if err > .0125 or i in selected:
                    raise ValueError("ambiguous wrist timing")
                worst_ms = max(worst_ms, err * 1000)
                selected[i] = frame.to_ndarray(format="gray")
            if len(selected) == len(requested):
                break
    return selected, worst_ms


def follow(images):
    import cv2
    old = cv2.goodFeaturesToTrack(images[0], 100, .01, 13, blockSize=5)
    if old is None:
        return np.empty((0, 3, 2)), 0
    keep = np.ones(len(old), dtype=bool)
    points = [old[:, 0, :]]
    for a, b in zip(images, images[1:]):
        new, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, old, None, winSize=(21, 21), maxLevel=3)
        back, both, _ = cv2.calcOpticalFlowPyrLK(b, a, new, None, winSize=(21, 21), maxLevel=3)
        keep &= ok[:, 0].astype(bool) & both[:, 0].astype(bool)
        keep &= np.linalg.norm((back - old)[:, 0], axis=1) <= 1.
        points.append(new[:, 0, :])
        old = new
    pixels = np.stack(points, axis=1).astype(float)
    keep &= ((pixels > 8) & (pixels < [632, 472])).all(axis=(1, 2))
    keep &= (np.linalg.norm(np.diff(pixels, axis=1), axis=2) >= 2.).all(axis=1)
    return pixels[keep], len(old)


def select(rows, n):
    def rank(e):
        return hashlib.sha256(f"wrist03/{e.task}/{e.domain}/{e.number}".encode()).digest()
    ordered = sorted(rows, key=rank)
    if len(ordered) < n:
        raise ValueError("insufficient wrist samples")
    return ordered[:n]


def collect(rows, side, chain, hand, k):
    from coords03 import fk
    from study03 import wrist_path
    samples, poses, labels = [], [], []
    offsets = np.arange(-2, 3)
    swept = []
    qc = dict(videos=len(rows), chosen=0, complete=0, corners=0, max_ms=0., tracks=0)
    col = 14 if side == "left" else 21
    for e in rows:
        pose = fk(chain, e.s[:, col:col+6])
        windows = choose(pose, hand)
        frames, err = video(wrist_path(e, side), {i for w in windows for i in w})
        qc["max_ms"] = max(qc["max_ms"], err)
        qc["chosen"] += len(windows)
        for window in windows:
            if window[0] < 2 or window[-1]+2 >= len(pose) or not all(i in frames for i in window):
                continue
            qc["complete"] += 1
            uv, n = follow([frames[i] for i in window])
            qc["corners"] += n
            if len(uv):
                samples.append(uv)
                poses.append(np.broadcast_to(pose[window], (len(uv), 3, 4, 4)))
                labels.extend([e.task] * len(uv))
                stack = pose[np.asarray(window)[None, :] + offsets[:, None]]
                swept.append(np.broadcast_to(stack, (len(uv), 5, 3, 4, 4)))
    qc["tracks"] = len(labels)
    if len(labels) < 30:
        raise ValueError("insufficient wrist tracks")
    batch = prepare(np.concatenate(poses), np.concatenate(samples), k)
    shifts = np.concatenate(swept)
    batches = {int(h): (shifts[:, i], *batch[1:]) for i, h in enumerate(offsets)}
    qc["lag_px"] = {str(h): np.percentile(np.abs(epipolar(b, hand)), [50, 95]).tolist()
                    for h, b in batches.items()}
    return batches, np.array(labels), qc


def delay_check(batches, shift, nominal, corrected):
    """Same track and triangulation support for all three alternatives."""
    variants = [(batches[0], nominal), (batches[shift], nominal), (batches[shift], corrected)]
    residuals, masks = zip(*(reprojection(*v) for v in variants))
    common = np.logical_and.reduce(masks)
    if not common.any():
        raise ValueError("no common tracks")
    return dict(n=int(common.sum()), valid=[int(m.sum()) for m in masks],
                epi=[np.percentile(np.abs(epipolar(*v)), [50, 95]).tolist() for v in variants],
                third=[np.percentile(z[common], [50, 95]).tolist() for z in residuals])


def solve(batch, nominal):
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    def transform(x):
        delta = np.eye(4)
        delta[:3, 3] = x[:3] / 1000.
        delta[:3, :3] = Rotation.from_rotvec(np.deg2rad(x[3:])).as_matrix()
        return nominal @ delta

    def residual(x):
        return epipolar(batch, transform(x))

    bounds = np.array([20., 20., 20., 5., 5., 5.])
    fit = least_squares(residual, np.zeros(6), loss="soft_l1", f_scale=2.,
                        x_scale=bounds, bounds=(-bounds, bounds), max_nfev=35)
    par = fit.x
    sv = np.linalg.svd(fit.jac * bounds, compute_uv=False)
    return transform(par), dict(converged=bool(fit.success), nfev=int(fit.nfev),
                                bound_hit=bool(np.any(np.abs(par) >= .999*bounds)),
                                jac_ratio=float(sv[-1]/max(sv[0], 1.e-12)),
                                delta_mm_rotvec_deg=par.tolist())


def compare(batch, nominal, corrected, labels):
    hs = (nominal, corrected)
    errors = [np.abs(epipolar(batch, h)) for h in hs]
    projected, masks = zip(*(reprojection(batch, h) for h in hs))
    common = masks[0] & masks[1]

    def summary(x):
        if not len(x):
            return None
        if not np.isfinite(x).all():
            raise ValueError("invalid wrist residual")
        return np.percentile(x, [50, 95]).tolist()

    def metrics(mask):
        return dict(tracks=int(mask.sum()), valid=[int((mask & m).sum()) for m in masks],
                    common=int((mask & common).sum()),
                    epi_px=[summary(x[mask]) for x in errors],
                    third_px=[summary(x[mask & common]) for x in projected])
    out = {key: metrics(labels == key) for key in ("blocks", "fruit", "buttons")}
    out["all"] = metrics(np.ones(len(labels), bool))
    return out


def run(episodes):
    import cv2
    from common import OUT
    from study03 import CFG, TASKS
    from coords03 import geometry, fk
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    usd = json.loads((OUT / "usd.json").read_text())
    if usd["sha256"] != CFG["usd_sha256"]:
        raise ValueError("camera asset version mismatch")
    chains = geometry()
    out = dict(columns="nominal and corrected, each median and P95 in pixels",
               lens="fixed USD OpenCV fisheye", tasks=list(TASKS), results={})
    for domain in ("real", "new"):
        rows = {fold: [e for task in TASKS for e in select(
                    [a for a in episodes if (a.task, a.domain, a.fold) == (task, domain, fold)], n)]
                for fold, n in (("fit", 4), ("check", 3))}
        for side in ("left", "right"):
            nominal = fk(chains[side + "_camera"], np.zeros((1, 0)))[0]
            args = side, chains[side + "_arm"], nominal, lens(usd["cameras"], side)
            train, trainlabels, quality = collect(rows["fit"], *args)
            shift = min(train, key=lambda h: (quality["lag_px"][str(h)][0], abs(h)))
            corrected, fit = solve(train[shift], nominal)
            check, labels, qc = collect(rows["check"], *args)
            out["results"][domain + "_" + side] = dict(
                fit_qc=quality, check_qc=qc, correction=fit,
                shift=shift, aligned=delay_check(check, shift, nominal, corrected),
                fit=compare(train[shift], nominal, corrected, trainlabels),
                check=compare(check[shift], nominal, corrected, labels))
            print("wrist", domain, side, quality, qc)
    return out
