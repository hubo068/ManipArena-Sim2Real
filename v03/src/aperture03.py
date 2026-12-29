"""Check jaw polarity and mapping with an independent wrist-image proxy.

The scanlines are specific to the pinned 640x480 wrist view. Pixel width is not
physical aperture. Use only quasi-static portions of active grasp trajectories.
"""
import hashlib
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr

from jaw03 import fit_maps, map_jaw, GRASP, ARMS
from study03 import require, wrist_path


def width(rgb):
    """Detect two broad dark achromatic fingers bracketing a lighter opening."""
    require(rgb.shape == (480, 640, 3), "bad wrist image size")
    band = rgb[420:451:3, 32:608]
    dark = (band.max(axis=-1) < 90) & (np.ptp(band, axis=-1) <= 35)
    widths = []
    for line in dark:
        runs = np.flatnonzero(np.diff(np.r_[0, line, 0])).reshape(-1, 2) + 32
        fingers = [(a, b) for a, b in runs if b-a >= 37]
        candidates = [(b, c) for a, b in fingers for c, d in fingers
                      if b < c and 1 <= c-b <= 280 and 282 < (b+c)/2 < 378
                      and 123 < b < 375 and 279 < c < 515]
        if len(candidates) == 1:
            b, c = candidates[0]
            widths.append(c-b)
    if len(widths) < 7 or np.ptp(widths) > 24:
        return None
    return float(np.median(widths))


def stable(x):
    v = np.lib.stride_tricks.sliding_window_view(x, 5)
    eligible = np.flatnonzero(np.ptp(v, axis=1) <= .08) + 2
    target = []
    for b in range(10):
        ids = eligible[np.clip(np.floor(x[eligible]*2), 0, 9) == b]
        if len(ids):
            target.extend(ids[np.linspace(0, len(ids)-1, min(8, len(ids))).round().astype(int)])
    return set(target)


def measure(rows, side, col):
    import av
    obs, attempted = [], 0
    for e in rows:
        x = e.s[:, col]
        desired = stable(x)
        attempted += len(desired)
        with wrist_path(e, side).open("rb") as source, av.open(source, format="mp4") as f:
            stream = f.streams.video[0]
            stream.thread_count = 1
            for frame in f.decode(stream):
                sec = float(frame.pts*frame.time_base)
                i = round(20*sec)
                if i in desired:
                    require(abs(i/20-sec) < .0125, "wrist time")
                    desired.remove(i)
                    w = width(frame.to_ndarray(format="rgb24"))
                    if w is not None:
                        obs.append((x[i], w))
                if not desired:
                    break
        require(not desired, "frames missing")
    require(len(obs) >= 20, "insufficient visible finger pairs")
    return np.array(obs), attempted


def fit(x):
    require(np.ptp(x[:, 0]) > 1, "insufficient jaw span")
    a = least_squares(lambda u: x[:, 0]*u[0]+u[1]-x[:, 1],
                      [40., 10.], loss="soft_l1", f_scale=3.)
    require(a.success and a.x[0] > 0, "no positive calibration")
    return a.x


def summarize(obs, p):
    d = np.abs(np.polyval(p, obs[:, 0])-obs[:, 1])
    return dict(median=float(np.median(d)), p95=float(np.percentile(d, 95)))


def run(episodes):
    maps = fit_maps(e for e in episodes if e.fold == "fit" and e.task in GRASP)
    out = {}
    for side, col in ARMS.items():
        par, checks, quality = {}, {}, {}
        for domain in ("real", "new"):
            for fold, n in (("fit", 6), ("check", 4)):
                sample = []
                for task in GRASP:
                    available = [e for e in episodes if (e.domain, e.task, e.fold) == (domain, task, fold)]
                    # The minimum ID in each block dataset was used for pilot inspection.
                    first = min(e.number for e in episodes if e.domain == domain and e.task == task)
                    def rank(e):
                        return hashlib.sha256(f"aperture/{domain}/{task}/{side}/{e.number}".encode()).digest()
                    active = sorted((e for e in available if np.ptp(e.s[:, col]) >= 1.
                                     and (task != "blocks" or e.number != first)), key=rank)
                    require(len(active) >= n, "insufficient active episodes")
                    sample.extend(active[:n])
                obs, attempted = measure(sample, side, col)
                if fold == "fit":
                    par[domain] = fit(obs)
                else:
                    checks[domain] = obs
                quality[domain+"_"+fold] = dict(videos=len(sample), attempted=attempted, n=len(obs),
                    span=np.ptp(obs[:, 0]), spearman=float(spearmanr(obs[:, 0], obs[:, 1])[0]),
                    residual=summarize(obs, par[domain]))
        # Predict measured simulation gap using fit-only real pixel slope and intercept.
        # Cross-camera scale, texture and mounting differences are left uncorrected.
        x = checks["new"]
        compare = {}
        for mode in ("raw", "fixed", "robust", "quantile", "reverse"):
            val, _ = map_jaw(x[:, 0], maps, arm=side, mode=mode)
            compare[mode] = summarize(np.column_stack([val, x[:, 1]]), par["real"])
        scale = par["new"][0]/par["real"][0]
        shift = (par["new"][1]-par["real"][1])/par["real"][0]
        out[side] = dict(quality=quality, slope_intercept=par, residual_px=compare,
                         equal_pixel_line=[scale, shift])
        print("aperture", side, quality)
    return out
