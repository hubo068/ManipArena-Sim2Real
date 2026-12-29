"""Simulation-only right-arm pose balancing with a shuffled-weight placebo."""
import numpy as np
from scipy.spatial.transform import Rotation
from coords03 import fk


def cells(fit, chain, cfg):
    x, sizes = fit["x"], fit["sizes"]
    i = sizes.cumsum()-sizes
    home = fk(chain, x[i, 20:26].astype(float)-x[i, 46:52])
    p = x[:, 7:10]+np.repeat(home[:, :3, 3], sizes, axis=0)
    r = Rotation.from_euler("xyz", x[:, 10:13]).as_matrix()
    r = r @ np.repeat(home[:, :3, :3], sizes, axis=0)
    rot = Rotation.from_matrix(r).as_rotvec()
    step = x[:, 33:36].astype(float)
    level = np.searchsorted(np.array(cfg["speed_m"])*(1+1e-7), np.linalg.norm(step, axis=1))
    axis = np.argmax(np.abs(step), axis=1)
    direction = (1+axis*2+(step[np.arange(len(x)), axis] < 0))*(level > 0)
    bins = np.column_stack((np.floor(p/cfg["cell_m"]), np.floor(rot/np.deg2rad(cfg["cell_deg"])),
                            level, direction)).astype(np.int64)
    _, index, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    return level, counts[index.ravel()], len(counts)


def weighted(order, seed, mode, desc, width):
    level, count, _ = desc
    if mode not in ("rare", "placebo") or not 0 < width < order.shape[1]:
        raise ValueError("condition")
    new = order.copy()
    idx = order[:, -width:].copy()
    draw = np.random.default_rng([seed, 9]).random(idx.shape)
    shuffle = np.random.default_rng([seed, 91])
    for group in np.unique(level):
        pool = np.flatnonzero(level == group)
        weight = count[pool].astype(float)**(-.5)
        if mode == "placebo":
            shuffle.shuffle(weight)
        cdf = weight.cumsum()
        select = level[order[:, -width:]] == group
        idx[select] = pool[np.searchsorted(cdf/cdf[-1], draw[select], side="right")]
    new[:, -width:] = idx
    if not np.array_equal(level[new], level[order]):
        raise ValueError("speed strata changed")
    return new


def stats(order, desc):
    level, count, n = desc
    rare = count <= np.percentile(count, 10)
    return dict(cells=n, cut=int(np.percentile(count, 10)), rare_pct=100*rare[order].mean(),
                speed=np.bincount(level[order.ravel()], minlength=3).tolist(),
                median=float(np.median(count[order])))
