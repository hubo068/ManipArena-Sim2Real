"""Offline consistency audit of V2.2 front-view pair labels.

Inputs are the cached RGB frames and the outputs of data22.episode. No
model, task-specific rule, or extra video access. This uses future frames
only for auditing supervision and must never be passed to the policy.
"""
import numpy as np


_SIZE = np.array([160., 90.])
_H = np.array([1, 5, 10])  # front cache sampled every 100 ms
_REASONS = ("strict", "appearance", "border", "ambiguous")


def _links(rgb, xy, ids):
    """Grade each continued ID from frame t to t+1 by its source slot.

    Larger codes take precedence. Missing continuations have no grade
    and are handled separately by the original visibility mask.
    """
    grades = np.zeros_like(ids[:-1], dtype=np.int8)
    visible = ids >= 0
    i, a, b = np.nonzero((ids[:-1, :, None] == ids[1:, None, :])
                         & visible[:-1, :, None])
    if not len(i):
        return grades

    # Test against every visible competitor, including candidates that
    # the original colour and area gates would have excluded.
    d = np.linalg.norm(xy[:-1, :, None, :] - xy[1:, None, :, :], axis=-1)
    d[~(visible[:-1, :, None] & visible[1:, None, :])] = np.inf
    forward, reverse = d[i, a, :], d[i, :, b]
    forward[np.arange(len(i)), b] = np.inf
    reverse[np.arange(len(i)), a] = np.inf
    competitor = np.minimum(forward.min(1), reverse.min(1))
    ambiguous = competitor < d[i, a, b] + 2.

    # Compare raw RGB patches centred on the matched detections. No
    # padding, optimisation over offsets, or brightness compensation.
    p, q = np.rint(xy[i, a]).astype(int), np.rint(xy[i+1, b]).astype(int)
    inside = ((np.minimum(p, q) >= 4) & (np.maximum(p, q) < _SIZE-4)).all(1)
    valid = ~ambiguous & inside
    grades[i[~inside], a[~inside]] = 2
    grades[i[ambiguous], a[ambiguous]] = 3
    if valid.any():
        def patches(t, points):
            x, y = points[valid].T
            offsets = np.arange(-4, 5)
            return rgb[t[valid, None, None], y[:, None, None] + offsets[:, None],
                       x[:, None, None] + offsets].astype(np.int16)

        error = np.abs(patches(i, p) - patches(i+1, q)).mean((1, 2, 3))
        grades[i[valid], a[valid]] = error > 20
    return grades


def audit(c, z):
    """Return [windows,3] motion in pixels and quality codes, -1 if absent."""
    rgb, t = c["faceImg"], c["t"]
    objects, ids = z["objects"], z["ids"]
    if (rgb.shape != (len(rgb), 90, 160, 3) or rgb.dtype != np.uint8
            or t.ndim != 1 or t.dtype.kind != "i" or not len(t)
            or (t < 0).any() or (t % 2).any() or (t//2 + 10 >= len(rgb)).any()
            or ids.shape != (len(rgb), 4) or ids.dtype.kind != "i"
            or objects.shape != (len(rgb), 4, 8)
            or not np.array_equal(ids >= 0, objects[..., 0]) or (ids < -1).any()):
        raise ValueError("invalid RGB clock or track metadata")
    ordered = np.sort(ids, axis=1)
    if ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any():
        raise ValueError("duplicate visible identity")
    xy = objects[..., 1:3].astype(float)*_SIZE
    if not np.isfinite(xy).all() or ((xy[ids >= 0] < 0) | (xy[ids >= 0] >= _SIZE)).any():
        raise ValueError("invalid component coordinates")
    link = _links(rgb, xy, ids)
    # Follow the two original identities even if area ranks change.
    index = t[:, None]//2 + np.arange(11)
    initial = ids[t//2, :2]
    match = ((ids[index][:, :, None, :] == initial[:, None, :, None])
             & (initial[:, None, :, None] >= 0))
    slot = match.argmax(-1)
    alive = np.logical_and.accumulate(match.any(-1).all(-1), axis=1)[:, _H]
    vector = xy[index, slot[..., 1]] - xy[index, slot[..., 0]]
    delta = vector[:, _H] - vector[:, :1]
    delta[~alive] = 0
    if (not np.array_equal(z["mask"][..., 8:], np.repeat(alive[..., None], 2, axis=-1))
            or not np.allclose(z["rel"][..., 8:]*_SIZE, delta, rtol=0, atol=5e-5)):
        raise ValueError("pair membership or displacement mismatch")
    grades = link[index[:, :-1, None], slot[:, :-1]].max(-1)
    reason = np.maximum.accumulate(grades, axis=1)[:, _H-1]
    reason[~alive] = -1
    return np.linalg.norm(delta, axis=-1), reason


def summarize(episodes):
    """Aggregate one task and fold. Empty motion medians are JSON null."""
    rows = [audit(c, z) for c, z in episodes]
    if not rows:
        raise ValueError("empty fold")
    motion, code = (np.concatenate(parts) for parts in zip(*rows))
    out = {"windows": len(code), "pairs": (code >= 0).sum(0).tolist()}
    for number, name in enumerate(_REASONS):
        out[name] = (code == number).sum(0).tolist()
    for prefix, take in (("", code >= 0), ("strict_", code == 0)):
        out[prefix+"motion_px"] = [
            float(np.median(column[valid])) if valid.any() else None
            for column, valid in zip(motion.T, take.T)]
        out[prefix+"moving"] = (take & (motion >= 2)).sum(0).tolist()
    return out
