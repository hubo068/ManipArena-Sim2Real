"""Front-view component tracks and displacement pseudo-labels for one episode.

No semantic classes, cross-camera correspondence, calibrated depth or task
labels are inferred. IDs are local to one extract() call. Use only the eight
current channels as inputs. Keep IDs, future observations and target masks
on the supervision side. A match spans adjacent *sampled* frames, irrespective
of their spacing. It does not certify visibility between samples.
"""
import numpy as np


def _detect(frame):
    """V1.2 chroma and area gates, restricted to the four largest components."""
    import cv2
    r, g, b = cv2.split(frame)
    hi = cv2.max(cv2.max(r, g), b)
    lo = cv2.min(cv2.min(r, g), b)
    spread = hi - lo
    mask = ((spread > 40) & (spread.astype(np.uint16) * 4 > hi)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    selected = sorted((k for k in range(1, n) if 15 <= stats[k, 4] <= 5040),
                      key=lambda k: (-stats[k, 4], centers[k, 0], centers[k, 1]))
    out = np.zeros((4, 8), np.float32)
    for slot, k in enumerate(selected[:4]):
        x, y, w, h, area = stats[k]
        roi = np.s_[y:y+h, x:x+w]
        rgb = frame[roi][labels[roi] == k].mean(axis=0) / 255.
        out[slot, :7] = (1, centers[k, 0]/160, centers[k, 1]/90, area/14400, *rgb)
    return out


def _match(prev, current):
    """V1.9 greedy one-to-one gates. Unmatched indices are -1."""
    links = np.full(4, -1, np.int32)
    if not prev[:, 0].any() or not current[:, 0].any():
        return links
    delta = current[:, None] - prev[None, :]
    dist = np.linalg.norm(delta[:, :, 1:3], axis=-1)
    color = np.linalg.norm(delta[:, :, 4:7], axis=-1)
    ratio = abs(np.log((current[:, None, 3]+1e-8) / (prev[None, :, 3]+1e-8)))
    allowed = ((current[:, None, 0] == 1) & (prev[None, :, 0] == 1)
               & (dist <= .12) & (color <= .35) & (ratio <= np.log(3.)))
    cost = dist + .2*color + .04*ratio
    dst, src = np.nonzero(allowed)
    used = set()
    for k in np.argsort(cost[dst, src], kind="stable"):
        a, b = dst[k], src[k]
        if links[a] < 0 and b not in used:
            links[a] = b
            used.add(b)
    return links


def extract(frames):
    """One time-ordered RGB uint8 sequence (T,90,160,3), never across a reset.

    Channel order: visibility, normalized center x/y, area fraction, mean
    RGB in [0,1], matched to previous sample. Missing rows are zero with
    ID -1. Slot rank is per-frame, while each track ID follows its matches.
    """
    frames = np.asarray(frames)
    if (frames.ndim != 4 or frames.shape[1:] != (90, 160, 3)
            or not len(frames) or frames.dtype != np.uint8):
        raise ValueError("expected nonempty uint8 RGB sequence at 160 x 90")
    obj = np.zeros((len(frames), 4, 8), np.float32)
    ids = np.full((len(frames), 4), -1, np.int32)
    next_id = 0
    for t, frame in enumerate(frames):
        obj[t] = _detect(frame)
        if t:
            links = _match(obj[t-1], obj[t])
            kept = links >= 0
            ids[t, kept] = ids[t-1, links[kept]]
            obj[t, kept, 7] = 1
        for slot in np.flatnonzero((obj[t, :, 0] == 1) & (ids[t] < 0)):
            ids[t, slot] = next_id
            next_id += 1
    return {"object": obj, "ids": ids}


def future(obj, ids, i, j):
    """Displacement since i for slots 0..3, then change of (slot1 - slot0).

    Return (target, mask), both float32[10], in normalized image coordinates.
    A component lost on any sampled frame has no valid future label. The
    relation is unobserved unless both original IDs survive. Never substitute
    a newly visible component at the same rank.
    """
    if (obj.ndim != 3 or obj.shape[1:] != (4, 8) or obj.shape[:2] != ids.shape
            or ids.dtype.kind != "i" or not isinstance(i, (int, np.integer))
            or not isinstance(j, (int, np.integer)) or not 0 <= i < j < len(obj)):
        raise ValueError("invalid object sequence or future horizon")
    tracks = ids[i:j+1]
    visible = obj[i:j+1, :, 0]
    if (not np.array_equal(visible, tracks >= 0) or (tracks < -1).any()
            or not np.isfinite(obj[i:j+1, :, 1:3]).all()):
        raise ValueError("invalid visibility, identity or position")
    match = (tracks[:, :, None] == ids[i][None, None, :]) & (ids[i] >= 0)
    counts = match.sum(axis=1)
    if (counts > 1).any():
        raise ValueError("ambiguous correspondence")
    alive = (counts == 1).all(axis=0)
    dest = match[-1].argmax(axis=0)
    value = np.zeros((5, 2), np.float32)
    valid = np.zeros(5, bool)
    valid[:4] = alive
    idx = np.flatnonzero(alive)
    value[idx] = obj[j, dest[idx], 1:3] - obj[i, idx, 1:3]
    if alive[0] and alive[1]:
        value[4] = value[1] - value[0]
        valid[4] = True
    return value.ravel(), np.repeat(valid, 2).astype(np.float32)
