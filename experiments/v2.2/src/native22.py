"""Train00-only offline controls. No imports from a simulator, driver or learner.

extract65.process stored robot[:, q] and prev[:, q] at steps 16+5q..20+5q,
views/ids/goals/skills after step 20+5q and projected teacher requests y[:, q]
at steps 21+5q..25+5q. Time and three camera order follow the pinned producer.
This module audits cached features, not raw photons or hardware acknowledgments.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import random

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
PIN = "2cb2bb7585814511abfebc4a20e53b58ea98dfcf9e2855b052ed97fde06c4a10"
SCALE = np.tile([.15, .26, .16, 1., 1., 1., 1.], 2)
DELTA = np.tile([.03, .03, .03, .3, .3, .3, .5], 2)
TICKS = (3, 15, 30)
SHAPES = dict(robot=(5, 28), prev=(5, 14), views=(3, 384), y=(5, 14),
              goals=(2, 4), ids=(2,), skills=(2,))
# From design65. Only the first ten seeds identify the train00 cache.
SEEDS = random.Random(650612).sample(range(72_000_000, 78_000_000), 100)[:10]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _quat(r):
    """Axis-angle vector in radians to quaternion (w, x, y, z)."""
    half = .5*np.linalg.norm(r, axis=-1, keepdims=True)
    return np.concatenate([np.cos(half), .5*np.sinc(half/np.pi)*r], axis=-1)


def _relative(a, b):
    """World axes. Log(R_future @ R_origin.T) with the short arc."""
    x, y = _quat(a), _quat(b)
    u, v = -x[..., 1:], y[..., 1:]
    w = y[..., :1]*x[..., :1] - (v*u).sum(-1, keepdims=True)
    xyz = y[..., :1]*u + x[..., :1]*v + np.cross(v, u)
    xyz = np.where(w < 0, -xyz, xyz)
    norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    angle = 2*np.arctan2(norm, abs(w))
    return xyz*np.divide(angle, norm, out=np.full_like(norm, 2.), where=norm>1.e-15)


def _matrix(r):
    """Independent Rodrigues reconstruction for label checks."""
    x, y, z = np.moveaxis(r, -1, 0)
    t = np.zeros_like(x)
    skew = np.stack([t, -z, y, z, t, -x, -y, x, t], -1).reshape(*x.shape, 3, 3)
    theta = np.linalg.norm(r, axis=-1)[..., None, None]/np.pi
    return np.eye(3) + np.sinc(theta)*skew + .5*np.sinc(theta/2)**2*(skew@skew)


def subgoals(measured):
    """Teacher-only labels (N,114,3,2,7), mask (N,114,3). Both arms L,R.

    Each valid label contains XYZ change (m), relative rotation vector (rad),
    and absolute closure at the endpoint. No extrapolation or cross-root reads.
    """
    check(measured.shape[1:]==(114,5,14) and np.isfinite(measured).all(), "TCP shape")
    n = len(measured)
    tcp = measured.astype(float).reshape(n,570,2,7)
    now = np.arange(4,570,5)
    value = np.zeros((n,114,3,2,7))
    valid = np.zeros((n,114,3),bool)
    for k,h in enumerate(TICKS):
        take = now[now+h<570]
        a,b = tcp[:,take],tcp[:,take+h]
        value[:,:len(take),k] = np.concatenate(
            [b[...,:3]-a[...,:3], _relative(a[...,3:6],b[...,3:6]), b[...,6:7]], -1)
        valid[:,:len(take),k] = True
    return value,valid


def _roundtrip(measured):
    labels,valid = subgoals(measured)
    n = len(measured)
    origin = measured[:,:,-1].reshape(n,114,1,2,7)
    errors = []
    for k,h in enumerate(TICKS):
        # Separate quotient/remainder indexing in packet space, no flattened lookup.
        advance,tick = divmod(h+4,5)
        count = 114-advance
        check(valid[:,:count,k].all() and not valid[:,count:,k].any()
              and not labels[:,count:,k].any(), "future mask")
        dst = measured[:,advance:,tick].reshape(n,count,2,7)
        base = origin[:,:count,0]
        y = labels[:,:count,k]
        delta = _matrix(y[...,3:6]) @ _matrix(base[...,3:6])
        chord = np.linalg.norm(delta-_matrix(dst[...,3:6]),axis=(-1,-2))
        errors.append((abs(base[...,:3]+y[...,:3]-dst[...,:3]).max(),
                       2*np.arcsin(np.clip(chord.max()/np.sqrt(8.),0,1)),
                       abs(y[...,6]-dst[...,6]).max()))
    xyz,rot,closure = np.max(errors,axis=0).tolist()
    check(max(xyz,rot,closure)<1.e-10, "subgoal reconstruction")
    return dict(horizon_ticks=list(TICKS),target_pairs=valid.sum((0,1)).tolist(),
                rotation_max_rad=rot,xyz_max_m=xyz,closure_max=closure)


def _dispatch(ids, skills, goals):
    """sensor65.signal/Vision.step encode scheduled tokens and front-view estimates."""
    active = ids!=0
    check(not goals[~active].any() and not skills[~active].any(), "masked task fields")
    occupied = np.zeros(ids.shape,bool)
    observed = []
    for color,(start,arm) in enumerate(((0,1),(28,0),(56,1))):
        take = slice(start,start+54)
        occupied[:,take,arm] = True
        live = active[:,take,arm]
        seen = live[:,0]
        check(np.all(live==seen[:,None]),"partial assignment")
        elapsed = np.arange(54)
        expected = 1+54*color+elapsed
        modes = np.searchsorted([23,32,39],elapsed,side="right")+1
        check((ids[seen,take,arm]==expected).all() and
              (skills[seen,take,arm]==modes).all(), "instruction timing")
        xy = goals[seen,take,arm]
        check((xy==xy[:,:1]).all() and ((.005<xy[...,0]) & (xy[...,0]<.18) &
              (-.61<xy[...,1]) & (xy[...,1]<.08)).all(), "front goal")
        observed.append(int(seen.sum()))
    check(not active[~occupied].any(),"unexpected active arm")
    return dict(active_arms=active.sum((0,1)).tolist(), masked_arms=int((~active).sum()),
                goals_per_dispatch=observed)


def audit(z):
    """Validate the entire input roster, including all dropped/failed dispatches."""
    check(np.array_equal(z["seed"],SEEDS), "train00 roster")
    for key,tail in SHAPES.items():
        a = z[key]
        check(a.shape==(10,114,*tail) and np.isfinite(a).all(),key)
    v = z["views"].astype(float)
    check(np.any(v!=0,axis=-1).all() and
          all(np.any(v[:,:,a]!=v[:,:,b],axis=(1,2)).all() for a,b in ((0,1),(1,2),(0,2))),
          "missing or duplicated view stream")
    check(np.any(np.diff(v,axis=1)!=0,axis=(1,3)).all(),"stale feature stream")
    measured = z["robot"][...,:14]*SCALE
    issued = z["prev"]*SCALE
    # Inverse of sensor65.measurements. Compare in physical, not standardized units.
    via_error = measured-z["robot"][...,14:]*DELTA
    feedback_max = float(abs(via_error-issued).max())
    issued_max = float(abs(issued[:,1:]-z["y"][:,:-1]).max())
    check(issued_max<=1.e-6 and feedback_max<=1.e-6, "feedback or label mismatch")
    return dict(layouts=len(v), packets=int(np.prod(v.shape[:2])), views=int(np.prod(v.shape[:3])),
                issued_pairs=int(np.prod(issued[:,1:].shape[:2])), issued_max=issued_max,
                feedback_max=feedback_max, **_dispatch(z["ids"],z["skills"],z["goals"]),
                **_roundtrip(measured))


def measure():
    """Read only the V2.1.1-pinned Isaac training file and the producer source hashes."""
    cfg = json.loads((ROOT/"experiments/v2.1.1/configs/v211.json").read_bytes())
    main = Path(os.path.expandvars(json.loads((ROOT/"configs/v01.json").read_bytes())["main"])).expanduser()
    check(main.is_absolute() and main.resolve()==main and cfg["main_cache"]==PIN,"frozen root")
    for key in ("design65","sensor65","extract65","robotdata91"):
        src = main/"src"/(key+".py")
        check(src.resolve()==src and hashlib.sha256(src.read_bytes()).hexdigest()==cfg["sources"][key],
              "source drift "+key)
    path = main/"cache/v055c/train00.npz"
    check(path.resolve()==path,"unexpected cache link")
    payload = path.read_bytes()
    check(hashlib.sha256(payload).hexdigest()==PIN,"train00 drift")
    with np.load(io.BytesIO(payload),allow_pickle=False) as f:
        z = {k:f[k] for k in (*SHAPES,"seed")}
    return dict(cache_sha256=PIN,**audit(z))
