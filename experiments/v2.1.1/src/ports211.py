"""sim211/v1. Offline boundary only. No policy deployment or device transport."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

SCALE = np.tile([.15,.26,.16,1.,1.,1.,1.],2)
DELTA = np.tile([.03,.03,.03,.3,.3,.3,.5],2)
OFFSET = np.array([.154,0.,0.])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def jaw(x, domain, inverse=False):
    require(domain in ("real","sim") and np.isfinite(x).all(), "unknown jaw convention")
    origin, span = (2.8,1.28) if domain=="real" else (4.5,2.6)
    return origin-span*x if inverse else (origin-x)/span


def pose(x, frame, to_tcp):
    """Only world / simulation. A relative EE14 is not a calibrated wrist."""
    v = np.asarray(x,float)
    require(frame=="world_sim" and v.shape[-1]==14 and np.isfinite(v).all(), "pose source")
    a = v.reshape(-1,7)
    if to_tcp:
        r = Rotation.from_euler("xyz",a[:,3:6])
        out = (a[:,:3]+r.as_matrix()[:,:,0]*OFFSET[0], r.as_rotvec(), jaw(a[:,6],"sim"))
    else:
        r = Rotation.from_rotvec(a[:,3:6])
        out = (a[:,:3]-r.as_matrix()[:,:,0]*OFFSET[0], r.as_euler("xyz"), jaw(a[:,6],"sim",True))
    return np.column_stack(out).reshape(v.shape)


def feedback(measured, issued, provenance):
    require(provenance=="issued_tcp" and issued is not None, "missing issued history")
    require(issued.shape==measured.shape and issued.shape[-2:]==(5,14)
            and np.isfinite(issued).all() and np.isfinite(measured).all(), "feedback shape")
    return np.concatenate([measured/SCALE,(measured-issued)/DELTA],-1), issued/SCALE


def decode(plan, mean, std, kind, ref=None):
    """Decode one first packet in physical TCP space. Never returns issued history."""
    require(plan.shape[-2:]==(5,14) and mean.shape==std.shape==(14,) and
            (std>0).all() and all(np.isfinite(a).all() for a in (mean,std,plan)), "packet statistics")
    if kind=="absolute":
        require(ref is None,"absolute with reference")
        return plan*std+mean
    require(kind=="residual" and ref is not None and ref.shape==plan.shape
            and np.isfinite(ref).all(),"missing reference")
    return ref+plan*std+mean


def history(captured, available, tick, epoch, current, max_age=3):
    """60 Hz integer timebase. Five 30 Hz queries, late arrivals cannot revise the past."""
    t,r,e = map(np.asarray,(captured,available,epoch))
    require(t.shape==r.shape==e.shape and t.ndim==1 and np.all(np.diff(t)>0)
            and all(a.dtype.kind=="i" for a in (t,r,e)) and isinstance(tick,(int,np.integer))
            and np.all(r>=t) and np.all(np.diff(e)>=0) and 0<=max_age, "invalid clock")
    query = tick+np.arange(-8,1,2)
    ok = (r<=query[:,None]) & (e==current) & (t>=query[:,None]-max_age)
    idx = np.where(ok,np.arange(len(t)), -1).max(1,initial=-1)
    # Avoid accidental -1 indexing. Do not consume masked slots.
    return np.maximum(idx,0), idx>=0


def resample(plan, kind):
    """Known origin + four future 20 Hz knots, extrinsic xyz angles."""
    require(kind in ("planned","supervision") and plan.shape==(5,14)
            and np.isfinite(plan).all(), "only a complete plan or a training target")
    src, dst = np.arange(5)*3, np.arange(1,6)*2
    out = np.column_stack([np.interp(dst,src,col) for col in plan.T])
    for offset in (3,10):
        s = slice(offset,offset+3)
        out[:,s] = Slerp(src, Rotation.from_euler("xyz",plan[:,s]))(dst).as_euler("xyz")
    return out


def slots(candidate, fresh):
    """Front only. Local slot index is not a cross-frame object identity."""
    require(candidate.shape==(12,16) and np.isfinite(candidate).all(), "slots")
    active = candidate[:,0]==1
    require(np.array_equal(active,candidate[:,0]) and not candidate[~active].any()
            and np.isin(candidate[:,10],[0,1]).all(), "visibility mask")
    valid = active & bool(fresh)
    velocity = valid & (candidate[:,10]==1)
    return dict(views=np.array([bool(fresh),False,False]), visible=valid,
                xy=np.where(valid[:,None],candidate[:,1:3],0),
                velocity_valid=velocity, velocity=np.where(velocity[:,None],candidate[:,11:13],0),
                track_id=np.full(12,-1), confidence_valid=np.zeros(12,bool),
                metric_hand_valid=np.zeros((12,2),bool), metric_zone_valid=np.zeros(12,bool))


def right_goal(subgoals, tcp, horizons):
    """Decoded H-JEPA right-arm point + closure only. No invented attitude or terminal."""
    require(tuple(horizons)==(5,30,115,270) and subgoals.shape[-2:]==(4,4)
            and tcp.shape==(*subgoals.shape[:-2],14) and np.isfinite(tcp).all()
            and np.isfinite(subgoals).all(), "horizon or reference")
    return dict(seconds=np.asarray(horizons)/30, right_xyz=tcp[...,None,7:10]+subgoals[...,:3],
                right_closure=subgoals[...,3], attitude=None, terminal=None, left=None)
