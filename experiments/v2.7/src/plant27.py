"""Fruit: four autoregressive packets on the independent V0.9 joint plant.

No rendering, object physics, contact, gravity, jaw actuation or device access.
One-to-one alignment at reset assumes common translation axes. Subsequent
proprioception and pose history come only from the integrated state.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ports211 import require

INDEX = np.arange(8, 24)*16+7
# Integer sixtieths of a second. Read at packet origin, apply at next 30 Hz edge.
ORIGIN = (0, 15, 30, 45)
EDGES = (0, 16, 30, 46, 60)


def pilot():
    import mujoco
    from coords03 import geometry
    from plant09 import Plant
    require(mujoco.__version__ == "3.2.7", "unexpected dynamics version")
    p = Plant(geometry())
    _, xyz, r = p.observe()
    require(not p.step(xyz, r) and abs(p.d.time-1/30)<1e-10 and
            np.max(abs(p.observe()[1]-xyz))<1.e-10, "hold drift")
    return dict(mujoco=mujoco.__version__, synthetic_ticks=1, updates=0)


def _injection(case):
    pulse = np.zeros((16, 30, 2, 3))
    if case:
        pulse[:, 11:15, :, 0] = (.020*(-1.)**np.arange(16))[:, None, None]
    return pulse


def _refresh(x, q, p, r, t):
    """Five measured 20 Hz states expressed about the last, like V2.2 proxies."""
    require(t in ORIGIN[1:], "off-clock feedback")
    i = t+np.arange(-12, 1, 3)
    a = x.copy()
    ee = a[:, :14].reshape(16, 2, 7)
    ee[..., :3] = p[:, t]/.25
    ee[..., 3:6] = Rotation.from_matrix(r[:, t].reshape(-1, 3, 3)).as_euler("xyz").reshape(16, 2, 3)
    a[:, 14:26] = q[:, t]
    hist = a[:, 26:96].reshape(16, 5, 2, 7)
    hist[..., :3] = (p[:, i]-p[:, t:t+1])/.1
    rel = r[:, i] @ r[:, t:t+1].swapaxes(-2, -1)
    hist[..., 3:6] = Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec().reshape(16, 5, 2, 3)/.5
    hist[..., 6] = ee[:, None, :, 6]  # no simulator for jaw state
    return a.clip(-5, 5)


def _commands(packet, ages):
    """Plan relative to the measurement, holding the end knot past 250 ms."""
    t = np.minimum(ages, 15)
    i = np.minimum(t//3, 4)
    u = (t-3*i)[..., None, None]/3.
    knots = np.concatenate([np.zeros((16, 1, 2, 7)), packet], axis=1)
    xyz = knots[..., :3]
    dp = (1-u)*xyz[:, i]+u*xyz[:, i+1]
    mats = Rotation.from_rotvec(knots[..., 3:6].reshape(-1, 3)).as_matrix().reshape(16, 6, 2, 3, 3)
    arc = mats[:, i+1] @ mats[:, i].swapaxes(-2, -1)
    log = Rotation.from_matrix(arc.reshape(-1, 3, 3)).as_rotvec().reshape(dp.shape)
    dr = Rotation.from_rotvec((u*log).reshape(-1, 3)).as_matrix().reshape(arc.shape) @ mats[:, i]
    return dp, dr


def _run(plants, x, initial, infer, case):
    q = np.empty((16, 61, 12))
    pos = np.empty((16, 61, 2, 3))
    mat = np.empty((16, 61, 2, 3, 3))
    pulse = _injection(case)
    cmd = np.empty_like(pulse)
    rot = np.empty((16, 30, 2, 3, 3))
    ik = np.empty((16, 30), dtype=bool)
    shift, ref = [], []
    p0 = x[:, :14].reshape(16, 2, 7)
    for j, plant in enumerate(plants):
        plant.reset(initial[j])
        q[j, 0], p, r = plant.observe()
        require((plant.d.qvel==0).all(), "initial speed")
        pos[j, 0] = p0[j, :, :3]*.25
        mat[j, 0] = Rotation.from_euler("xyz", p0[j, :, 3:6]).as_matrix()
        shift.append(pos[j, 0]-p)
        ref.append(r.swapaxes(-2, -1) @ mat[j, 0])
    obs, outputs = [], []
    for k, t in enumerate(ORIGIN):
        a = x if not t else _refresh(x, q, pos, mat, t)
        packet = np.asarray(infer(a.copy()), dtype=float)
        require(packet.shape==(16, 5, 2, 7) and np.isfinite(packet).all(), "physical packet")
        obs.append(a)
        outputs.append(packet)
        # No future measurement enters the policy at a half-tick boundary.
        ticks = np.arange(EDGES[k]+2, EDGES[k+1]+1, 2)
        dp, dr = _commands(packet, ticks-t)
        for m, end in enumerate(ticks):
            i = end//2-1
            cmd[:, i] = pos[:, t]+dp[:, m]
            rot[:, i] = dr[:, m] @ mat[:, t]
            for j, plant in enumerate(plants):
                ik[j, i] = plant.step(cmd[j, i]+pulse[j, i]-shift[j],
                                      rot[j, i] @ ref[j].swapaxes(-2, -1))
                for u, (angle, p, r) in ((end-1, plant.half()), (end, plant.observe())):
                    q[j, u], pos[j, u], mat[j, u] = angle, p+shift[j], r @ ref[j]
                require(abs(plant.d.time-end/60.)<1.e-10, "plant time drift")
    return dict(obs=np.stack(obs, 1), packet=np.stack(outputs, 1), pos=pos[:, 2::2],
                cmd=cmd, rotation=rot, ik=ik, q60=q, injection=pulse)


def _audit(z, chains, x, initial, infer, case):
    """Independent USD FK on the recorded joints, replay nets but no new rollouts."""
    from coords03 import fk, SIDES
    q = z["q60"][:, case]
    require(np.array_equal(q[:, 0], initial), "reset angles")
    world = np.stack([fk(chains[s+"_arm"], q[..., 6*k:6*k+6].reshape(-1, 6))
                      for k,s in enumerate(SIDES)], 1).reshape(16, 61, 2, 4, 4)
    first = x[:, :14].reshape(16, 2, 7)
    p = world[..., :3, 3]
    p = p-p[:, :1]+first[:, None, :, :3]*.25
    r = world[..., :3, :3]
    r0 = Rotation.from_euler("xyz", first[..., 3:6].reshape(-1, 3)).as_matrix().reshape(16, 2, 3, 3)
    r = r @ r[:, :1].swapaxes(-2, -1) @ r0[:, None]
    require(np.max(abs(z["pos"][:, case]-p[:, 2::2]))<1.e-9, "joint/position inconsistency")
    require(np.array_equal(z["injection"][:, case], _injection(case)), "disturbance time")
    for k,t in enumerate(ORIGIN):
        obs = z["obs"][:, case, k].copy()
        expected = _refresh(x, q, p, r, t) if t else x
        require(np.max(abs(expected-obs))<2.e-6, "feedback mismatch")
        a = z["packet"][:, case, k]
        require(np.array_equal(np.asarray(infer(obs)), a), "packet replay")
        t0, t1 = EDGES[k:k+2]
        ix = slice(t0//2, t1//2)
        age = np.arange(t0+2, t1+1, 2)-t
        for j in range(len(x)):
            for arm in (0, 1):
                knots = np.vstack([np.zeros(7), a[j, :, arm]])
                times = np.arange(0, 16, 3)
                d = np.column_stack([np.interp(age, times, col) for col in knots[:, :3].T])
                m = Slerp(times, Rotation.from_rotvec(knots[:, 3:6]))(age.clip(max=15)).as_matrix()
                require(np.max(abs(z["cmd"][j, case, ix, arm]-p[j,t,arm]-d))<1.e-9 and
                        np.max(abs(z["rotation"][j, case, ix, arm]-m @ r[j,t,arm]))<1.e-9,
                        "packet clock/pose mismatch")


def measure(z):
    """Mean distance across both arms, all ticks in scope and equally weighted origins."""
    mm = lambda x: np.linalg.norm(x, axis=-1)*1000.
    pos = z["pos"]
    cmd = mm(pos-z["cmd"])
    demo = mm(pos-z["demo"][:, None])
    paired = mm(pos[:, 1]-pos[:, 0])
    return dict(branches=32, command_mm=float(cmd[:, 0].mean()),
                demonstration_mm=float(demo[:, 0].mean()),
                pulse_command_mm=float(cmd[:, 1].mean()),
                pulse_demonstration_mm=float(demo[:, 1].mean()),
                recovery_mm=float(paired[:, -10:].mean()),
                peak_mm=float(paired.mean(-1).max(-1).mean()),
                ik_pct=float(z["ik"].mean()*100.))


def probe(w, old, name, infer, replay=False):
    from coords03 import geometry
    from data22 import load, record, read, save
    from plant09 import Plant
    require(name in ("actor", "aligned"), "unregistered physics probe")
    rows = [a for a in read(w/"source.json") if a["tag"]=="real_check" and a["task"]=="fruit"][8:]
    require([a["key"] for a in rows]==[f"fruit_real_check_{j:02d}" for j in range(8, 24)],
            "physics selection")
    starts, reference = [], []
    for row in rows:
        c = record(row)
        t = c["t"][7]
        starts.append(c["x"][t, np.r_[14:20, 21:27]])
        # Sealed off from the controller. Only the scorer receives these positions.
        reference.append(c["x"][t:t+21, [0, 1, 2, 7, 8, 9]].reshape(21, 2, 3))
    initial = np.stack(starts)
    x = load(old/"fruit.npz")["real_check_obs"][INDEX]
    require(np.array_equal(initial.clip(-5, 5).astype("f"), x[:, 14:26]) and
            np.max(abs(x[:, :14].reshape(16, 2, 7)[..., :3]*.25-np.stack(reference)[:, 0]))<2.e-6,
            "packet/initial state mismatch")
    path = w/f"plant_{name}.npz"
    chains = geometry()
    ticks = np.arange(2, 61, 2)
    a, b = divmod(ticks, 3)
    ref = np.stack(reference)
    demo = ref[:, a]+(ref[:, a+(b!=0)]-ref[:, a])*b[None, :, None, None]/3.
    if replay:
        z = load(path)
    else:
        plants = [Plant(chains) for _ in INDEX]
        runs = [_run(plants, x, initial, infer, k) for k in (0, 1)]
        z = {key:np.stack([r[key] for r in runs], 1) for key in runs[0]}
        z.update(index=INDEX, demo=demo)
    shapes = dict(pos=(30, 2, 3), cmd=(30, 2, 3), injection=(30, 2, 3), ik=(30,),
                  obs=(4, 344), packet=(4, 5, 2, 7), q60=(61, 12), rotation=(30, 2, 3, 3))
    require(set(z)==set(shapes)|{"index","demo"} and np.array_equal(z["index"], INDEX) and
            np.array_equal(z["demo"], demo) and np.isfinite(demo).all() and z["ik"].dtype==bool and
            all(z[k].shape==(16, 2, *tail) and np.isfinite(z[k]).all() for k,tail in shapes.items()),
            "invalid physics archive")
    require(np.array_equal(z["pos"][:, 0, :11], z["pos"][:, 1, :11]) and
            np.array_equal(z["packet"][:, 0, :2], z["packet"][:, 1, :2]) and
            not np.array_equal(z["obs"][:, 0, 2], z["obs"][:, 1, 2]),
            "noncausal or missing feedback")
    for case in (0, 1):
        _audit(z, chains, x, initial, infer, case)
    if not replay:
        save(path, z)
    return measure(z)
