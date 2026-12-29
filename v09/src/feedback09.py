"""One-second counterfactual rollouts. Only logged mode reads later demonstrations."""
import numpy as np
from scipy.spatial.transform import Rotation
from curve07 import anchors, slopes, sample, KNOTS
from stream08 import evaluate, fade

XYZ = [0, 1, 2, 7, 8, 9]
SCHEMES = ("logged", "one", "ee", "dq", "smooth", "burst", "repair", "limit")
GRID = np.arange(2, 61, 2)


def times(name):
    """(observation unit, arrival unit). Commands at unit a act over [a, a+2]."""
    if name not in SCHEMES:
        raise ValueError("policy")
    if name == "one":
        return [(0, 0)]
    if name in ("burst", "repair", "limit"):
        return [(0, 0), (45, 50)]
    return [(0, 0), (15, 16), (30, 30), (45, 46)]


def euler(x):
    return Rotation.from_euler("xyz", x[:14].reshape(2, 7)[:, 3:6]).as_matrix()


def tr(r):
    return r.swapaxes(-2, -1)


def observe(current, prior):
    """Build the same real-time 52 slots as the original 20 Hz cache."""
    q, p, r, g = current
    qq, pp, rr, gg = prior
    ee = np.column_stack((p, Rotation.from_matrix(r).as_euler("xyz"), g))
    delta = np.column_stack((p-pp, Rotation.from_matrix(r @ tr(rr)).as_rotvec(), g-gg))
    return np.concatenate((ee.ravel(), q, delta.ravel(), (q-qq+np.pi) % (2*np.pi)-np.pi)).astype("f")


def motion(x, pred, weights, origin, arrival, end, prev, smooth):
    """XYZ via V0.7 knots. Rotation on the shortest arc, jaw linearly interpolated."""
    p = anchors(pred[None], x[None], weights)+x[XYZ].astype(float)
    v = slopes(p)
    tick = np.arange(arrival+2, end+1, 2)
    age = (tick-origin)/3.
    row = np.zeros(len(age), int)
    cmd = sample(p, v, row, age, "hermite" if smooth else "linear")
    if smooth and prev is not None:
        a, b, start = prev
        # Each active interval exceeds the 100 ms correction length.
        old = evaluate(a, b, row[:1], np.array([(arrival-start)/3.]))
        new = evaluate(p, v, row[:1], np.array([(arrival-origin)/3.]), right=True)
        cmd += fade(old[0]-new[0], old[1]-new[1], (tick-arrival)/3., 2.)[0]
    q = np.zeros((5, 2, 7))
    q[1:] = pred.reshape(4, 2, 7)
    rotations = Rotation.from_rotvec(q[:, :, 3:6].reshape(-1, 3)).as_matrix().reshape(5, 2, 3, 3)
    rel = Rotation.from_matrix((rotations[1:] @ tr(rotations[:-1])).reshape(-1, 3, 3))
    log = rel.as_rotvec().reshape(4, 2, 3)
    j = np.searchsorted(KNOTS[1:-1], age)
    f = (age-KNOTS[j])/(KNOTS[j+1]-KNOTS[j])
    delta = Rotation.from_rotvec((f[:, None, None]*log[j]).reshape(-1, 3)).as_matrix()
    rot = delta.reshape(-1, 2, 3, 3) @ rotations[j] @ euler(x)
    jaw = x[[6, 13]]+(1-f[:, None])*q[j, :, 6]+f[:, None]*q[j+1, :, 6]
    return cmd.reshape(-1, 2, 3), rot, jaw, (p, v, origin)


def rollout(plant, first, start, predict, scheme, weights, bound, logged=None):
    """Seed only from the initial observation and its causal history."""
    plant.reset(first[14:26])
    q0, p0, r0 = plant.observe()
    shift = first[XYZ].reshape(2, 3)-p0
    ref = tr(r0) @ euler(first)
    old_cmd = p0+shift
    old_jaw = first[[6, 13]].astype(float)
    trace, commands, recall = [], [], {}
    capped = clipped = 0
    plans = times(scheme)
    prior = None
    for num, (origin, arrival) in enumerate(plans):
        end = plans[num+1][1] if num+1 < len(plans) else 60
        if origin == 0:
            x = first
        elif scheme == "logged":
            x = logged[origin//3]
        else:
            x = observe(recall[origin], recall[origin-3])
        pred = predict(x, start, "ee" if scheme == "ee" else "dq")
        pos, rot, jaw, prior = motion(x, pred, weights, origin, arrival, end, prior,
                                      scheme in ("smooth", "repair", "limit"))
        for j in range(len(pos)):
            unit = arrival+2*j+2
            cmd = pos[j]
            if scheme == "limit":
                step = cmd-old_cmd
                ratio = np.linalg.norm(step, axis=1, keepdims=True)*30000/bound
                capped += int(ratio.max() > 1.)
                cmd = old_cmd+step/np.maximum(1., ratio)
            clipped += int(plant.step(cmd-shift, rot[j] @ tr(ref)))
            q, p, r = plant.observe()
            if unit % 3 == 0:
                recall[unit] = q, p+shift, r @ ref, jaw[j]
            if (unit-1) % 3 == 0:
                qm, pm, rm = plant.half()
                recall[unit-1] = qm, pm+shift, rm @ ref, (jaw[j]+old_jaw)*.5
            trace.append(p+shift)
            commands.append(cmd)
            old_jaw, old_cmd = jaw[j], cmd
    return np.array(trace), np.array(commands), clipped, capped
