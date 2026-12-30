"""Causal one-second goal tracking using the V0.9 observation and control clock."""
import numpy as np
from feedback09 import XYZ, rollout as replay09


SCHEMES = ("one", "smooth", "linear_goal", "blind", "guided", "reflect")
WEIGHTS = (1., .5, 0., 0.)


class _Execution:
    """Change the plant input only. Feedback still observes actual motion."""

    def __init__(self, plant, first, disturbance, warm):
        self.plant = plant
        self.observe = plant.observe
        self.half = plant.half
        self.velocity = 20.*first[40:52].astype(float) if warm else None
        self.offset = .02*disturbance
        self.tick = 0

    def reset(self, q):
        self.tick = 0
        self.plant.reset(q)
        if self.velocity is not None:
            self.plant.d.qvel[:] = self.velocity
            self.plant._mj.mj_forward(self.plant.m, self.plant.d)

    def step(self, xyz, rot):
        self.tick += 1
        if self.offset and 5 <= self.tick <= 8:
            xyz = xyz.copy()
            xyz[0, 1] += self.offset
            xyz[1, 1] -= self.offset
        return self.plant.step(xyz, rot)


def rollout(plant, first, start, predict, mode, disturbance, warm=False):
    """Return observed XYZ, nominal XYZ, limited IK ticks and initial goal.

    The callback receives (current observation, initial jaws, phase, goal,
    mode). Phase zero always uses the unmodified baseline forecast. Subsequent
    phases receive copies of the absolute two-arm XYZ endpoint of that forecast.
    The function accepts no future observations, demonstration labels or score.
    """
    if mode not in SCHEMES or disturbance not in (-1, 0, 1):
        raise ValueError("invalid mode or disturbance")
    executor = _Execution(plant, first, disturbance, warm)
    goal = None
    phase = 0

    def infer(x, jaws, _):
        nonlocal goal, phase
        pred = np.asarray(predict(x, jaws, phase, None if goal is None else goal.copy(), mode))
        if pred.shape != (56,) or not np.isfinite(pred).all():
            raise ValueError("expected 56 finite predictions")
        if phase == 0:
            goal = first[XYZ].astype(float)+pred[42:][XYZ]
        phase += 1
        return pred

    scheme = "one" if mode == "one" else "smooth"
    pos, cmd, ik, _ = replay09(executor, first, start, infer, scheme, WEIGHTS, None)
    if executor.tick != 30 or phase != (1 if mode == "one" else 4):
        raise RuntimeError("unexpected V0.9 control clock")
    return pos, cmd, ik, goal
