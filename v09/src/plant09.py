"""Headless dual-arm MuJoCo tracking proxy with measured joint feedback.

Only the rigid transforms come from the reference USD. Inertia, actuator
gains and limits are experimental assumptions. No contacts, gravity, jaw,
absolute joint stops, device commands or rendering.
"""
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from coords03 import SIDES, anchor


HZ = 30
SUBSTEPS = 10
ROT_WEIGHT = .10
DAMPING = .02
MAX_DELTA = 3.0/HZ
IDENTITY = np.eye(3)
REGULARIZER = DAMPING**2*np.eye(6)


def _vec(x):
    return " ".join(str(float(v)) for v in x)


def _pose(transform):
    # SciPy orders quaternion components xyzw, MJCF uses wxyz.
    quat = Rotation.from_matrix(transform[:3, :3]).as_quat()
    return dict(pos=_vec(transform[:3, 3]), quat=_vec(np.roll(quat, 1)))


def xml(chains):
    root = ET.Element("mujoco", model="sim09_dual_arm_tracking")
    ET.SubElement(root, "compiler", angle="radian", autolimits="false")
    opt = ET.SubElement(root, "option", gravity="0 0 0", integrator="implicitfast",
                        timestep=str(1/(HZ*SUBSTEPS)))
    ET.SubElement(opt, "flag", contact="disable")
    world = ET.SubElement(root, "worldbody")
    actuators = ET.SubElement(root, "actuator")
    for side in SIDES:
        body = world
        frame = np.eye(4)
        count = 0
        for joint in chains[side+"_arm"]:
            frame = frame @ anchor(joint["a"])
            if joint["kind"] == "PhysicsRevoluteJoint":
                name = f"{side}_{count}"
                axis = IDENTITY["XYZ".index(joint["axis"])]
                # This body sits at the pivot. Fold all fixed transforms up to
                # the next pivot (or the final site) into a single frame.
                body = ET.SubElement(body, "body", name=name, **_pose(frame))
                ET.SubElement(body, "inertial", pos="0 0 0", mass="0.1",
                              diaginertia="0.0012 0.0012 0.0012")
                ET.SubElement(body, "joint", name=name, type="hinge", axis=_vec(axis),
                              armature="0.045", damping="1")
                ET.SubElement(actuators, "position", joint=name, kp="500", kv="11")
                count += 1
                frame = np.eye(4)
            elif joint["kind"] != "PhysicsFixedJoint":
                raise ValueError("unsupported joint type")
            frame = frame @ np.linalg.inv(anchor(joint["b"]))
        if count != 6:
            raise ValueError("expected six revolute joints per arm")
        ET.SubElement(body, "site", name=side+"_tip", size="0.001", **_pose(frame))
    return ET.tostring(root, encoding="unicode")


def _controlled_step(jac, residual):
    jt = jac.transpose(0, 2, 1)
    # Explicit singleton column keeps NumPy 1.x and 2.x solve semantics equal.
    delta = np.linalg.solve(jt @ jac + REGULARIZER, jt @ residual[..., None])[..., 0]
    ratio = np.max(np.abs(delta), axis=1, keepdims=True)/MAX_DELTA
    return delta/np.maximum(1., ratio), bool(np.any(ratio > 1.))


class Plant:
    def __init__(self, chains):
        import mujoco as mj
        self._mj = mj
        self.m = mj.MjModel.from_xml_string(xml(chains))
        self.d = mj.MjData(self.m)
        self._jac = np.empty((2, 6, 12))
        self._local = np.empty((2, 6, 6))
        self._error = np.empty((2, 6))
        self._quat = np.empty(4)
        self._rmat = self.d.site_xmat.reshape(2, 3, 3)
        self.reset(np.zeros(12))

    def reset(self, q12):
        q = np.asarray(q12, dtype=float)
        if q.shape != (12,) or not np.isfinite(q).all():
            raise ValueError("expected 12 finite joint angles")
        q = q.copy()
        self._mj.mj_resetData(self.m, self.d)
        self.d.qpos[:] = q
        self.d.ctrl[:] = q
        self._mj.mj_forward(self.m, self.d)
        self._mid = None

    def observe(self):
        return self.d.qpos.copy(), self.d.site_xpos.copy(), self._rmat.copy()

    def half(self):
        if self._mid is None:
            raise RuntimeError("step must precede half")
        return tuple(a.copy() for a in self._mid)

    def step(self, target_xyz, target_rot):
        """One 30 Hz update. True means an IK command increment was limited."""
        p = np.asarray(target_xyz, dtype=float)
        r = np.asarray(target_rot, dtype=float)
        if (p.shape != (2, 3) or r.shape != (2, 3, 3) or not np.isfinite(p).all()
                or not np.isfinite(r).all()
                or np.max(np.abs(r @ r.transpose(0, 2, 1)-IDENTITY)) > 1e-5
                or np.any(np.linalg.det(r) <= 0)):
            raise ValueError("expected two finite positions and proper rotations")
        mj, m, d = self._mj, self.m, self.d
        self._error[:, :3] = p-d.site_xpos
        relative = r @ self._rmat.transpose(0, 2, 1)
        for arm in (0, 1):
            jac = self._jac[arm]
            mj.mj_jacSite(m, d, jac[:3], jac[3:], arm)
            self._local[arm] = jac[:, arm*6:arm*6+6]
            mj.mju_mat2Quat(self._quat, relative[arm].reshape(9))
            mj.mju_quat2Vel(self._error[arm, 3:], self._quat, 1.)
        self._local[:, 3:] *= ROT_WEIGHT
        self._error[:, 3:] *= ROT_WEIGHT
        delta, clipped = _controlled_step(self._local, self._error)
        d.ctrl[:] = d.qpos + delta.reshape(12)
        for half in (True, False):
            mj.mj_step(m, d, nstep=SUBSTEPS//2)
            # Synchronize site transforms and the Jacobian with integrated q.
            mj.mj_forward(m, d)
            if half:
                self._mid = self.observe()
        if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
            raise FloatingPointError("unstable joint tracking")
        return clipped
