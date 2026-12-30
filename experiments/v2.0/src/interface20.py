"""Offline state contract. No device transports, privileged object state or labels."""
from dataclasses import dataclass
from typing import Protocol
import numpy as np


def require(condition):
    if not condition:
        raise ValueError("unaligned or invalid observation")


@dataclass(frozen=True)
class Observation:
    episode: np.ndarray
    seconds: np.ndarray       # episode clock (N,3), latest is the prediction origin
    joint_seconds: np.ndarray
    robot: np.ndarray         # EE14, q12, past EE delta14, past wrapped dq12
    grid: np.ndarray          # latest front frame, 48 x 4
    objects: np.ndarray       # front image plane, 12 x 16. See encode.
    bounds: np.ndarray        # normalized xyxy, not metric 3D coordinates
    relation_valid: np.ndarray  # N x 12 x 2. Never zero-impute an unknown metric relation.
    camera: str = "front_uncalibrated"
    axes: str = "canonical_arm_bases_xyz_m_rpy_rad_grip_recorded"

    def design(self, mode):
        modes = ("state","grid","object")
        require(mode in modes)
        features = {"state": np.zeros_like(self.grid), "object": self.objects, "grid": self.grid}
        n = len(self.robot)
        flag = np.broadcast_to(np.eye(3)[modes.index(mode)],(n,3))
        # Fixed units only. No domain, trajectory index, timestamp or estimated statistics.
        scale = np.array(([.25]*3+[1.]*3+[5.])*2+[1.]*12+
                         ([.01]*3+[.1]*3+[.25])*2+[.1]*12)
        visual = features[mode].reshape(n,192)
        return np.column_stack((self.robot/scale, flag, visual)).clip(-5,5).astype("f")


class FutureState(Protocol):
    def predict(self, history: Observation, horizon_s: float) -> np.ndarray:
        """H-JEPA port. Return a batch of future representations."""
        ...


class ActionChunk(Protocol):
    def generate(self, history: Observation, latent: np.ndarray,
                 goal_xyz_m: np.ndarray, ticks: int) -> np.ndarray:
        """INTACT port. Return planned EE14 chunks [batch,ticks,14] at 30 Hz."""
        ...


def encode(robot, episode, frame, grid, tracks, boxes, links, simulated):
    n = len(robot)
    require(n>0 and frame.shape==episode.shape==(n,) and frame.min()>=2
            and robot.shape==(n,52) and grid.shape==(n,192) and tracks.shape==(n,3,12,16)
            and boxes.shape==(n,3,12,4) and links.shape==(n,2,12)
            and links.dtype.kind=="i" and links.min()>=-1 and links.max()<12
            and all(np.isfinite(a).all() for a in (robot,frame,grid,tracks,boxes)))
    # Each slot carries visibility, xy centroid, wh, area, extent, RGB, valid
    # velocity, vx, vy, continuity proxy, long-baseline vx, vy. Velocities
    # in normalized image widths and heights per second. Missing matches masked.
    now = tracks[:,2]
    valid = now[:,:,0].astype(bool)
    require(np.array_equal(valid, now[:,:,0]) and not now[~valid].any())
    a = np.arange(n)[:,None]
    j = links[:,1]
    prev = tracks[a,1,j.clip(min=0)]
    k = links[a,0,j.clip(min=0)]
    ok = j>=0
    full = ok & (k>=0)
    first = tracks[a,0,k.clip(min=0)]
    require((~ok | (valid & (prev[:,:,0]==1))).all() and (~full | (first[:,:,0]==1)).all())
    obj = np.zeros_like(now)
    obj[:,:,:10] = now[:,:,:10]
    obj[:,:,10] = ok
    obj[:,:,11:13] = (now[:,:,1:3]-prev[:,:,1:3])*20*ok[:,:,None]
    obj[:,:,13] = ok*.5+full*.5
    obj[:,:,14:] = (now[:,:,1:3]-first[:,:,1:3])*10*full[:,:,None]
    clock = (frame[:,None]+np.arange(-2,1))/20
    return Observation(episode,clock,clock[:,1 if simulated else 2],robot,
                       grid.reshape(n,48,4),obj,boxes[:,2],np.zeros((n,12,2),bool))


def goal(proposal, normalized_delta):
    require(proposal.shape==normalized_delta.shape==(len(proposal),6) and
            np.isfinite(normalized_delta).all() and np.isfinite(proposal).all())
    y = normalized_delta.astype(float).reshape(-1,2,3)
    scale = .10/np.maximum(1.,.25*np.linalg.norm(y,axis=-1,keepdims=True))
    return proposal+(scale*y).reshape(-1,6)
