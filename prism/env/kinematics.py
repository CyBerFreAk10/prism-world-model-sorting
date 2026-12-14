"""Forward / inverse kinematics for the SO-101 using MuJoCo's own model.

IK is damped least squares (DLS) on the `gripperframe` site. It runs on a
private MjData so it never disturbs the simulation state.

Gripper frame convention (from probing the official MJCF):
  site +x = approach direction (points out of the fingers)
  site +z = jaw closing direction
So a top-down grasp means site x -> world -z, and the yaw of the jaw-closing
axis in the table plane is the free "grasp yaw".
"""
from __future__ import annotations

import mujoco
import numpy as np

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER_JOINT = "gripper"
TCP_SITE = "gripperframe"


def topdown_rot(yaw: float) -> np.ndarray:
    """Rotation matrix (columns = site axes in world) for a vertical, downward grasp."""
    x = np.array([0.0, 0.0, -1.0])
    z = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


class Kinematics:
    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.d = mujoco.MjData(model)
        self.qadr = np.array([model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.dofadr = np.array([model.joint(j).dofadr[0] for j in ARM_JOINTS])
        self.lo = np.array([model.joint(j).range[0] for j in ARM_JOINTS])
        self.hi = np.array([model.joint(j).range[1] for j in ARM_JOINTS])
        self.site = model.site(TCP_SITE).id
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))

    def fk(self, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (tcp_pos, tcp_rotmat) for 5 arm joint angles."""
        self.d.qpos[self.qadr] = q_arm
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def _rot_err(self, R_target: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
        # Angular-velocity-like error vector that rotates R_cur onto R_target.
        q_err = np.zeros(4)
        mujoco.mju_mat2Quat(q_err, (R_target @ R_cur.T).flatten())
        v = np.zeros(3)
        mujoco.mju_quat2Vel(v, q_err, 1.0)
        return v

    def ik(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None,
        q_init: np.ndarray,
        iters: int = 150,
        damping: float = 0.02,
        rot_weight: float = 0.2,
        pos_tol: float = 1e-3,
        rot_tol: float = 2e-2,
    ) -> tuple[np.ndarray, float, float]:
        """Damped least squares IK. Returns (q_arm, pos_err[m], rot_err[rad])."""
        q = np.clip(np.asarray(q_init, float).copy(), self.lo, self.hi)
        pe = re = np.inf
        for _ in range(iters):
            self.d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            p = self.d.site_xpos[self.site]
            R = self.d.site_xmat[self.site].reshape(3, 3)
            e_p = target_pos - p
            pe = float(np.linalg.norm(e_p))
            if target_rot is not None:
                e_r = self._rot_err(target_rot, R)
                re = float(np.linalg.norm(e_r))
            else:
                e_r, re = np.zeros(3), 0.0
            if pe < pos_tol and re < rot_tol:
                break
            mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.site)
            Jp = self._jp[:, self.dofadr]
            if target_rot is not None:
                J = np.vstack([Jp, rot_weight * self._jr[:, self.dofadr]])
                e = np.concatenate([e_p, rot_weight * e_r])
            else:
                J, e = Jp, e_p
            # DLS: dq = J^T (J J^T + lambda^2 I)^-1 e  -- stable near singularities.
            dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(J.shape[0]), e)
            q = np.clip(q + dq, self.lo, self.hi)
        return q, pe, re

    def ik_multi(self, target_pos, target_rot, seeds, **kw):
        """IK from several initial guesses; return the lowest-error solution."""
        best = None
        for s in seeds:
            q, pe, re = self.ik(target_pos, target_rot, s, **kw)
            score = pe + 0.05 * re
            if best is None or score < best[3]:
                best = (q, pe, re, score)
            if pe < 1e-3 and re < 2e-2:
                break
        return best[0], best[1], best[2]

    def default_seeds(self) -> list[np.ndarray]:
        # A handful of "elbow-up, wrist pointing down" postures that work as IK starts.
        return [
            np.array([0.0, -0.3, 0.6, 1.2, 0.0]),
            np.array([0.0, 0.3, 0.0, 1.3, 0.0]),
            np.array([0.0, -0.8, 1.2, 0.9, 0.0]),
            np.array([0.0, 0.8, -0.6, 1.4, 0.0]),
        ]
