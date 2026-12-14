"""Grasp/release pose solving for the SO-101 (shared by scene validation and the scripted expert).

Geometry (measured from the official mesh, see scene.py):
  * TCP site = tip of the FIXED jaw. The moving jaw closes toward it.
  * So the TCP must sit `closing_offset` away from the cube centre, on the
    fixed-jaw side, for the cube to end up between the pads.
  * The 5-DOF arm can point straight down only near the table (wrist_flex
    limit), so release/hover poses are allowed to tilt outward.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .kinematics import Kinematics


def approach_rot(approach: np.ndarray, closing: np.ndarray) -> np.ndarray:
    """Rotation (columns = TCP site x,y,z in world) for a given approach + closing direction."""
    x = approach / np.linalg.norm(approach)
    z = closing - x * (closing @ x)
    z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z], axis=1)


def base_frame(model) -> tuple[np.ndarray, float]:
    """World xy of the robot base and its yaw (base may be offset per episode)."""
    bid = model.body("base").id
    q = model.body_quat[bid]
    yaw = 2.0 * np.arctan2(q[3], q[0])
    return model.body_pos[bid][:2].copy(), float(yaw)


def pan_seed(model, xy: np.ndarray) -> float:
    """Shoulder-pan angle pointing roughly at a world xy (positive pan turns toward -y)."""
    bxy, byaw = base_frame(model)
    az = np.arctan2(xy[1] - bxy[1], xy[0] - bxy[0])
    return float(-(az - byaw))


@dataclass
class GraspSolution:
    q_pre: np.ndarray       # 5 arm joints above the cube
    q_grasp: np.ndarray     # 5 arm joints at grasp height
    closing_yaw: float      # world yaw of the jaw-closing axis
    tcp_grasp: np.ndarray   # world TCP target at grasp


class Reach:
    def __init__(self, kin: Kinematics, grasp_cfg: dict, pos_tol=3e-3, rot_tol=5e-2):
        self.K = kin
        self.g = grasp_cfg
        self.pos_tol, self.rot_tol = pos_tol, rot_tol
        m = kin.m
        base = m.body("base").id
        self._robot = {b for b in range(m.nbody) if self._under(m, b, base)}
        self._free = {b for b in range(m.nbody) if m.body_jntadr[b] >= 0
                      and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE}
        self._grip_qadr = m.joint("gripper").qposadr[0]

    @staticmethod
    def _under(m, b, root):
        while b != 0:
            if b == root:
                return True
            b = m.body_parentid[b]
        return False

    def arm_collides(self, q5, grip: float) -> bool:
        """Static check: would the arm at (q5, grip) touch itself, the table or a bin?

        Contacts with free bodies (cubes) are ignored; cube contact is the point of grasping."""
        m, d = self.K.m, self.K.d
        d.qpos[self.K.qadr] = q5
        d.qpos[self._grip_qadr] = grip
        mujoco.mj_forward(m, d)
        for i in range(d.ncon):
            b1, b2 = m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]
            if b1 in self._free or b2 in self._free:
                continue
            if (b1 in self._robot or b2 in self._robot) and d.contact[i].dist < -1e-4:
                return True
        return False

    def _seeds(self, xy, extra=()):
        seeds = []
        for s in self.K.default_seeds():
            s = s.copy()
            s[0] = pan_seed(self.K.m, xy)
            seeds.append(s)
        return list(extra) + seeds

    def _ok(self, pe, re):
        return pe < self.pos_tol and re < self.rot_tol

    @staticmethod
    def jaw_clearance(cube_xy, yaw: float, obstacles) -> float:
        """Free space (m) between obstacles and the jaw footprint for a closing yaw.

        Footprint in (u = closing axis, v = sideways) around the cube centre: the fixed jaw
        sits at u ~ -0.035, the open moving jaw reaches u ~ +0.05. `obstacles` is a list of
        (xy, radius): other cubes are discs of r=0.021 (half-diagonal of a 3 cm cube),
        bin walls are sampled points with a small radius."""
        if not len(obstacles):
            return np.inf
        u = np.array([np.cos(yaw), np.sin(yaw)])
        v = np.array([-u[1], u[0]])
        best = np.inf
        for xy, r in obstacles:
            rel = np.asarray(xy, float) - cube_xy
            pu, pv = rel @ u, rel @ v
            du = max(-0.035 - pu, 0.0, pu - 0.05)
            dv = max(abs(pv) - 0.008, 0.0)
            best = min(best, np.hypot(du, dv) - r)
        return best

    def solve_grasp(self, cube_xy, cube_yaw: float, cube_z: float = 0.015,
                    tip_z: float | None = None, lateral_offset: float = 0.0,
                    obstacles=(), grip_open: float = 1.0) -> GraspSolution | None:
        """Top-down grasp. Tries the 4 face-aligned closing yaws; returns the first feasible.

        Yaws whose open jaws would hit a neighbouring cube are tried last; among the rest,
        closing axes near tangential are preferred (least wrist roll).
        lateral_offset shifts the TCP along the closing axis (used by the expert to make
        deliberately offset grasps)."""
        tip_z = self.g["tip_z"] if tip_z is None else tip_z
        cube_xy = np.asarray(cube_xy, float)
        bxy, _ = base_frame(self.K.m)
        radial = np.arctan2(cube_xy[1] - bxy[1], cube_xy[0] - bxy[0])
        yaws = [cube_yaw + k * np.pi / 2 for k in range(4)]

        def key(y):
            clear = self.jaw_clearance(cube_xy, y, obstacles)
            return (clear < 0.004, -min(clear, 0.02), abs(np.angle(np.exp(1j * (y - radial - np.pi / 2)))))
        yaws.sort(key=key)
        for yaw in yaws:
            closing = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            R = approach_rot(np.array([0.0, 0.0, -1.0]), closing)
            tcp_xy = cube_xy - (self.g["closing_offset"] + lateral_offset) * closing[:2]
            tcp = np.array([tcp_xy[0], tcp_xy[1], tip_z])
            qg, pe, re = self.K.ik_multi(tcp, R, self._seeds(tcp_xy), pos_tol=self.g.get("ik_pos_tol", 1e-3) / 2)
            if not (pe < self.g.get("ik_pos_tol", self.pos_tol) and re < self.rot_tol):
                continue
            pre = tcp + [0, 0, self.g["pregrasp_tip_z"] - tip_z]
            qp, pe, re = self.K.ik_multi(pre, R, self._seeds(tcp_xy, [qg]))
            if not self._ok(pe, re):
                continue
            if self.arm_collides(qg, grip_open) or self.arm_collides(qp, grip_open):
                continue
            return GraspSolution(qp, qg, float(yaw), tcp)
        return None

    def solve_hover(self, xy, tip_z: float, q_hint=None, max_tilt=None) -> tuple[np.ndarray, float] | None:
        """TCP above xy at height tip_z, pointing as close to straight down as reachable.

        Tries tilt 0, +-0.2, +-0.4 ... rad (tilting outward/inward along the radial direction)."""
        xy = np.asarray(xy, float)
        max_tilt = self.g["max_release_tilt"] if max_tilt is None else max_tilt
        bxy, _ = base_frame(self.K.m)
        az = np.arctan2(xy[1] - bxy[1], xy[0] - bxy[0])
        radial = np.array([np.cos(az), np.sin(az), 0.0])
        tangential = np.array([-np.sin(az), np.cos(az), 0.0])
        extra = [q_hint] if q_hint is not None else []
        tilts = [0.0]
        for t in np.arange(0.2, max_tilt + 1e-6, 0.2):
            tilts += [t, -t]
        for tilt in tilts:
            approach = np.sin(tilt) * radial + np.array([0, 0, -np.cos(tilt)])
            R = approach_rot(approach, tangential)
            q, pe, re = self.K.ik_multi(np.array([xy[0], xy[1], tip_z]), R, self._seeds(xy, extra))
            if self._ok(pe, re):
                return q, float(tilt)
        return None

    def solve_release(self, bin_xy, q_hint=None):
        return self.solve_hover(bin_xy, self.g["release_tip_z"], q_hint)
