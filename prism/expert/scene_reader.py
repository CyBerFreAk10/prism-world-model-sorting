"""What the scripted expert 'sees': cubes and bins read from the live MuJoCo scene.

The expert is privileged (it reads object poses from the simulator, as a human
teleoperator would see them), but it does NOT know which bin is which colour by
name or slot order. Each episode it reads every bin's wall colour and every
cube's colour from the rendered materials, and matches cube -> bin by RGB
similarity. The inferred bin order is logged and compared with ground truth.
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass

import mujoco
import numpy as np


def hue_name(rgb) -> str:
    """Coarse colour name from hue, for logging only (matching uses raw RGB)."""
    h, s, _ = colorsys.rgb_to_hsv(*rgb[:3])
    if s < 0.3:
        return "grey"
    h *= 360
    if h < 30 or h >= 330:
        return "red"
    if 75 <= h < 165:
        return "green"
    if 195 <= h < 260:
        return "blue"
    return f"hue{int(h)}"


@dataclass
class CubeView:
    body_id: int
    rgb: np.ndarray
    pos: np.ndarray
    quat: np.ndarray
    target_bin_xy: np.ndarray
    target_bin_idx: int        # index into SceneView.bins

    @property
    def grasp_yaw(self) -> float:
        """Yaw of a horizontal cube face normal (valid even if the cube landed on another face)."""
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.quat)
        R = R.reshape(3, 3)
        up = int(np.argmax(np.abs(R[2])))           # cube axis closest to vertical
        side = R[:, (up + 1) % 3]                   # any other axis is (nearly) horizontal
        return float(np.arctan2(side[1], side[0]))

    @property
    def tilt(self) -> float:
        """Angle between the most vertical cube axis and world z (0 = resting flat)."""
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.quat)
        return float(np.arccos(min(1.0, np.max(np.abs(R.reshape(3, 3)[2])))))


@dataclass
class BinView:
    body_id: int
    rgb: np.ndarray
    xy: np.ndarray
    name_from_colour: str


@dataclass
class SceneView:
    cubes: list
    bins: list

    def bin_order_left_to_right(self) -> list:
        """Colour names of bins as they appear left->right in the overhead image (+y is left)."""
        return [b.name_from_colour for b in sorted(self.bins, key=lambda b: -b.xy[1])]


def _body_rgb(m: mujoco.MjModel, body_id: int, wall_only: bool) -> np.ndarray:
    cols = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != body_id or m.geom_group[g] == 3:
            continue
        if wall_only and m.geom_size[g][2] < 0.005:   # skip the thin, lighter floor plate
            continue
        mat = m.geom_matid[g]
        cols.append(m.mat_rgba[mat][:3] if mat >= 0 else m.geom_rgba[g][:3])
    return np.mean(cols, axis=0)


def read_scene(m: mujoco.MjModel, d: mujoco.MjData) -> SceneView:
    bins, cubes = [], []
    for b in range(m.nbody):
        name = m.body(b).name
        if name.startswith("bin_"):          # structural lookup only; colour comes from material
            rgb = _body_rgb(m, b, wall_only=True)
            bins.append(BinView(b, rgb, m.body_pos[b][:2].copy(), hue_name(rgb)))
    for b in range(m.nbody):
        jnt = m.body_jntadr[b]
        if jnt >= 0 and m.jnt_type[jnt] == mujoco.mjtJoint.mjJNT_FREE:
            rgb = _body_rgb(m, b, wall_only=False)
            k = int(np.argmin([np.linalg.norm(rgb - bn.rgb) for bn in bins]))
            cubes.append(CubeView(b, rgb, d.xpos[b].copy(), d.xquat[b].copy(), bins[k].xy.copy(), k))
    return SceneView(cubes, bins)
