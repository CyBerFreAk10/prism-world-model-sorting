"""Observation -> object state for the planner (no ground truth used).

Inputs per cycle: overhead RGB image, 5 arm joint angles, gripper angle, plus a
one-time calibration (camera model + robot base pose, as from a real hand-eye
calibration after placing the robot).

State vector (28 floats, fixed slot order red, green, blue):
  per cube  (x6):  x, y, z, visible, held, age_s     (age_s = seconds since last seen, capped)
  per bin   (x2):  x, y
  gripper   (x4):  tcp_x, tcp_y, tcp_z, gripper_q
Colour identity is the slot index; positions are re-measured every cycle, so a
shuffled bin order shows up immediately (nothing is memorised except 'last seen').
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from prism.env.kinematics import Kinematics
from prism.env.scene import build_model

from .camera import Camera
from .segment import COLOURS, colour_masks, detect_bin, detect_cube, normalise, ring_template, wall_band_mask

AGE_CAP_S = 10.0
STATE_NAMES = ([f"cube_{c}_{k}" for c in COLOURS for k in ("x", "y", "z", "visible", "held", "age_s")]
               + [f"bin_{c}_{k}" for c in COLOURS for k in ("x", "y")]
               + ["tcp_x", "tcp_y", "tcp_z", "gripper_q"])


@dataclass
class CubeState:
    pos: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    visible: bool = False
    held: bool = False
    age: float = np.inf          # seconds since last seen
    blob_area: int = 0
    partial: bool = False        # seen, but only partly (position kept from the last full view if consistent)


@dataclass
class BinState:
    xy: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))
    visible: bool = False
    score: float = 0.0


@dataclass
class StateEstimate:
    cubes: dict
    bins: dict
    tcp: np.ndarray
    gripper: float

    def vector(self) -> np.ndarray:
        v = []
        for c in COLOURS:
            s = self.cubes[c]
            p = np.nan_to_num(s.pos, nan=0.0)
            v += [*p, float(s.visible), float(s.held), min(s.age, AGE_CAP_S)]
        for c in COLOURS:
            v += list(np.nan_to_num(self.bins[c].xy, nan=0.0))
        v += [*self.tcp, self.gripper]
        return np.asarray(v, np.float32)


class Perception:
    def __init__(self, env_cfg: dict, perc_cfg: dict):
        self.cfg = perc_cfg
        self.cam = Camera.from_config(env_cfg["camera"])
        self.dt = 1.0 / env_cfg["physics"]["control_hz"]
        # Private robot model for forward kinematics only (never stepped).
        self.model = build_model(env_cfg)
        self.kin = Kinematics(self.model)
        self.base_id = self.model.body("base").id
        self.base_pos0 = self.model.body_pos[self.base_id].copy()
        self.grip_qadr = self.model.joint("gripper").qposadr[0]
        b = perc_cfg["bins"]
        self.tmpl = ring_template(b["outer_px"], b["ring_width_px"])
        self.reset()

    # ------------------------------------------------------------------ calibration
    def set_calibration(self, base_offset) -> None:
        """Robot base pose relative to nominal: (dx, dy, dyaw). Measured once per setup."""
        dx, dy, dyaw = base_offset
        self.model.body_pos[self.base_id] = self.base_pos0 + [dx, dy, 0.0]
        self.model.body_quat[self.base_id] = [np.cos(dyaw / 2), 0, 0, np.sin(dyaw / 2)]

    def reset(self) -> None:
        self.cubes = {c: CubeState() for c in COLOURS}
        self.bins = {c: BinState() for c in COLOURS}
        self.prev_q = None

    # ------------------------------------------------------------------ helpers
    def tcp_pose(self, joint_pos, gripper):
        self.kin.d.qpos[self.grip_qadr] = gripper
        return self.kin.fk(np.asarray(joint_pos, float))

    def held_point(self, tcp, R) -> np.ndarray:
        return tcp + R @ np.asarray(self.cfg["held"]["offset_site"])

    # ------------------------------------------------------------------ main update
    def update(self, image: np.ndarray, joint_pos, gripper: float) -> StateEstimate:
        sc, hc, geo = self.cfg["seg"], self.cfg["held"], self.cfg["geometry"]
        oc = self.cfg["occlusion"]
        img = normalise(image, sc.get("normalise"))
        masks = colour_masks(img, sc)
        tcp, R = self.tcp_pose(joint_pos, gripper)
        grip_pt = self.held_point(tcp, R)

        # Gripper closed on something ~3 cm wide, not moving, and lifted.
        dq = 0.0 if self.prev_q is None else abs(gripper - self.prev_q)
        closed_on_cube = (hc["q_band"][0] <= gripper <= hc["q_band"][1] and dq <= hc["max_dq"]
                          and tcp[2] >= hc["min_tcp_z"])
        self.prev_q = gripper

        dets = {}
        self.debug = {}     # raw detections (pixels), for calibration/analysis only
        for c in COLOURS:
            # --- bin (static, so a low-score frame keeps the previous estimate)
            bd = detect_bin(masks[c], self.tmpl)
            bs = self.bins[c]
            if bd is not None and bd.score >= self.cfg["bins"]["min_score"]:
                bs.xy = self.cam.unproject_to_plane(bd.uv, geo["bin_plane_z"])[0, :2]
                bs.visible, bs.score = True, bd.score
                band = wall_band_mask(masks[c].shape, bd.uv, self.tmpl, self.cfg["bins"]["band_dilate_px"])
            else:
                bs.visible = False
                band = None
                if not np.any(np.isnan(bs.xy)):
                    uv = self.cam.project(np.array([*bs.xy, geo["bin_plane_z"]]))[0]
                    band = wall_band_mask(masks[c].shape, uv, self.tmpl, self.cfg["bins"]["band_dilate_px"])
            dets[c] = detect_cube(masks[c], band, sc)
            self.debug[c] = dict(cube_uv=None if dets[c] is None else dets[c].uv,
                                 bin_uv=None if bd is None else bd.uv, bin_score=0.0 if bd is None else bd.score)

        # --- which cube (if any) is in the gripper: closest to the grip point
        held_c = None
        if closed_on_cube:
            cands = []
            for c in COLOURS:
                prev = self.cubes[c]
                p = (self.cam.unproject_to_plane(dets[c].uv, geo["cube_plane_z"])[0] if dets[c] is not None
                     else prev.pos)
                full_far = (dets[c] is not None and dets[c].area >= oc["full_frac"] * oc["full_area_px"]
                            and np.linalg.norm(p[:2] - grip_pt[:2]) > hc["detach_radius"])
                if full_far:    # clearly seen elsewhere on the table: not in the gripper
                    continue
                if prev.held:   # already held: stays held while the gripper stays closed
                    cands.append((-1.0, c))
                elif not np.any(np.isnan(p)):
                    d = np.linalg.norm(p[:2] - grip_pt[:2])
                    if d < hc["attach_radius"]:
                        cands.append((d, c))
            if cands:
                held_c = min(cands)[1]

        for c in COLOURS:
            s = self.cubes[c]
            det = dets[c]
            if c == held_c:
                s.pos, s.held, s.visible = grip_pt.copy(), True, det is not None
                s.age = 0.0
            else:
                was_held = s.held
                s.held = False
                if det is not None:
                    p_new = self.cam.unproject_to_plane(det.uv, geo["cube_plane_z"])[0]
                    p_new[2] = geo["cube_centre_z"]
                    full = det.area >= oc["full_frac"] * oc["full_area_px"]
                    # A partly hidden cube shows a sliver whose centroid is off-centre. If the
                    # sliver is consistent with where we last saw the whole cube, the cube has
                    # not moved (it isn't held), so keep that better estimate.
                    # 'Consistent' = the sliver lies inside the old cube's image footprint
                    # (disc of the cube's half-diagonal). A nudged cube's sliver sticks out of it.
                    consistent = False
                    if not np.any(np.isnan(s.pos)) and det.pixels is not None:
                        uv_old = self.cam.project(np.array([s.pos[0], s.pos[1], geo["cube_plane_z"]]))[0]
                        ys, xs = np.nonzero(det.pixels)
                        r = np.hypot(xs + 0.5 - uv_old[0], ys + 0.5 - uv_old[1])
                        consistent = np.mean(r <= oc["footprint_radius_px"]) >= oc["inside_frac"]
                    if full or not consistent or was_held:
                        s.pos = p_new
                    s.visible, s.age, s.blob_area = True, 0.0, det.area
                    s.partial = not full
                else:
                    if was_held:      # just released and not seen yet: best guess is below the gripper
                        s.pos = np.array([grip_pt[0], grip_pt[1], geo["cube_centre_z"]])
                    s.visible = False
                    s.age = s.age + self.dt if np.isfinite(s.age) else np.inf
        return StateEstimate({c: CubeState(self.cubes[c].pos.copy(), self.cubes[c].visible, self.cubes[c].held,
                                           self.cubes[c].age, self.cubes[c].blob_area) for c in COLOURS},
                             {c: BinState(self.bins[c].xy.copy(), self.bins[c].visible, self.bins[c].score)
                              for c in COLOURS},
                             tcp, float(gripper))
