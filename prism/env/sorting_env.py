"""SortingEnv: SO-101 + 3 cubes + 3 bins, gym-style API.

    env = SortingEnv()
    obs = env.reset(seed=3, randomisation_cfg={"mode": "combined", "difficulty": "cluster"})
    obs, info = env.step(action)     # action: 6 joint-position targets [rad]

obs  = {"image": uint8 HxWx3 overhead RGB, "joint_pos": (5,), "gripper": float}
info = {"gt": GroundTruth(...), "t": step index, "scene": SceneConfig dict, ...}

`info["gt"]` holds ground-truth object poses. It is for labels and evaluation
ONLY; the planner must never read it (enforced by a test in Phase 6).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml

from .kinematics import ARM_JOINTS, GRIPPER_JOINT, Kinematics
from .randomisation import SceneConfig, SceneSampler
from .reachability import Reach
from .scene import COLOR_NAMES, REPO_ROOT, build_model

os.environ.setdefault("MUJOCO_GL", "egl")


def load_yaml(path) -> dict:
    with open(REPO_ROOT / path if not Path(path).is_absolute() else path) as f:
        return yaml.safe_load(f)


@dataclass
class GroundTruth:
    cube_pos: dict      # colour -> (3,) world position
    cube_quat: dict     # colour -> (4,) wxyz
    bin_xy: dict        # colour -> (2,)
    tcp_pos: np.ndarray
    held: dict          # colour -> bool (touching both finger pads and off the table)
    in_bin: dict        # colour -> name of bin the cube rests in, or None
    contacts: dict      # summary flags (robot-table, robot-bin, robot-cube, cube-cube)


class SortingEnv:
    def __init__(self, env_cfg: str | dict = "configs/env.yaml",
                 rand_cfg: str | dict = "configs/randomisation.yaml",
                 render_images: bool = True):
        self.cfg = env_cfg if isinstance(env_cfg, dict) else load_yaml(env_cfg)
        self.rcfg = rand_cfg if isinstance(rand_cfg, dict) else load_yaml(rand_cfg)
        self.model = build_model(self.cfg)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.n_substeps = int(round(1.0 / (self.cfg["physics"]["control_hz"] * m.opt.timestep)))
        self.kin = Kinematics(m)
        self.reach = Reach(self.kin, self.cfg["grasp"], self.rcfg["validation"]["ik_pos_tol"],
                           self.rcfg["validation"]["ik_rot_tol"])
        self.sampler = SceneSampler(self.cfg, self.rcfg)

        self.arm_qadr = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.grip_qadr = m.joint(GRIPPER_JOINT).qposadr[0]
        self.ctrl_lo, self.ctrl_hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
        self.cube_qadr = {c: m.joint(f"cube_{c}_joint").qposadr[0] for c in COLOR_NAMES}
        self.cube_dofadr = {c: m.joint(f"cube_{c}_joint").dofadr[0] for c in COLOR_NAMES}
        self.cube_body = {c: m.body(f"cube_{c}").id for c in COLOR_NAMES}
        self.cube_geom = {m.geom(f"cube_{c}_geom").id: c for c in COLOR_NAMES}
        self.bin_body = {c: m.body(f"bin_{c}").id for c in COLOR_NAMES}
        self.bin_geoms = {i: c for c in COLOR_NAMES for i in range(m.ngeom)
                          if m.geom_bodyid[i] == m.body(f"bin_{c}").id}
        self.table_geom = m.geom("table").id
        robot_root = m.body("base").id
        self.robot_bodies = {b for b in range(m.nbody) if self._is_descendant(b, robot_root)}
        self.pad_geoms = {m.geom("fixed_jaw_pad").id, m.geom("moving_jaw_pad").id}
        self.base_id = robot_root
        self.base_pos0 = m.body_pos[robot_root].copy()
        self.light_id = m.light("key_light").id
        self.table_mat = m.material("table_mat").id
        self.tex_ids = [m.texture(f"tex_table_{i}").id for i in range(len([t for t in range(m.ntex)
                                                                          if m.texture(t).name.startswith("tex_table_")]))]

        cam = self.cfg["camera"]
        self.cam_name, self.W, self.H = cam["name"], cam["width"], cam["height"]
        self.render_images = render_images
        self._renderer = None
        self._seg_renderer = None
        self.scene: SceneConfig | None = None
        self.t = 0

    def _is_descendant(self, b, root):
        while b != 0:
            if b == root:
                return True
            b = self.model.body_parentid[b]
        return False

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int, randomisation_cfg: dict | str | None = None) -> dict:
        """Sample (and validate) a scene from `seed`. randomisation_cfg: mode name or
        {"mode": ..., "difficulty": ...}."""
        rc = randomisation_cfg or {}
        if isinstance(rc, str):
            rc = {"mode": rc}
        mode, difficulty = rc.get("mode", "standard"), rc.get("difficulty", "easy")
        if mode not in self.rcfg["modes"]:
            raise ValueError(f"unknown mode {mode!r}; options: {list(self.rcfg['modes'])}")
        if difficulty not in self.rcfg["difficulties"]:
            raise ValueError(f"unknown difficulty {difficulty!r}; options: {self.rcfg['difficulties']}")

        rng = np.random.default_rng(seed)
        last_reason = None
        for attempt in range(self.rcfg["validation"]["max_resample"]):
            scene = self.sampler.sample(seed, mode, difficulty, rng)
            if scene is None:
                last_reason = "placement"
                continue
            self.apply_scene(scene)
            ok, reason = self._validate(scene)
            if ok:
                scene.tags["resample_attempts"] = attempt
                self.scene = scene
                self.t = 0
                return self._obs()
            last_reason = reason
        raise RuntimeError(f"no valid scene for seed={seed} mode={mode} difficulty={difficulty} "
                           f"after {self.rcfg['validation']['max_resample']} tries (last: {last_reason})")

    def apply_scene(self, scene: SceneConfig) -> None:
        """Write a SceneConfig into the model + data and settle the cubes."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        # robot base offset
        dx, dy, dyaw = scene.base_offset
        m.body_pos[self.base_id] = self.base_pos0 + [dx, dy, 0.0]
        m.body_quat[self.base_id] = [np.cos(dyaw / 2), 0, 0, np.sin(dyaw / 2)]
        # bins
        for c in COLOR_NAMES:
            m.body_pos[self.bin_body[c]][:2] = scene.bin_xy[c]
        # lighting
        m.light_dir[self.light_id] = scene.light_dir
        m.light_diffuse[self.light_id] = scene.light_diffuse
        m.light_ambient[self.light_id] = scene.light_ambient
        # table texture: mat_texid[:, 1] is the RGB texture role
        m.mat_texid[self.table_mat, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = self.tex_ids[scene.table_tex]
        m.mat_rgba[self.table_mat] = scene.table_rgba
        # cubes
        hs = self.cfg["cube"]["half_size"]
        for c in COLOR_NAMES:
            a = self.cube_qadr[c]
            x, y = scene.cube_xy[c]
            yaw = scene.cube_yaw[c]
            d.qpos[a:a + 7] = [x, y, hs + 1e-4, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        # robot
        q0 = np.asarray(scene.init_qpos, float)
        d.qpos[self.arm_qadr] = q0[:5]
        d.qpos[self.grip_qadr] = q0[5]
        d.ctrl[:] = q0
        mujoco.mj_forward(m, d)
        # let cubes settle on the table (robot holds its pose)
        for _ in range(50):
            mujoco.mj_step(m, d)

    def _validate(self, scene: SceneConfig) -> tuple[bool, str]:
        """Every cube graspable top-down, every bin reachable for release, no initial overlap."""
        d = self.data
        for c in COLOR_NAMES:
            p = d.xpos[self.cube_body[c]]
            if abs(p[2] - self.cfg["cube"]["half_size"]) > 3e-3:
                return False, f"cube {c} not resting flat"
        if self._robot_contacts():
            return False, "robot touching scene at start"
        for c in COLOR_NAMES:
            if self.reach.solve_grasp(scene.cube_xy[c], scene.cube_yaw[c]) is None:
                return False, f"cube {c} unreachable"
            if self.reach.solve_release(scene.bin_xy[c]) is None:
                return False, f"bin {c} unreachable"
        vis = self.visible_fractions()
        scene.tags["visible_fraction"] = {c: round(v, 3) for c, v in vis.items()}
        if scene.difficulty == "occluded":
            lo, hi = self.rcfg["difficulty"]["occluded"]["visible_fraction"]
            v = vis[scene.tags["occluded_cube"]]
            if not (lo <= v <= hi):
                return False, f"occlusion {v:.2f} outside [{lo}, {hi}]"
        elif min(vis.values()) < 0.95:
            return False, "unintended occlusion"
        return True, ""

    # ------------------------------------------------------------------ step
    def step(self, action: np.ndarray) -> tuple[dict, dict]:
        a = np.clip(np.asarray(action, float).reshape(6), self.ctrl_lo, self.ctrl_hi)
        self.data.ctrl[:] = a
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
        self.t += 1
        return self._obs(), self.info()

    # ------------------------------------------------------------------ observation / info
    def _obs(self) -> dict:
        d = self.data
        return {
            "image": self.render() if self.render_images else None,
            "joint_pos": d.qpos[self.arm_qadr].copy(),
            "gripper": float(d.qpos[self.grip_qadr]),
        }

    def info(self) -> dict:
        return {"t": self.t, "sim_time": float(self.data.time), "gt": self.ground_truth(),
                "scene": self.scene.to_dict() if self.scene else None}

    def ground_truth(self) -> GroundTruth:
        d = self.data
        cp = {c: d.xpos[self.cube_body[c]].copy() for c in COLOR_NAMES}
        cq = {c: d.xquat[self.cube_body[c]].copy() for c in COLOR_NAMES}
        con = self._contact_summary()
        held = {c: (con["pad_contacts"][c] >= 2 and not con["cube_on_table"][c]) for c in COLOR_NAMES}
        in_bin = {c: self._bin_containing(cp[c]) for c in COLOR_NAMES}
        return GroundTruth(cube_pos=cp, cube_quat=cq,
                           bin_xy={c: self.model.body_pos[self.bin_body[c]][:2].copy() for c in COLOR_NAMES},
                           tcp_pos=d.site_xpos[self.kin.site].copy(), held=held, in_bin=in_bin,
                           contacts={k: v for k, v in con.items()})

    def _bin_containing(self, p) -> str | None:
        ih = self.cfg["bin"]["inner_half"]
        for c in COLOR_NAMES:
            b = self.model.body_pos[self.bin_body[c]]
            if abs(p[0] - b[0]) < ih and abs(p[1] - b[1]) < ih and p[2] < self.cfg["bin"]["wall_height"] + 0.02:
                return c
        return None

    def _contact_summary(self) -> dict:
        m, d = self.model, self.data
        out = {"robot_table": False, "robot_bin": False, "robot_cube": {c: False for c in COLOR_NAMES},
               "pad_contacts": {c: 0 for c in COLOR_NAMES}, "cube_on_table": {c: False for c in COLOR_NAMES},
               "cube_cube": False}
        pads_touching = {c: set() for c in COLOR_NAMES}
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            for ga, gb in ((g1, g2), (g2, g1)):
                ra = m.geom_bodyid[ga] in self.robot_bodies
                if ra and gb == self.table_geom:
                    out["robot_table"] = True
                if ra and gb in self.bin_geoms:
                    out["robot_bin"] = True
                if gb in self.cube_geom:
                    c = self.cube_geom[gb]
                    if ra:
                        out["robot_cube"][c] = True
                    if ga in self.pad_geoms:
                        pads_touching[c].add(ga)
                    if ga == self.table_geom:
                        out["cube_on_table"][c] = True
                    if ga in self.cube_geom:
                        out["cube_cube"] = True
        out["pad_contacts"] = {c: len(s) for c, s in pads_touching.items()}
        return out

    def robot_proximity(self, distmax: float = 0.01) -> dict:
        """Closest approach (m) of the forearm/wrist/gripper collision geoms to bin geoms and
        each cube, capped at distmax. A pure geometry query (mj_geomDistance): it does not
        touch the simulation. Used for near-collision labels.

        (Contact margins were tried first and rejected: margins on robot-robot pairs
        created active contacts and changed the dynamics.)"""
        m, d = self.model, self.data
        if not hasattr(self, "_prox_geoms"):
            arm = {m.body(b).id for b in ("lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")}
            self._prox_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in arm
                                and (m.geom_contype[g] or m.geom_conaffinity[g])]
        fr = np.zeros(6)
        out = {"bin": distmax, "cube": {c: distmax for c in COLOR_NAMES}}
        for g in self._prox_geoms:
            for gb in self.bin_geoms:
                out["bin"] = min(out["bin"], mujoco.mj_geomDistance(m, d, g, gb, distmax, fr))
            for gc, c in self.cube_geom.items():
                out["cube"][c] = min(out["cube"][c], mujoco.mj_geomDistance(m, d, g, gc, distmax, fr))
        return out

    def _robot_contacts(self) -> bool:
        con = self._contact_summary()
        return con["robot_table"] or con["robot_bin"] or any(con["robot_cube"].values())

    # ------------------------------------------------------------------ rendering
    def render(self, camera: str | mujoco.MjvCamera | None = None, width=None, height=None) -> np.ndarray:
        w, h = width or self.W, height or self.H
        if self._renderer is None:
            self._renderer = {}
        r = self._renderer.get((w, h))
        if r is None:  # one cached renderer per resolution (creating GL contexts is slow)
            r = self._renderer[(w, h)] = mujoco.Renderer(self.model, h, w)
        r.update_scene(self.data, camera if camera is not None else self.cam_name)
        return r.render()

    def visible_fractions(self) -> dict:
        """Fraction of each cube's overhead footprint that is visible (not hidden by the arm).

        Uses segmentation renders with and without the robot's visual geoms (group 2)."""
        if self._seg_renderer is None:
            self._seg_renderer = mujoco.Renderer(self.model, self.H, self.W)
            self._seg_renderer.enable_segmentation_rendering()
        r = self._seg_renderer
        counts = []
        for show_robot in (True, False):
            opt = mujoco.MjvOption()
            opt.geomgroup[2] = int(show_robot)
            r.update_scene(self.data, self.cam_name, scene_option=opt)
            seg = r.render()
            ids = seg[..., 0]
            types = seg[..., 1]
            counts.append({c: int(np.sum((ids == gid) & (types == int(mujoco.mjtObj.mjOBJ_GEOM))))
                           for gid, c in self.cube_geom.items()})
        return {c: counts[0][c] / max(counts[1][c], 1) for c in COLOR_NAMES}

    # ------------------------------------------------------------------ state snapshot (for counterfactual demos)
    def snapshot(self) -> dict:
        size = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        st = np.zeros(size)
        mujoco.mj_getState(self.model, self.data, st, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        return {"physics": st, "ctrl": self.data.ctrl.copy(), "scene": self.scene, "t": self.t}

    def restore(self, snap: dict) -> dict:
        self.apply_scene(snap["scene"])  # model-level fields (bins, lights, base)
        mujoco.mj_setState(self.model, self.data, snap["physics"], mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.data.ctrl[:] = snap["ctrl"]
        mujoco.mj_forward(self.model, self.data)
        self.scene, self.t = snap["scene"], snap["t"]
        return self._obs()

    def close(self):
        for r in list((self._renderer or {}).values()) + [self._seg_renderer]:
            if r is not None:
                r.close()
