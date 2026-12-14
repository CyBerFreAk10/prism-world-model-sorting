"""Scripted IK expert: pick -> lift -> transit -> place, with injected mistakes + recovery.

Every env step goes through `ScriptedExpert._step`, which records the
observation, the action, ground truth and per-step labels in an EpisodeRecorder.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from prism.env.scene import COLOR_NAMES

from .scene_reader import CubeView, read_scene

PHASES = ["idle", "approach", "descend", "grasp", "lift", "transport", "release", "retreat", "home"]
PHASE_ID = {p: i for i, p in enumerate(PHASES)}
MISTAKES = ["none", "offset_grasp", "high_grasp", "early_release", "slip", "low_transit"]
NEAR_DIST = 0.01   # m: robot within this of a bin or a non-target cube (without touching) = near-collision
MISTAKE_ID = {p: i for i, p in enumerate(MISTAKES)}


@dataclass
class EpisodeRecorder:
    """Buffers one episode. Arrays with T rows align with obs_t / action_t; GT arrays have T+1 rows."""
    images: list = field(default_factory=list)
    joint_pos: list = field(default_factory=list)
    gripper: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    phase: list = field(default_factory=list)
    target: list = field(default_factory=list)       # colour index of the cube being handled, -1 none
    mistake: list = field(default_factory=list)      # MISTAKE_ID active during this step
    attempt: list = field(default_factory=list)
    # ground truth (T+1 rows)
    cube_pos: list = field(default_factory=list)
    cube_quat: list = field(default_factory=list)
    tcp_pos: list = field(default_factory=list)
    held: list = field(default_factory=list)
    in_correct_bin: list = field(default_factory=list)
    # events caused by action t (T rows)
    dropped: list = field(default_factory=list)
    collision: list = field(default_factory=list)
    coll_table: list = field(default_factory=list)
    coll_bin: list = field(default_factory=list)
    coll_other_cube: list = field(default_factory=list)
    near_collision: list = field(default_factory=list)   # within NEAR_DIST of bin / other cube, no contact
    min_clearance: list = field(default_factory=list)    # m, capped at NEAR_DIST
    segments: list = field(default_factory=list)     # one dict per pick attempt
    meta: dict = field(default_factory=dict)

    def add_gt(self, gt):
        self.cube_pos.append(np.stack([gt.cube_pos[c] for c in COLOR_NAMES]))
        self.cube_quat.append(np.stack([gt.cube_quat[c] for c in COLOR_NAMES]))
        self.tcp_pos.append(gt.tcp_pos)
        self.held.append([gt.held[c] for c in COLOR_NAMES])
        self.in_correct_bin.append([gt.in_bin[c] == c for c in COLOR_NAMES])

    def __len__(self):
        return len(self.actions)


class ScriptedExpert:
    def __init__(self, env, cfg: dict, rng: np.random.Generator, frame_hook=None):
        self.env = env
        self.cfg = cfg
        self.mo = cfg["motion"]
        self.rng = rng
        self.dt = 1.0 / env.cfg["physics"]["control_hz"]
        self.grip_closed = env.cfg["robot"]["grip_closed"]
        self.frame_hook = frame_hook          # optional callback(env) for extra video frames
        self.body2colour = {env.cube_body[c]: i for i, c in enumerate(COLOR_NAMES)}  # labels only

    # ------------------------------------------------------------------ low level
    def _step(self, action, phase, target=-1, mistake="none", attempt=0):
        rec, env = self.rec, self.env
        rec.images.append(self.obs["image"])
        rec.joint_pos.append(self.obs["joint_pos"])
        rec.gripper.append(self.obs["gripper"])
        rec.actions.append(np.asarray(action, np.float32))
        rec.phase.append(PHASE_ID[phase])
        rec.target.append(target)
        rec.mistake.append(MISTAKE_ID[mistake])
        rec.attempt.append(attempt)
        held_before = rec.held[-1]
        self.obs, info = env.step(action)
        gt = info["gt"]
        rec.add_gt(gt)
        # Event labels caused by this action.
        held_after = rec.held[-1]
        intentional = phase == "release"
        rec.dropped.append(any(hb and not ha for hb, ha in zip(held_before, held_after)) and not intentional)
        con = gt.contacts
        other = any(v for i, (c, v) in enumerate(con["robot_cube"].items()) if i != target)
        rec.coll_table.append(con["robot_table"])
        rec.coll_bin.append(con["robot_bin"])
        rec.coll_other_cube.append(other)
        rec.collision.append(con["robot_table"] or con["robot_bin"] or other)
        prox = env.robot_proximity(NEAR_DIST)
        clear = min([prox["bin"]] + [v for i, (c, v) in enumerate(prox["cube"].items()) if i != target])
        rec.min_clearance.append(float(clear))
        rec.near_collision.append(bool(clear < NEAR_DIST and not rec.collision[-1]))
        if self.frame_hook is not None:
            self.frame_hook(env)

    def _q(self):
        return self.env.data.ctrl.copy()

    def move(self, q5, grip, phase, speed=None, min_steps=None, **lab):
        """Smooth joint-space move from the current target to (q5, grip)."""
        start = self._q()
        goal = np.concatenate([q5, [grip]]) if q5 is not None else np.concatenate([start[:5], [grip]])
        speed = speed or self.mo["max_joint_speed"]
        dist = np.max(np.abs(goal[:5] - start[:5]))
        n = max(min_steps or self.mo["min_segment_steps"], int(np.ceil(dist / (speed * self.dt))))
        for i in range(1, n + 1):
            a = i / n
            s = a * a * (3 - 2 * a)            # smoothstep: zero velocity at both ends
            self._step((1 - s) * start + s * goal, phase, **lab)

    def hold(self, n, phase, **lab):
        q = self._q()
        for _ in range(n):
            self._step(q, phase, **lab)

    # ------------------------------------------------------------------ helpers
    def _hover(self, xy, q_hint=None):
        reach = self.env.reach
        for z in (self.mo["transit_tip_z"], 0.08, reach.g["release_tip_z"]):
            r = reach.solve_hover(xy, z, q_hint)
            if r is not None:
                return r[0]
        return None

    def _wall_points(self, view, spacing=0.01):
        """Bin walls as obstacle points (xy, radius) for grasp-yaw selection."""
        b = self.env.cfg["bin"]
        o = b["inner_half"] + b["wall_thickness"] / 2
        ts = np.arange(-o, o + 1e-9, spacing)
        pts = []
        for bn in view.bins:
            for t in ts:
                for p in ((o, t), (-o, t), (t, o), (t, -o)):
                    pts.append((bn.xy + np.array(p), b["wall_thickness"] / 2 + 0.002))
        return pts

    def _low_hover(self, xy, tip_z, q_hint):
        r = self.env.reach.solve_hover(xy, tip_z, q_hint)
        return r[0] if r is not None else None

    def _cube_view(self, body_id) -> CubeView:
        view = read_scene(self.env.model, self.env.data)
        return next(c for c in view.cubes if c.body_id == body_id), view

    def _cube_done(self, cube: CubeView) -> bool:
        ih = self.env.cfg["bin"]["inner_half"]
        return bool(np.all(np.abs(cube.pos[:2] - cube.target_bin_xy) < ih) and cube.pos[2] < 0.05)

    # ------------------------------------------------------------------ one pick-and-place attempt
    def pick_and_place(self, body_id, mistake: str, attempt: int) -> dict:
        env, mo, imp = self.env, self.mo, self.cfg["imperfect"]
        cube, view = self._cube_view(body_id)
        tgt = self.body2colour[body_id]
        lab = dict(target=tgt, attempt=attempt)
        seg = dict(cube=COLOR_NAMES[tgt], attempt=attempt, mistake=mistake, start=len(self.rec),
                   cube_rgb_read=cube.rgb.round(3).tolist(),
                   target_bin_read=view.bins[cube.target_bin_idx].name_from_colour)
        others = [(c.pos[:2], 0.021) for c in view.cubes if c.body_id != body_id] + self._wall_points(view)

        lateral, tip_z = 0.0, cube.pos[2] - 0.009       # fingertips ~6 mm above the cube's base
        if mistake == "offset_grasp":
            lateral = float(self.rng.choice([-1, 1]) * self.rng.uniform(*imp["offset_range"]))
        if mistake == "high_grasp":
            tip_z += float(self.rng.uniform(*imp["high_range"]))
        sol = env.reach.solve_grasp(cube.pos[:2], cube.grasp_yaw, tip_z=tip_z, lateral_offset=lateral,
                                    obstacles=others, grip_open=mo["grip_open_wide"])
        if sol is None:
            seg.update(end=len(self.rec), outcome="unreachable", grasp_success=False, placed=False)
            return seg
        clear = env.reach.jaw_clearance(cube.pos[:2], sol.closing_yaw, others)
        grip_open = mo["grip_open_wide"] if clear > 0.02 else mo["grip_open"]
        m_lab = dict(lab, mistake=mistake if mistake in ("offset_grasp", "high_grasp") else "none")

        # approach: hover above cube -> pre-grasp -> slow descent -> close
        q_hover = self._hover(cube.pos[:2], sol.q_pre)
        if q_hover is not None:
            self.move(q_hover, grip_open, "approach", **m_lab)
        self.move(sol.q_pre, grip_open, "approach", **m_lab)
        self.move(sol.q_grasp, grip_open, "descend", speed=mo["slow_joint_speed"], **m_lab)
        self.move(None, self.grip_closed, "grasp", min_steps=mo["close_steps"], **m_lab)
        self.hold(mo["settle_steps"], "grasp", **m_lab)
        self.move(sol.q_pre, self.grip_closed, "lift", **m_lab)
        cube, _ = self._cube_view(body_id)
        grasped = bool(self.rec.held[-1][tgt] and cube.pos[2] > self.cfg["recovery"]["lifted_z"])
        seg["grasp_success"] = grasped
        if not grasped:
            self.move(None, grip_open, "release", min_steps=4, **m_lab)
            if q_hover is not None:
                self.move(q_hover, grip_open, "retreat", **m_lab)
            seg.update(end=len(self.rec), outcome="grasp_failed", placed=False)
            return seg

        # transport: up -> above bin (release height) ; mistakes happen mid-transport
        q_rel = env.reach.solve_release(cube.target_bin_xy, sol.q_pre)
        if q_rel is None:
            seg.update(end=len(self.rec), outcome="bin_unreachable", placed=False)
            return seg
        q_rel = q_rel[0]
        q_up = q_hover if q_hover is not None else sol.q_pre
        q_bin_hover = self._hover(cube.target_bin_xy, q_rel)
        if mistake == "low_transit":
            # Carry the cube far too low (cube bottom ~1.5-3 cm up, bin walls are 2 cm):
            # brushes past bin walls / other cubes -> near-collisions and collisions.
            ms = dict(lab, mistake=mistake)
            z = float(self.rng.uniform(0.02, 0.035))
            via = [self._low_hover(cube.pos[:2], z, sol.q_pre),
                   self._low_hover(0.5 * (cube.pos[:2] + cube.target_bin_xy), z, sol.q_pre),
                   self._low_hover(cube.target_bin_xy, z, q_rel)]
            for q in via:
                if q is not None:
                    self.move(q, self.grip_closed, "transport", **ms)
            q_up = via[-1] if via[-1] is not None else q_up
            q_bin_hover = None
        else:
            self.move(q_up, self.grip_closed, "transport", **lab)
        if mistake in ("early_release", "slip"):
            # Go part of the way, then make the mistake, then continue as if nothing happened.
            mid = q_up + self.rng.uniform(0.3, 0.7) * ((q_bin_hover if q_bin_hover is not None else q_rel) - q_up)
            self.move(mid, self.grip_closed, "transport", **lab)
            if mistake == "early_release":
                self.move(None, mo["grip_open_wide"], "transport", min_steps=4, target=tgt, mistake=mistake,
                          attempt=attempt)
            else:
                self.move(None, imp["slip_grip"], "transport", min_steps=4, target=tgt, mistake=mistake,
                          attempt=attempt)
            ms = dict(lab, mistake=mistake)
            g = mo["grip_open_wide"] if mistake == "early_release" else imp["slip_grip"]
            if q_bin_hover is not None:
                self.move(q_bin_hover, g, "transport", speed=mo["max_joint_speed"] * 1.6, **ms)
            self.move(q_rel, g, "transport", **ms)
        else:
            if q_bin_hover is not None:
                self.move(q_bin_hover, self.grip_closed, "transport", **lab)
            self.move(q_rel, self.grip_closed, "transport", **lab)
        self.move(None, mo["grip_open_wide"], "release", min_steps=mo["release_steps"], **lab)
        self.hold(mo["settle_steps"] * 2, "release", **lab)
        if q_bin_hover is not None:
            self.move(q_bin_hover, mo["grip_open_wide"], "retreat", **lab)
        cube, _ = self._cube_view(body_id)
        placed = self._cube_done(cube)
        dropped = any(self.rec.dropped[seg["start"]:])
        seg.update(end=len(self.rec), outcome="placed" if placed else ("dropped" if dropped else "missed_bin"),
                   placed=placed, dropped=dropped)
        return seg

    # ------------------------------------------------------------------ full episode
    def run_episode(self, imperfect: bool) -> EpisodeRecorder:
        env, imp = self.env, self.cfg["imperfect"]
        self.rec = EpisodeRecorder()
        self.obs = env._obs()
        self.rec.add_gt(env.ground_truth())

        view = read_scene(env.model, env.data)
        inferred = view.bin_order_left_to_right()
        gt_order = [c for c in sorted(env.scene.bin_xy, key=lambda c: -env.scene.bin_xy[c][1])]
        cube_map = {self.body2colour[c.body_id]: view.bins[c.target_bin_idx].name_from_colour for c in view.cubes}

        # Order: cubes with the most free space around them first (helps clusters), random tie-break.
        def clearance(c):
            others = [o.pos[:2] for o in view.cubes if o is not c]
            return min(np.linalg.norm(c.pos[:2] - o) for o in others) + self.rng.uniform(0, 0.01)
        order = [c.body_id for c in sorted(view.cubes, key=clearance, reverse=True)]

        # Which picks get a mistake (first attempt only; recoveries are always clean).
        mistakes = {b: "none" for b in order}
        if imperfect:
            k = int(self.rng.integers(imp["picks_affected"][0], imp["picks_affected"][1] + 1))
            names, w = zip(*imp["types"].items())
            for b in self.rng.choice(order, size=k, replace=False):
                mistakes[int(b)] = str(self.rng.choice(names, p=np.array(w) / sum(w)))

        for b in order:
            for attempt in range(self.cfg["recovery"]["max_attempts_per_cube"]):
                cube, _ = self._cube_view(b)
                if self._cube_done(cube):
                    break
                if attempt == 0:
                    mk = mistakes[b]
                elif imperfect and imp.get("recovery_mistake_prob", 0.0) > 0 \
                        and self.rng.random() < imp["recovery_mistake_prob"]:
                    names, w = zip(*imp["types"].items())
                    mk = str(self.rng.choice(names, p=np.array(w) / sum(w)))
                else:
                    mk = "none"
                seg = self.pick_and_place(b, mk, attempt)
                self.rec.segments.append(seg)
                # Give up only if a *clean* attempt is infeasible; an infeasible injected
                # mistake (e.g. a too-high grasp) just falls through to a clean retry.
                if seg["outcome"] in ("unreachable", "bin_unreachable") and seg["mistake"] == "none":
                    break
        self.move(np.array(env.cfg["robot"]["home_qpos"][:5]), env.cfg["robot"]["home_qpos"][5], "home")
        self.hold(4, "home")

        final = self.rec.in_correct_bin[-1]
        self.rec.meta = dict(
            success=bool(all(final)), n_correct=int(sum(final)), n_steps=len(self.rec),
            imperfect=imperfect, mistakes={COLOR_NAMES[self.body2colour[b]]: m for b, m in mistakes.items()},
            inferred_bin_order=inferred, gt_bin_order=gt_order, bin_order_match=inferred == gt_order,
            inferred_cube_to_bin={COLOR_NAMES[k]: v for k, v in cube_map.items()},
            n_attempts=len(self.rec.segments), n_recoveries=sum(s["attempt"] > 0 for s in self.rec.segments),
            n_collision_steps=int(np.sum(self.rec.collision)), n_drops=int(np.sum(self.rec.dropped)),
            n_near_collision_steps=int(np.sum(self.rec.near_collision)),
            n_grasp_attempts=sum("grasp_success" in s for s in self.rec.segments),
            n_grasp_failures=sum(s.get("grasp_success") is False for s in self.rec.segments),
        )
        return self.rec
