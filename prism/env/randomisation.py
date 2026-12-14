"""Per-episode scene sampling (pure numpy; no MuJoCo state touched here).

A SceneConfig fully determines a scene, is JSON-serialisable, and is stored
with every episode so scenes can be re-created exactly and splits can be made
by scene.
"""
from __future__ import annotations

import colorsys
from dataclasses import asdict, dataclass, field

import numpy as np

from .scene import COLOR_NAMES, N_TABLE_TEX


@dataclass
class SceneConfig:
    seed: int
    mode: str
    difficulty: str
    bin_xy: dict            # colour -> [x, y]
    cube_xy: dict           # colour -> [x, y]
    cube_yaw: dict          # colour -> yaw
    light_dir: list
    light_diffuse: list
    light_ambient: list
    table_tex: int
    table_rgba: list
    base_offset: list       # [dx, dy, dyaw]
    init_qpos: list         # 6 joint values at episode start
    tags: dict = field(default_factory=dict)   # difficulty details, filled after validation

    def to_dict(self) -> dict:
        return _jsonable(asdict(self))


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


class SceneSampler:
    def __init__(self, env_cfg: dict, rand_cfg: dict):
        self.e = env_cfg
        self.r = rand_cfg

    # ---------- individual factors ----------
    def _bins(self, rng, factors):
        nominal = np.array(self.e["bin"]["nominal"], float)
        order = list(range(3))
        if "bin_layout" in factors:
            br = self.r["ranges"]["bin_layout"]
            if br["shuffle_order"]:
                order = list(rng.permutation(3))
            r = np.linalg.norm(nominal, axis=1) + rng.uniform(-br["radius_jitter"], br["radius_jitter"], 3)
            az = np.arctan2(nominal[:, 1], nominal[:, 0]) + rng.uniform(-br["azimuth_jitter"], br["azimuth_jitter"], 3)
            slots = np.stack([r * np.cos(az), r * np.sin(az)], 1)
        else:
            slots = nominal
        # colour COLOR_NAMES[order[i]] goes into slot i
        return {COLOR_NAMES[order[i]]: slots[i].tolist() for i in range(3)}

    def _lighting(self, rng, factors):
        if "lighting" not in factors:
            return [0.0, 0.0, -1.0], [0.7] * 3, [0.0] * 3
        lr = self.r["ranges"]["lighting"]
        tilt = rng.uniform(0, lr["dir_cone"])
        az = rng.uniform(-np.pi, np.pi)
        d = [np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)]
        tint = 1.0 + rng.uniform(-lr["color_jitter"], lr["color_jitter"], 3)
        diffuse = np.clip(rng.uniform(*lr["diffuse"]) * tint, 0, 1.2)
        ambient = np.clip(rng.uniform(*lr["ambient"]) * tint, 0, 1)
        return d, diffuse.tolist(), ambient.tolist()

    def _texture(self, rng, factors):
        if "texture" not in factors:
            return 0, [1.0, 1.0, 1.0, 1.0]
        tr = self.r["ranges"]["texture"]
        tex = int(rng.integers(0, N_TABLE_TEX))
        rgb = colorsys.hsv_to_rgb(rng.uniform(0, 1), rng.uniform(0, tr["max_saturation"]), rng.uniform(*tr["value"]))
        return tex, [*rgb, 1.0]

    def _base(self, rng, factors):
        if "base_offset" not in factors:
            return [0.0, 0.0, 0.0]
        br = self.r["ranges"]["base_offset"]
        return [rng.uniform(-br["xy"], br["xy"]), rng.uniform(-br["xy"], br["xy"]), rng.uniform(-br["yaw"], br["yaw"])]

    # ---------- cubes ----------
    def _clear_of_bins(self, p, bins, margin=0.01):
        half = self.e["bin"]["inner_half"] + self.e["bin"]["wall_thickness"]
        cube_r = self.e["cube"]["half_size"] * np.sqrt(2)
        for b in bins.values():
            if np.all(np.abs(np.asarray(p) - b) < half + cube_r + margin):
                return False
        return True

    def _cubes(self, rng, bins, difficulty):
        z = self.e["cube_zone"]
        lo, hi = np.array([z["x"][0], z["y"][0]]), np.array([z["x"][1], z["y"][1]])
        dr = self.r["difficulty"]
        yaw = {c: float(rng.uniform(*self.r["ranges"]["cube_yaw"])) for c in COLOR_NAMES}
        colours = list(rng.permutation(COLOR_NAMES))
        pts: dict = {}
        tags: dict = {}

        if difficulty == "cluster":
            s = dr["cluster"]["separation"]
            # Margin so the cluster stays inside the zone.
            p0 = rng.uniform(lo + 0.03, hi - 0.03)
            pts[colours[0]] = p0
            ang = rng.uniform(-np.pi, np.pi)
            pts[colours[1]] = p0 + rng.uniform(*s) * np.array([np.cos(ang), np.sin(ang)])
            for _ in range(100):
                anchor = pts[colours[int(rng.integers(0, 2))]]
                a2 = rng.uniform(-np.pi, np.pi)
                cand = anchor + rng.uniform(*s) * np.array([np.cos(a2), np.sin(a2)])
                if all(np.linalg.norm(cand - q) >= s[0] for q in pts.values()):
                    pts[colours[2]] = cand
                    break
            else:
                return None, None, None
            d = [np.linalg.norm(pts[a] - pts[b]) for i, a in enumerate(COLOR_NAMES) for b in COLOR_NAMES[i + 1:]]
            tags["min_cube_separation"] = float(min(d))
        else:
            if difficulty == "bin_edge":
                # One cube just outside the inner-facing wall of a random bin.
                c_edge = colours[0]
                bname = COLOR_NAMES[int(rng.integers(0, 3))]
                bxy = np.asarray(bins[bname])
                to_base = -bxy / np.linalg.norm(bxy)            # wall facing the robot
                axis = int(np.argmax(np.abs(to_base)))           # bins are axis-aligned
                n = np.zeros(2)
                n[axis] = np.sign(to_base[axis])
                half = self.e["bin"]["inner_half"] + self.e["bin"]["wall_thickness"]
                gap = rng.uniform(*dr["bin_edge"]["gap_to_wall"])
                along = np.array([-n[1], n[0]]) * rng.uniform(-0.02, 0.02)
                # yaw 0 => cube faces parallel to the wall, so `gap` is the true face-to-wall gap
                yaw[c_edge] = float(rng.uniform(*dr["bin_edge"].get("edge_yaw", [-0.15, 0.15])))
                pts[c_edge] = bxy + n * (half + self.e["cube"]["half_size"] + gap) + along
                tags.update(edge_cube=c_edge, edge_bin=bname, gap_to_wall=float(gap))
            if difficulty == "occluded":
                # Region under the arm in its 'ready' pose (base -> gripper runs along +x).
                # The env renders a segmentation mask and rejects scenes whose visible
                # fraction falls outside the configured range.
                occ = dr["occluded"]["region"]
                pts[colours[0]] = rng.uniform([occ["x"][0], occ["y"][0]], [occ["x"][1], occ["y"][1]])
                tags["occluded_cube"] = colours[0]
            for c in colours:
                if c in pts:
                    continue
                for _ in range(200):
                    cand = rng.uniform(lo, hi)
                    if all(np.linalg.norm(cand - q) >= z["min_separation"] for q in pts.values()):
                        pts[c] = cand
                        break
                else:
                    return None, None, None
        for c, p in pts.items():
            if difficulty == "bin_edge" and c == tags.get("edge_cube"):
                continue
            if not self._clear_of_bins(p, bins):
                return None, None, None
        return {c: np.asarray(pts[c]).tolist() for c in COLOR_NAMES}, yaw, tags

    def sample(self, seed: int, mode: str, difficulty: str, attempt_rng: np.random.Generator) -> SceneConfig | None:
        factors = self.r["modes"][mode]
        rng = attempt_rng
        bins = self._bins(rng, factors)
        cube_xy, cube_yaw, tags = self._cubes(rng, bins, difficulty)
        if cube_xy is None:
            return None
        ld, ldiff, lamb = self._lighting(rng, factors)
        tex, trgba = self._texture(rng, factors)
        base = self._base(rng, factors)
        init_q = self.e["robot"]["ready_qpos"] if difficulty == "occluded" else self.e["robot"]["home_qpos"]
        return SceneConfig(seed=seed, mode=mode, difficulty=difficulty, bin_xy=bins, cube_xy=cube_xy,
                           cube_yaw=cube_yaw, light_dir=ld, light_diffuse=ldiff, light_ambient=lamb,
                           table_tex=tex, table_rgba=trgba, base_offset=base, init_qpos=list(init_q),
                           tags=tags)
