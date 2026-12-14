"""Builds the full MuJoCo scene (robot + table + bins + cubes + camera + lights).

The official SO-101 MJCF is parsed with ElementTree and extended in place, so
the robot file itself stays untouched. All per-episode randomisation is
applied later by writing model fields (body_pos, light_dir, mat_texid, ...),
so the model is compiled once per SortingEnv.
"""
from __future__ import annotations

import colorsys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

COLOR_NAMES = ["red", "green", "blue"]
N_TABLE_TEX = 6
REPO_ROOT = Path(__file__).resolve().parents[2]


def _f(v) -> str:
    return " ".join(f"{x:.6g}" for x in (v if hasattr(v, "__len__") else [v]))


def _sub(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: (_f(v) if not isinstance(v, str) else v) for k, v in attrs.items()})


def table_texture_specs(n: int = N_TABLE_TEX):
    """Deterministic set of procedural table textures (desaturated so cube colours stay distinct)."""
    specs = []
    builtins = ["flat", "checker", "gradient", "checker", "flat", "gradient"]
    hues = [0.08, 0.6, 0.1, 0.0, 0.55, 0.12]
    for i in range(n):
        h = hues[i % len(hues)]
        c1 = colorsys.hsv_to_rgb(h, 0.15 + 0.03 * i, 0.75 - 0.05 * i)
        c2 = colorsys.hsv_to_rgb(h, 0.25, 0.45)
        specs.append(dict(name=f"tex_table_{i}", builtin=builtins[i], rgb1=c1, rgb2=c2,
                          random=0.02 * (i % 3), mark="random" if i % 3 else "none"))
    return specs


def build_scene_xml(cfg: dict) -> str:
    robot_path = (REPO_ROOT / cfg["robot_mjcf"]).resolve()
    root = ET.parse(robot_path).getroot()
    root.set("model", "prism_sorting")

    comp = root.find("compiler")
    comp.set("meshdir", str(robot_path.parent / "assets"))

    ph = cfg["physics"]
    opt = _sub(root, "option", timestep=ph["timestep"], integrator=ph["integrator"],
               cone=ph["cone"], impratio=ph["impratio"], noslip_iterations=ph["noslip_iterations"])
    # Move <option> right after <compiler> (MJCF order is flexible, but keep it readable).
    root.remove(opt)
    root.insert(1, opt)

    cam = cfg["camera"]
    vis = _sub(root, "visual")
    _sub(vis, "global", offwidth=max(640, cam["width"]), offheight=max(480, cam["height"]))
    _sub(vis, "headlight", ambient=[0.3, 0.3, 0.3], diffuse=[0.25, 0.25, 0.25], specular=[0, 0, 0])
    _sub(vis, "quality", shadowsize=2048)

    asset = root.find("asset")
    for t in table_texture_specs():
        _sub(asset, "texture", type="2d", width=256, height=256, **{k: v for k, v in t.items()
                                                                     if k not in ("mark",)},
             **({"mark": t["mark"], "markrgb": [0.3, 0.3, 0.3]} if t["mark"] != "none" else {}))
    _sub(asset, "material", name="table_mat", texture="tex_table_0", texrepeat=[4, 4], texuniform="true",
         rgba=[1, 1, 1, 1], reflectance=0.05)
    for c in COLOR_NAMES:
        rgb = cfg["colors"][c]
        fill = [0.55 * x + 0.45 for x in rgb]  # lighter fill so bins/cubes differ in value
        _sub(asset, "material", name=f"cube_{c}_mat", rgba=rgb + [1], specular=0.2)
        _sub(asset, "material", name=f"bin_{c}_wall_mat", rgba=rgb + [1])
        _sub(asset, "material", name=f"bin_{c}_fill_mat", rgba=fill + [1])

    wb = root.find("worldbody")
    tb = cfg["table"]
    _sub(wb, "light", name="key_light", pos=[0.1, 0.0, 1.5], dir=[0, 0, -1], directional="true",
         diffuse=[0.7, 0.7, 0.7], specular=[0.1, 0.1, 0.1], castshadow="true")
    _sub(wb, "geom", name="table", type="box", size=tb["size"],
         pos=[tb["center"][0], tb["center"][1], -tb["size"][2]], material="table_mat",
         friction=[1.0, 0.01, 0.001], condim=3)
    _sub(wb, "camera", name=cam["name"], pos=cam["pos"], xyaxes=[0, -1, 0, 1, 0, 0], fovy=cam["fovy"])

    # Bins: thin coloured floor plate + 4 walls. Static bodies; repositioned per episode.
    b = cfg["bin"]
    ih, wh, wt = b["inner_half"], b["wall_height"], b["wall_thickness"]
    for i, c in enumerate(COLOR_NAMES):
        body = _sub(wb, "body", name=f"bin_{c}", pos=b["nominal"][i] + [0.0])
        _sub(body, "geom", name=f"bin_{c}_floor", type="box", size=[ih + wt, ih + wt, 0.0015],
             pos=[0, 0, 0.0015], material=f"bin_{c}_fill_mat", condim=3)
        o = ih + wt / 2
        for k, (px, py, sx, sy) in enumerate([(o, 0, wt / 2, ih + wt), (-o, 0, wt / 2, ih + wt),
                                              (0, o, ih, wt / 2), (0, -o, ih, wt / 2)]):
            _sub(body, "geom", name=f"bin_{c}_wall{k}", type="box", size=[sx, sy, wh / 2],
                 pos=[px, py, wh / 2], material=f"bin_{c}_wall_mat", condim=3)

    # Cubes: free bodies.
    cu = cfg["cube"]
    for i, c in enumerate(COLOR_NAMES):
        body = _sub(wb, "body", name=f"cube_{c}", pos=[0.12, -0.05 + 0.05 * i, cu["half_size"]])
        _sub(body, "freejoint", name=f"cube_{c}_joint")
        _sub(body, "geom", name=f"cube_{c}_geom", type="box", size=[cu["half_size"]] * 3,
             mass=cu["mass"], material=f"cube_{c}_mat", friction=cu["friction"], condim=cu["condim"],
             **_stiff(cfg))

    _tune_gripper(root, cfg)
    return ET.tostring(root, encoding="unicode")


# Finger-pad boxes, given in the TCP-site frame (a = approach, b = side, c = closing axis)
# with the moving jaw at q=0. Measured from the official mesh vertices:
#   fixed finger inner face  c ~ -0.003  for a in [-0.05, 0.006]
#   moving finger inner face c ~ +0.0175 for a in [-0.05, 0.008]  (at gripper q = 0)
#   wrist housing            a in [-0.099, -0.05], b +-0.024, c in [-0.027, 0.018]
# (center_abc, half_sizes_abc)
# Pads end at the fingertip (a = 0 / +0.002) so they don't touch the table at grasp height.
_FIXED_PAD = ([-0.025, 0.0, -0.009], [0.025, 0.008, 0.006])
_MOVING_PAD = ([-0.024, 0.0, 0.0235], [0.026, 0.008, 0.006])
# (No box for the wrist housing: an earlier 4.8 cm box over-approximated the tapered part and
# collided with the shoulder on grasps close to the base. The servo-motor hull, still active,
# covers a < -0.062, and nothing between it and the pads reaches table/bin height.)


def _site_box_to_body(m: mujoco.MjModel, d: mujoco.MjData, body: str, center_abc, site="gripperframe"):
    """Express a box given in TCP-site coordinates in `body`'s local frame (pos, quat)."""
    import numpy as np
    sid = m.site(site).id
    Rs, ps = d.site_xmat[sid].reshape(3, 3), d.site_xpos[sid]
    bid = m.body(body).id
    Rb, pb = d.xmat[bid].reshape(3, 3), d.xpos[bid]
    pos = Rb.T @ (ps + Rs @ np.asarray(center_abc) - pb)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (Rb.T @ Rs).flatten())
    return pos, quat


def _tune_gripper(root: ET.Element, cfg: dict) -> None:
    """Replace the jaw convex-hull collisions with box finger pads.

    The fixed jaw is part of the `wrist_roll_follower` mesh, whose convex hull fills
    the space between the jaws (measured: hulls overlap by ~2 cm at every opening),
    so a cube can never sit between the fingers. Visual meshes are unchanged.
    """
    robot = mujoco.MjModel.from_xml_path(str((REPO_ROOT / cfg["robot_mjcf"]).resolve()))
    rd = mujoco.MjData(robot)
    mujoco.mj_kinematics(robot, rd)  # all joints at 0

    fr, cd = cfg["cube"]["friction"], str(cfg["cube"]["condim"])
    for body in root.iter("body"):
        name = body.get("name")
        if name not in ("gripper", "moving_jaw_so101_v1"):
            continue
        for g in body.findall("geom"):
            if g.get("class") == "collision" and g.get("mesh") in ("wrist_roll_follower_so101_v1",
                                                                     "moving_jaw_so101_v1"):
                g.set("contype", "0")
                g.set("conaffinity", "0")
        boxes = ([("fixed_jaw_pad", _FIXED_PAD)] if name == "gripper"
                 else [("moving_jaw_pad", _MOVING_PAD)])
        for gname, (c, h) in boxes:
            pos, quat = _site_box_to_body(robot, rd, name, c)
            _sub(body, "geom", name=gname, type="box", size=h, pos=pos, quat=quat, group="3",
                 friction=fr, condim=cd, rgba=[0.9, 0.5, 0.1, 0.5], **_stiff(cfg))


def _stiff(cfg: dict) -> dict:
    """Stiffer contact params for grasp-relevant geoms.

    solref = (time constant, damping ratio): smaller time constant = stiffer contact.
    Must stay >= 2 * timestep for stability. solimp makes the constraint
    impedance high (0.95-0.99) so a saturated gripper servo doesn't crush into the cube.
    """
    c = cfg["contact"]
    return {"solref": c["solref"], "solimp": c["solimp"]}


def build_model(cfg: dict) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(build_scene_xml(cfg))
