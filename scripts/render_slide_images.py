"""High-resolution stills for the Round-2 deck slots -> results/ppt_assets/slides/.

    python scripts/render_slide_images.py

Episodes are re-simulated deterministically (same seeds / RNG as the dataset), first without
rendering to find the right moments, then again rendering only those steps.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from prism.env import SortingEnv  # noqa: E402
from prism.expert.expert import PHASES, EpisodeRecorder, ScriptedExpert  # noqa: E402

OUT = Path("results/ppt_assets/slides")
CFG = yaml.safe_load(open("configs/expert.yaml"))


def big_env():
    env = SortingEnv()
    env.model.vis.global_.offwidth, env.model.vis.global_.offheight = 1920, 1080
    return env


def cam(lookat, dist, az, el):
    c = mujoco.MjvCamera()
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = dist, az, el
    return c


def run_episode(plan, capture=None, camera=None, size=(1280, 580)):
    """Re-simulate a dataset episode. capture: set of step indices to render (after that step)."""
    env = big_env()
    env.reset(plan["seed"], {"mode": plan["mode"], "difficulty": plan["difficulty"]})
    shots = {}

    def hook(e):
        t = len(ex.rec) - 1
        if capture and t in capture:
            shots[t] = e.render(camera(e) if callable(camera) else camera, *size)
    ex = ScriptedExpert(env, CFG, np.random.default_rng([CFG["seed"], plan["index"], 1]), frame_hook=hook)
    rec = ex.run_episode(plan["imperfect"])
    return rec, shots


def last_step(rec, seg, phase):
    ts = [t for t in range(seg["start"], seg["end"]) if PHASES[rec.phase[t]] == phase]
    return ts[-1] if ts else None


def scenes_grid():
    grid = [("standard", "easy"), ("standard", "cluster"), ("layout", "easy"), ("layout", "bin_edge"),
            ("lighting", "easy"), ("lighting", "occluded"), ("texture", "easy"), ("texture", "cluster"),
            ("base", "easy"), ("base", "bin_edge"), ("combined", "easy"), ("combined", "occluded")]
    env = big_env()
    tiles = []
    for i, (mode, diff) in enumerate(grid):
        env.reset(i, {"mode": mode, "difficulty": diff})
        im = env.render(None, 420, 420).copy()           # same overhead camera, higher resolution
        label = f"{mode} / {diff.replace('_', ' ')}"
        cv2.rectangle(im, (0, 384), (420, 420), (0, 0, 0), -1)
        cv2.putText(im, label, (10, 409), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(im)
    g = 8
    rows = [np.concatenate(sum([[t, np.zeros((420, g, 3), np.uint8)] for t in tiles[r * 4:(r + 1) * 4]], [])[:-1], 1)
            for r in range(3)]
    img = np.concatenate(sum([[r, np.zeros((g, rows[0].shape[1], 3), np.uint8)] for r in rows], [])[:-1], 0)
    imageio.imwrite(OUT / "slide3_randomised_scenes.png", img)
    print("  slide3_randomised_scenes.png", img.shape[1::-1])


def clean_sort():
    idx = json.load(open("data/expert/index.json"))
    plan = next(e for e in idx if not e["imperfect"] and e["difficulty"] == "easy" and e["success"]
                and e["mode"] == "standard")
    rec, _ = run_episode(plan)
    seg = rec.segments[1]                                   # second cube: first one already in its bin
    t = last_step(rec, seg, "transport")
    view = cam([0.15, 0.0, 0.03], 0.62, 205, -32)
    _, shots = run_episode(plan, {t}, view, (1280, 580))
    imageio.imwrite(OUT / "slide3_clean_sort.png", shots[t])
    print(f"  slide3_clean_sort.png  (dataset ep {plan['index']}, {plan['mode']}/{plan['difficulty']}, step {t})")


def mistake_recovery():
    idx = json.load(open("data/expert/index.json"))
    plan = next(e for e in idx if e["imperfect"] and e["success"] and any(
        s["outcome"] == "grasp_failed" and s["mistake"] != "none" for s in e["segments"]))
    rec, _ = run_episode(plan)
    bad = next(s for s in rec.segments if s["outcome"] == "grasp_failed" and s["mistake"] != "none")
    good = next(s for s in rec.segments if s["cube"] == bad["cube"] and s["outcome"] == "placed")
    t1, t2 = last_step(rec, bad, "lift"), last_step(rec, good, "lift")
    colour = bad["cube"]

    def follow(e):
        p = e.data.xpos[e.cube_body[colour]].copy()
        return cam([p[0], p[1], 0.03], 0.36, 200, -22)
    _, shots = run_episode(plan, {t1, t2}, follow, (760, 570))
    panels = []
    for t, txt, col in ((t1, "1  offset grasp: jaws close on air", (235, 80, 70)),
                        (t2, "2  recovery: cube re-located, re-grasped", (80, 200, 110))):
        im = shots[t].copy()
        cv2.rectangle(im, (0, 0), (760, 44), (0, 0, 0), -1)
        cv2.putText(im, txt, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2, cv2.LINE_AA)
        panels.append(im)
    img = np.concatenate([panels[0], np.zeros((570, 10, 3), np.uint8), panels[1]], 1)
    imageio.imwrite(OUT / "slide3_mistake_recovery.png", img)
    print(f"  slide3_mistake_recovery.png  (dataset ep {plan['index']}, {colour} cube: {bad['mistake']})")


def bin_edge_miss():
    """Same failing case as the Phase-2 grasp test (results/phase2/grasp_attempts.csv)."""
    import csv
    row = next(r for r in csv.DictReader(open("results/phase2/grasp_attempts.csv"))
               if r["difficulty"] == "bin_edge" and r["outcome"] == "grasp_failed")
    seed, mode, colour, yaw = int(row["seed"]), row["mode"], row["cube"], np.radians(float(row["yaw_deg"]))
    shots_out = {}
    for pass_ in (0, 1):
        env = big_env()
        env.reset(seed, {"mode": mode, "difficulty": "bin_edge"})
        env.scene.cube_yaw[colour] = yaw
        env.apply_scene(env.scene)
        p = env.data.xpos[env.cube_body[colour]].copy()
        view = cam([p[0], p[1], 0.025], 0.23, 110, -18)   # side view: open jaw on the bin wall

        def hook(e):
            t = len(ex.rec) - 1
            if pass_ == 1 and t == target:
                shots_out["img"] = e.render(view, 1280, 580)
        ex = ScriptedExpert(env, CFG, np.random.default_rng(0), frame_hook=hook)
        ex.rec = EpisodeRecorder()
        ex.obs = env._obs()
        ex.rec.add_gt(env.ground_truth())
        seg = ex.pick_and_place(env.cube_body[colour], "none", 0)
        if pass_ == 0:
            target = last_step(ex.rec, seg, "grasp")
    imageio.imwrite(OUT / "slide5_bin_edge_miss.png", shots_out["img"])
    print(f"  slide5_bin_edge_miss.png  (seed {seed}, {colour} cube rotated {row['yaw_deg'][:4]} deg, "
          f"outcome {seg['outcome']})")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    scenes_grid()
    clean_sort()
    mistake_recovery()
    bin_edge_miss()
