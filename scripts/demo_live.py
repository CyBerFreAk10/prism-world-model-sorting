"""Live demo: the scripted expert sorts the cubes in the MuJoCo viewer, while perception runs
on the overhead camera and its estimates are drawn in an inset.

    python scripts/demo_live.py                                   # standard scene
    python scripts/demo_live.py --mode combined --difficulty cluster --seed 7
    python scripts/demo_live.py --mode layout --seed 3            # shuffled bin order
    python scripts/demo_live.py --mistakes --seed 0               # injected mistakes + recovery
    python scripts/demo_live.py --speed 0.5                       # slow motion

Viewer: drag to rotate, right-drag to pan, scroll to zoom, Space pauses (MuJoCo default keys).
Close the window to quit.

Rendering uses GLFW (the display GPU), not EGL/CUDA, so the NVIDIA dGPU stays idle.
NOTE: this shows the scripted expert (Phases 1-3). PRISM's own planner arrives in Phase 6.
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ["MUJOCO_GL"] = "glfw"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from prism.env import SortingEnv  # noqa: E402
from prism.expert.expert import MISTAKES, PHASES, ScriptedExpert  # noqa: E402
from prism.perception.state import Perception  # noqa: E402

COLOURS = ["red", "green", "blue"]
BGR = {"red": (255, 60, 60), "green": (60, 220, 60), "blue": (70, 130, 255)}   # RGB tuples for drawing


class Stop(Exception):
    pass


def overlay(img, st, cam, scale):
    """Overhead image (what the robot sees) + perception estimates."""
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for c in COLOURS:
        b = st.bins[c]
        if not np.any(np.isnan(b.xy)):
            u, v = (cam.project(np.array([*b.xy, 0.0205]))[0] * scale).astype(int)
            h = int(17 * scale)
            cv2.rectangle(big, (u - h, v - h), (u + h, v + h), BGR[c], 2)
        s = st.cubes[c]
        if np.any(np.isnan(s.pos)):
            continue
        u, v = (cam.project(s.pos)[0] * scale).astype(int)
        if s.held:
            cv2.circle(big, (u, v), int(9 * scale), (255, 255, 255), 3)
            cv2.putText(big, "held", (u + 12, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        elif s.visible:
            cv2.drawMarker(big, (u, v), (255, 255, 255), cv2.MARKER_CROSS, int(10 * scale), 2)
        else:
            cv2.drawMarker(big, (u, v), (255, 255, 0), cv2.MARKER_TILTED_CROSS, int(10 * scale), 2)
            cv2.putText(big, f"last seen {s.age:.1f}s", (u + 10, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 0), 1)
    cv2.rectangle(big, (0, 0), (big.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(big, "overhead camera + perception", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(big, (0, 0), (big.shape[1] - 1, big.shape[0] - 1), (255, 255, 255), 2)
    return big


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mode", default="standard",
                    choices=["standard", "layout", "lighting", "texture", "base", "combined"])
    ap.add_argument("--difficulty", default="easy", choices=["easy", "cluster", "bin_edge", "occluded"])
    ap.add_argument("--mistakes", action="store_true", help="inject expert mistakes (and show recovery)")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    ap.add_argument("--inset", type=int, default=2, help="inset scale (1 = 224 px, 2 = 448 px)")
    ap.add_argument("--perceive-every", type=int, default=3,
                    help="run camera + perception every N control steps (rendering is the slow part)")
    args = ap.parse_args()

    env = SortingEnv(render_images=False)   # the demo renders the camera itself, every N steps
    env.reset(args.seed, {"mode": args.mode, "difficulty": args.difficulty})
    pcfg = yaml.safe_load(open("configs/perception.yaml"))
    # Perception sees every N-th frame, so the per-frame gripper-motion limit scales with N.
    pcfg["held"]["max_dq"] *= args.perceive_every
    P = Perception(yaml.safe_load(open("configs/env.yaml")), pcfg)
    P.set_calibration(env.scene.base_offset)
    cfg = yaml.safe_load(open("configs/expert.yaml"))
    if args.mistakes:      # make the demo reliably show a mistake: every pick gets one
        cfg["imperfect"]["picks_affected"] = [2, 3]
    bins_lr = "-".join(c[0].upper() for c in sorted(env.scene.bin_xy, key=lambda c: -env.scene.bin_xy[c][1]))
    print(f"scene: seed {args.seed}, {args.mode}/{args.difficulty}, bins left->right {bins_lr}")

    with mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:] = [0.13, 0.0, 0.04]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.75, 200, -32
        wall0, sim0 = time.time(), env.data.time
        n_step = [0]
        hook_ms = []

        def hook(e):
            if not v.is_running():
                raise Stop
            n_step[0] += 1
            t_h = time.perf_counter()
            if n_step[0] % args.perceive_every:
                v.sync()
                lag = (e.data.time - sim0) / args.speed - (time.time() - wall0)
                if lag > 0:
                    time.sleep(lag)
                return
            obs = ex.obs
            img = e.render()                       # overhead camera, 224x224 (what perception sees)
            st = P.update(img, obs["joint_pos"], obs["gripper"])
            inset = overlay(img, st, P.cam, args.inset)
            vp = v.viewport
            h, w = inset.shape[:2]
            rect = mujoco.MjrRect(max(vp.width - w - 10, 0), max(vp.height - h - 10, 0), w, h)
            phase = PHASES[ex.rec.phase[-1]]
            tgt = ex.rec.target[-1]
            mk = MISTAKES[ex.rec.mistake[-1]]
            rows_l = ["phase", "cube", "mistake", "sorted", "time"]
            sorted_n = sum(ex.rec.in_correct_bin[-1])
            rows_r = [phase, COLOURS[tgt] if tgt >= 0 else "-", mk if mk != "none" else "-",
                      f"{sorted_n}/3", f"{e.data.time:5.1f} s"]
            for c in COLOURS:
                s = st.cubes[c]
                rows_l.append(f"seen {c}")
                rows_r.append("held" if s.held else ("visible" if s.visible else f"hidden {s.age:.1f}s"))
            with v.lock():
                v.set_images((rect, inset))
                v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              "\n".join(rows_l), "\n".join(rows_r)),
                             (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                              f"PRISM demo  |  {args.mode} / {args.difficulty}  |  bins L->R {bins_lr}", None)])
            v.sync()
            hook_ms.append((time.perf_counter() - t_h) * 1000)
            lag = (e.data.time - sim0) / args.speed - (time.time() - wall0)
            if lag > 0:
                time.sleep(lag)

        ex = ScriptedExpert(env, cfg, np.random.default_rng(args.seed), frame_hook=hook)
        try:
            rec = ex.run_episode(imperfect=args.mistakes)
            m = rec.meta
            wall = time.time() - wall0
            print(f"playback: {m['n_steps']/20:.1f} s of robot time in {wall:.1f} s wall "
                  f"({m['n_steps']/20/wall:.2f}x real time; perception frame {np.median(hook_ms):.0f} ms)")
            print(f"done: {m['n_correct']}/3 cubes sorted in {m['n_steps']/20:.1f} s, "
                  f"{m['n_attempts']} pick attempts ({m['n_recoveries']} recoveries)")
            with v.lock():
                v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_200, mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT,
                             f"{m['n_correct']}/3 sorted", "close window to exit"))
            while v.is_running():       # keep the final scene up until the window is closed
                v.sync()
                time.sleep(0.05)
        except Stop:
            print("window closed")


if __name__ == "__main__":
    main()
