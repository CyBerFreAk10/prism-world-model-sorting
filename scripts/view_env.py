"""Open the interactive MuJoCo viewer on a random scene.

    python scripts/view_env.py --seed 3 --mode combined --difficulty cluster [--sine]

--sine drives all joints with sinusoidal targets so you can watch the arm move.
Close the window to exit. Tip: press Ctrl+[0-5] style toggles in the viewer's left
panel to show collision geoms (group 3) and the finger pads.
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ["MUJOCO_GL"] = "glfw"  # the interactive viewer needs a window, not EGL
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402

from prism.env import SortingEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=int(time.time()) % 10000)
    ap.add_argument("--mode", default="combined")
    ap.add_argument("--difficulty", default="easy")
    ap.add_argument("--sine", action="store_true")
    args = ap.parse_args()

    env = SortingEnv(render_images=False)
    env.reset(seed=args.seed, randomisation_cfg={"mode": args.mode, "difficulty": args.difficulty})
    print(f"seed={args.seed} mode={args.mode} difficulty={args.difficulty}")
    print("scene:", {k: v for k, v in env.scene.to_dict().items() if k in ("bin_xy", "base_offset", "tags")})

    q0 = np.array(env.cfg["robot"]["ready_qpos"], float)
    amp = np.array([0.6, 0.25, 0.3, 0.3, 0.8, 0.5])
    freq = np.array([0.2, 0.3, 0.25, 0.35, 0.4, 0.5])
    with mujoco.viewer.launch_passive(env.model, env.data) as v:
        t0 = time.time()
        while v.is_running():
            if args.sine:
                t = env.data.time
                env.step(q0 + amp * np.sin(2 * np.pi * freq * t))
            else:
                env.step(env.data.ctrl.copy())
            v.sync()
            # run at roughly real time (one env step = 1/control_hz s)
            time.sleep(max(0.0, env.data.time - (time.time() - t0)))


if __name__ == "__main__":
    main()
