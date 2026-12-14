"""Phase 1 check: scene loads, arm tracks sinusoidal joint targets.

Saves results/phase1/sine_tracking.png (target vs actual per joint) and
results/phase1/sine_motion.gif (overhead + perspective views). Exits non-zero
if tracking is poor or the arm doesn't move.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from prism.env import SortingEnv  # noqa: E402
from prism.env.kinematics import ARM_JOINTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/phase1")
    ap.add_argument("--seconds", type=float, default=8.0)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    env = SortingEnv()
    env.reset(seed=0, randomisation_cfg="standard")
    hz = env.cfg["physics"]["control_hz"]
    n = int(args.seconds * hz)
    # Sinusoids around a raised mid pose; amplitudes keep every target inside the joint
    # limits and the arm above the table (min TCP height is reported).
    q0 = np.array([0.0, -1.1, 0.5, 0.9, 0.0, 0.7])
    amp = np.array([0.8, 0.3, 0.4, 0.4, 1.0, 0.6])
    freq = np.array([0.2, 0.3, 0.25, 0.35, 0.4, 0.5])
    cubes0 = {c: p.copy() for c, p in env.ground_truth().cube_pos.items()}
    for _ in range(hz):  # 1 s warm-up: move from home to the centre pose
        env.step(q0)

    persp = mujoco.MjvCamera()
    persp.lookat[:] = [0.12, 0.0, 0.08]
    persp.distance, persp.azimuth, persp.elevation = 0.75, 205, -28

    targets, actual, frames, tcp_z = [], [], [], []
    for k in range(n):
        tgt = q0 + amp * np.sin(2 * np.pi * freq * k / hz)
        obs, info = env.step(tgt)
        targets.append(np.clip(tgt, env.ctrl_lo, env.ctrl_hi))
        tcp_z.append(info["gt"].tcp_pos[2])
        actual.append(np.concatenate([obs["joint_pos"], [obs["gripper"]]]))
        if k % 2 == 0:
            side = env.render(persp, 298, 224)
            frames.append(np.concatenate([obs["image"], side], axis=1))
    targets, actual = np.array(targets), np.array(actual)

    names = ARM_JOINTS + ["gripper"]
    # Position servos lag their targets slightly; report the RMS error at the best
    # constant lag (0-3 control steps) per joint, plus that lag.
    lags, rms = [], []
    for i in range(6):
        best = min((np.sqrt(((targets[:n - L, i] - actual[L:, i]) ** 2).mean()), L) for L in range(4))
        rms.append(best[0])
        lags.append(best[1])
    rms = np.array(rms)
    excursion = actual.max(0) - actual.min(0)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    t = np.arange(n) / hz
    for i, ax in enumerate(axes.flat):
        ax.plot(t, targets[:, i], "--", label="target")
        ax.plot(t, actual[:, i], label="actual")
        ax.set_title(f"{names[i]}  (RMS err {rms[i]:.3f} rad @ {lags[i]}-step lag)", fontsize=9)
        ax.set_xlabel("s")
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(out / "sine_tracking.png", dpi=100)
    imageio.mimsave(out / "sine_motion.gif", frames, duration=2 / hz, loop=0)

    print(f"{'joint':14s} {'excursion':>10s} {'rms_err':>8s} {'lag_steps':>9s}")
    for i, nm in enumerate(names):
        print(f"{nm:14s} {excursion[i]:10.3f} {rms[i]:8.3f} {lags[i]:9d}")
    print(f"min TCP height during motion: {min(tcp_z):.3f} m")
    gt = info["gt"]
    moved = max(float(np.linalg.norm(gt.cube_pos[c] - cubes0[c])) for c in cubes0)
    print(f"max cube displacement during motion: {moved*1000:.2f} mm (should be ~0: arm never touched them)")
    ok = bool(np.all(excursion > 0.3) and np.all(rms < 0.1) and min(tcp_z) > 0.02 and moved < 1e-3)
    print("CHECK", "PASS" if ok else "FAIL", f"-> {out/'sine_tracking.png'}, {out/'sine_motion.gif'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
