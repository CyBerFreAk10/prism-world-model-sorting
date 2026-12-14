"""Lighting stress test beyond the training range: does perception (with/without normalisation) hold up?

    python scripts/lighting_stress.py [--n 300]

Static scenes, lighting drawn from a much wider range than configs/randomisation.yaml:
diffuse 0.08-1.2, ambient 0-0.5, per-channel tint +-50%, light up to 70 deg off vertical.
Compares normalise = none / grayworld / grayworld_clahe on the SAME scenes.
"""
import argparse
import copy
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

COLOURS = ["red", "green", "blue"]
VARIANTS = ["none", "grayworld", "grayworld_clahe"]


def worker(seed):
    from prism.env import SortingEnv
    from prism.perception.state import Perception
    ecfg = yaml.safe_load(open("configs/env.yaml"))
    pcfg = yaml.safe_load(open("configs/perception.yaml"))
    env = SortingEnv()
    env.reset(seed, {"mode": "texture", "difficulty": "easy"})
    rng = np.random.default_rng([seed, 5])
    tilt, az = rng.uniform(0, 1.22), rng.uniform(-np.pi, np.pi)
    tint = 1 + rng.uniform(-0.5, 0.5, 3)
    level = float(rng.uniform(0.08, 1.2))
    env.scene.light_dir = [np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)]
    env.scene.light_diffuse = np.clip(level * tint, 0, 1.5).tolist()
    env.scene.light_ambient = np.clip(rng.uniform(0, 0.5) * tint, 0, 1).tolist()
    env.apply_scene(env.scene)
    obs = env._obs()
    gt = env.ground_truth()
    out = dict(seed=seed, level=level, tint_spread=float(tint.max() - tint.min()))
    for v in VARIANTS:
        pc = copy.deepcopy(pcfg)
        pc["seg"]["normalise"] = v
        P = Perception(ecfg, pc)
        P.set_calibration(env.scene.base_offset)
        st = P.update(obs["image"], obs["joint_pos"], obs["gripper"])
        errs = [np.linalg.norm(st.cubes[c].pos[:2] - gt.cube_pos[c][:2]) * 1000 if st.cubes[c].visible else np.inf
                for c in COLOURS]
        berrs = [np.linalg.norm(st.bins[c].xy - gt.bin_xy[c]) * 1000 if st.bins[c].visible else np.inf
                 for c in COLOURS]
        out[v] = dict(cube_ok=sum(e < 10 for e in errs), bin_ok=sum(e < 10 for e in berrs),
                      cube_err=[e for e in errs if np.isfinite(e)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    with mp.get_context("spawn").Pool(10) as p:
        res = p.map(worker, [300000 + i for i in range(args.n)])
    lines = ["# Lighting stress test (outside the training lighting range)", "",
             f"{args.n} static scenes; texture randomisation on; diffuse 0.08-1.2, tint +-50%, light tilt up to 70 deg.",
             "Cube/bin 'ok' = detected AND within 10 mm of ground truth.", "",
             "| normalise | scenes | cubes ok | bins ok | cube err median mm | all 3 cubes ok | dim scenes (diffuse<0.3): cubes ok |",
             "|---|---|---|---|---|---|---|"]
    dim = [r for r in res if r["level"] < 0.3]
    for v in VARIANTS:
        ce = np.concatenate([r[v]["cube_err"] for r in res])
        lines.append(f"| {v} | {len(res)} | {100*np.mean([r[v]['cube_ok'] for r in res])/3:.1f}% | "
                     f"{100*np.mean([r[v]['bin_ok'] for r in res])/3:.1f}% | {np.median(ce):.2f} | "
                     f"{100*np.mean([r[v]['cube_ok'] == 3 for r in res]):.1f}% | "
                     f"{100*np.mean([r[v]['cube_ok'] for r in dim])/3:.1f}% (n={len(dim)}) |")
    Path("results/phase3").mkdir(parents=True, exist_ok=True)
    Path("results/phase3/lighting_stress.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
