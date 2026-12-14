"""Save a labelled grid of 12 overhead images across randomisation modes/difficulties.

    python scripts/random_scenes.py [--out results/phase1/random_scenes.png] [--seed 0]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from prism.env import SortingEnv  # noqa: E402

GRID = [  # (mode, difficulty) - every mode at least once, every difficulty at least twice
    ("standard", "easy"), ("standard", "cluster"), ("layout", "easy"), ("layout", "bin_edge"),
    ("lighting", "easy"), ("lighting", "occluded"), ("texture", "easy"), ("texture", "cluster"),
    ("base", "easy"), ("base", "bin_edge"), ("combined", "easy"), ("combined", "occluded"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase1/random_scenes.png")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    env = SortingEnv()
    fig, axes = plt.subplots(3, 4, figsize=(12, 9.6))
    for i, ((mode, diff), ax) in enumerate(zip(GRID, axes.flat)):
        seed = args.seed + i
        obs = env.reset(seed=seed, randomisation_cfg={"mode": mode, "difficulty": diff})
        ax.imshow(obs["image"])  # the exact 224x224 observation the planner will see
        order = sorted(env.scene.bin_xy, key=lambda c: -env.scene.bin_xy[c][1])  # left->right in image
        vis = min(env.scene.tags["visible_fraction"].values())
        ax.set_title(f"{mode} / {diff}  (seed {seed})\nbins L->R: {'-'.join(c[0].upper() for c in order)}"
                     f"   min vis {vis:.2f}", fontsize=9)
        ax.axis("off")
    fig.suptitle("PRISM overhead observations (224x224) across randomisation modes", fontsize=12)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
