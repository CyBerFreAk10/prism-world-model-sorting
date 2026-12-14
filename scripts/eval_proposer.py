"""Phase 4 CHECK for the ACT proposer.

    python scripts/eval_proposer.py diversity --ckpt checkpoints/act_kl10 [--variants z1 z2 z3 z1n0.3]
    python scripts/eval_proposer.py rollout   --ckpt checkpoints/act_kl10 [--n 24]
    python scripts/eval_proposer.py latency   --ckpt checkpoints/act_kl10

diversity: 20 states (raw HDF5 frames from 20 different held-out episodes); 32 candidates per
  state per variant. End-point = TCP position (FK of the joint targets) at step k (end of the
  executed segment) and at the chunk end. Spread = mean distance of the 32 end-points from their
  centroid (mm). Pairwise action distance = mean over candidate pairs of the RMS joint difference
  over the executed k steps (rad).
  Variant names: z<scale>[n<noise_std>], e.g. z2 = z~N(0,2^2), z1n0.3 = z~N(0,1) + smooth noise 0.3 std.
rollout: ACT alone at z = 0 in the planner's execution scheme (execute first k steps, re-infer),
  raw env renders, scenes = seeds >= 100000 covering every mode x difficulty.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

MODES = ["standard", "layout", "lighting", "texture", "base", "combined"]
DIFFS = ["easy", "cluster", "bin_edge", "occluded"]
OUT = Path("results/phase4")


def parse_variant(v):
    m = re.fullmatch(r"z([\d.]+)(?:n([\d.]+))?", v)
    return float(m.group(1)), float(m.group(2) or 0.0)


def fk_model():
    from prism.env.kinematics import Kinematics
    from prism.env.scene import build_model
    m = build_model(yaml.safe_load(open("configs/env.yaml")))
    return m, Kinematics(m)


def set_base(m, offset):
    bid = m.body("base").id
    if not hasattr(set_base, "p0"):
        set_base.p0 = m.body_pos[bid].copy()
    dx, dy, dyaw = offset
    m.body_pos[bid] = set_base.p0 + [dx, dy, 0]
    m.body_quat[bid] = [np.cos(dyaw / 2), 0, 0, np.sin(dyaw / 2)]


def diversity(args):
    from prism.proposer.act_proposer import ACTProposer
    P = ACTProposer(args.ckpt)
    k = P.n_action_steps
    m, K = fk_model()
    rng = np.random.default_rng(0)
    sp = json.load(open("data/expert/splits.json"))
    eps = (sp["test"] + sp["val"])[:20]
    states = []
    for i in eps:
        with h5py.File(f"data/expert/ep_{i:04d}.h5") as f:
            ph = f["labels/phase"][()]
            ok = np.nonzero(ph != 8)[0]           # skip the final 'home' phase
            t = int(rng.choice(ok[: max(1, len(ok) - 10)]))
            states.append(dict(ep=i, t=t, scene=json.loads(f.attrs["scene"]),
                               obs={"image": f["obs/image"][t], "joint_pos": f["obs/joint_pos"][t],
                                    "gripper": float(f["obs/gripper"][t])}))
    res = {}
    for v in args.variants:
        zs, ns = parse_variant(v)
        rows = []
        for s in states:
            set_base(m, s["scene"]["base_offset"])
            c = P.propose(s["obs"], 32, np.random.default_rng([s["ep"], s["t"]]), z_scale=zs, noise_std=ns)
            A = c.actions
            ek = np.stack([K.fk(a[k - 1, :5])[0] for a in A])
            ee = np.stack([K.fk(a[-1, :5])[0] for a in A])
            spread = lambda P_: float(np.mean(np.linalg.norm(P_ - P_.mean(0), axis=1)) * 1000)  # noqa: E731
            d = A[:, None, :k] - A[None, :, :k]
            rms = np.sqrt((d ** 2).mean((2, 3)))
            iu = np.triu_indices(32, 1)
            rows.append(dict(ep=s["ep"], t=s["t"], spread_k_mm=spread(ek), spread_end_mm=spread(ee),
                             max_pair_k_mm=float(np.max(np.linalg.norm(ek[:, None] - ek[None], axis=-1)) * 1000),
                             pair_action_rms_k=float(rms[iu].mean()), grip_std_k=float(A[:, k - 1, 5].std()),
                             endpoints_k=ek.tolist(), nominal_k=ek[0].tolist()))
        res[v] = rows
        sk = [r["spread_k_mm"] for r in rows]
        print(f"{v:8s} spread@k median {np.median(sk):6.1f} mm (min {min(sk):5.1f}, max {max(sk):5.1f}) | "
              f"spread@end {np.median([r['spread_end_mm'] for r in rows]):6.1f} mm | "
              f"pairwise action RMS@k {np.median([r['pair_action_rms_k'] for r in rows]):.4f} rad | "
              f"gripper std {np.median([r['grip_std_k'] for r in rows]):.3f} rad", flush=True)
    tag = Path(args.ckpt).name
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"ckpt": args.ckpt, "k": k, "states": [(s["ep"], s["t"]) for s in states], "results": res},
              open(OUT / f"diversity_{tag}.json", "w"))
    plot_diversity(res, states, tag)


def plot_diversity(res, states, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from prism.perception.camera import Camera
    cam = Camera.from_config(yaml.safe_load(open("configs/env.yaml"))["camera"])
    variants = list(res)
    show = [0, 5, 10, 15]
    fig, axes = plt.subplots(len(show), len(variants) + 1, figsize=(3.2 * (len(variants) + 1), 3.2 * len(show)),
                             squeeze=False)
    for r_i, si in enumerate(show):
        for c_i, v in enumerate(variants):
            ax = axes[r_i, c_i]
            ax.imshow(states[si]["obs"]["image"])
            row = res[v][si]
            uv = cam.project(np.array(row["endpoints_k"]))
            ax.scatter(uv[1:, 0], uv[1:, 1], s=10, c="cyan", edgecolors="k", linewidths=0.3)
            u0 = cam.project(np.array(row["nominal_k"]))[0]
            ax.scatter([u0[0]], [u0[1]], s=60, marker="*", c="magenta", edgecolors="k")
            ax.set_title(f"{v}: spread {row['spread_k_mm']:.1f} mm", fontsize=8)
            ax.axis("off")
        axes[r_i, -1].axis("off")
    ax = fig.add_subplot(1, len(variants) + 1, len(variants) + 1)
    ax.boxplot([[r["spread_k_mm"] for r in res[v]] for v in variants], tick_labels=variants)
    ax.axhline(15, color="r", ls="--", label="15 mm target")
    ax.set_ylabel("end-point spread at step k (mm)")
    ax.legend(fontsize=7)
    fig.suptitle(f"{tag}: gripper end-points (step k) of 32 candidates; * = z=0 (nominal)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"diversity_{tag}.png", dpi=90)
    print(f"plot -> {OUT / f'diversity_{tag}.png'}")


def rollout(args):
    from prism.env import SortingEnv
    from prism.proposer.act_proposer import ACTProposer
    P = ACTProposer(args.ckpt)
    k = P.n_action_steps
    cap = yaml.safe_load(open("configs/env.yaml"))["episode"]["max_steps"]
    env = SortingEnv()
    jobs = [(100000 + i, MODES[i % 6], DIFFS[(i // 6) % 4]) for i in range(args.n)]
    rows = []
    for seed, mode, diff in jobs:
        obs = env.reset(seed, {"mode": mode, "difficulty": diff})
        P.reset()
        steps, t_success, lat = 0, None, []
        while steps < cap:
            t0 = time.perf_counter()
            chunk = P.propose(obs, 1, np.random.default_rng(0)).actions[0]      # z = 0
            lat.append((time.perf_counter() - t0) * 1000)
            for a in chunk[:k]:
                obs, info = env.step(a)
                steps += 1
            gt = info["gt"]
            if all(gt.in_bin[c] == c for c in gt.in_bin):
                t_success = steps
                break
        n_ok = sum(gt.in_bin[c] == c for c in gt.in_bin)
        rows.append(dict(seed=seed, mode=mode, difficulty=diff, success=t_success is not None, n_correct=n_ok,
                         steps=steps, time_s=steps / 20, infer_ms_median=float(np.median(lat))))
        print(f"seed {seed} {mode:9s} {diff:9s} success={t_success is not None!s:5s} cubes {n_ok}/3 "
              f"steps {steps}", flush=True)
    tag = Path(args.ckpt).name
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(OUT / f"rollout_{tag}.json", "w"), indent=1)
    lines = [f"# ACT alone (z = 0), execute k={k} steps then re-infer — {tag}", "",
             f"{len(rows)} scenes (seeds {jobs[0][0]}-{jobs[-1][0]}), raw renders, step cap {cap}.", "",
             "| group | scenes | full success | cubes correct | median steps (successes) |", "|---|---|---|---|---|"]
    for key, vals in (("difficulty", DIFFS), ("mode", MODES)):
        for v in vals:
            R = [r for r in rows if r[key] == v]
            st = [r["steps"] for r in R if r["success"]]
            lines.append(f"| {key}={v} | {len(R)} | {sum(r['success'] for r in R)}/{len(R)} | "
                         f"{sum(r['n_correct'] for r in R)}/{3*len(R)} | {np.median(st) if st else '-'} |")
    st = [r["steps"] for r in rows if r["success"]]
    lines.append(f"| **ALL** | {len(rows)} | **{sum(r['success'] for r in rows)}/{len(rows)}** | "
                 f"{sum(r['n_correct'] for r in rows)}/{3*len(rows)} | {np.median(st) if st else '-'} |")
    (OUT / f"rollout_{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def latency(args):
    import torch

    from prism.proposer.act_proposer import ACTProposer
    torch.cuda.reset_peak_memory_stats()
    P = ACTProposer(args.ckpt)
    with h5py.File("data/expert/ep_0000.h5") as f:
        obs = {"image": f["obs/image"][50], "joint_pos": f["obs/joint_pos"][50], "gripper": float(f["obs/gripper"][50])}
    rng = np.random.default_rng(0)
    for n in (1, 32):
        ts = []
        for i in range(60):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            P.propose(obs, n, rng)
            torch.cuda.synchronize()
            if i >= 10:
                ts.append((time.perf_counter() - t0) * 1000)
        print(f"batch {n:2d}: median {np.median(ts):.1f} ms, p95 {np.percentile(ts, 95):.1f} ms")
    print(f"inference VRAM peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["diversity", "rollout", "latency"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--variants", nargs="+", default=["z1", "z2", "z3"])
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()
    {"diversity": diversity, "rollout": rollout, "latency": latency}[a.cmd](a)
