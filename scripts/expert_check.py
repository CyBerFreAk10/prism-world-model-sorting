"""Phase 2 CHECK.

    python scripts/expert_check.py [--clean-n 60] [--grasp-n 200] [--workers 8]

1. Expert success on clean scenes (no injected mistakes), per difficulty and mode.
2. Grasp success over single-cube attempts (target cube yaw re-drawn in 0-90 deg),
   per difficulty level.
3. Episode-length histogram (dataset + clean runs) and the recommended step cap.
4. Bin order inferred by the expert from scene colours vs ground truth, per episode.
5. GIF of 3 dataset episodes (overhead obs | perspective view), re-simulated deterministically.
6. Dataset statistics.
Outputs go to results/phase2/.
"""
import argparse
import csv
import json
import multiprocessing as mp
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

MODES = ["standard", "layout", "lighting", "texture", "base", "combined"]
DIFFS = ["easy", "cluster", "bin_edge", "occluded"]
CLEAN_SEED_BASE = 50000   # disjoint from dataset seeds (0..) and eval seeds (100000+)
GRASP_SEED_BASE = 60000


def clean_worker(args):
    seed, mode, diff = args
    from prism.env import SortingEnv
    from prism.expert.expert import ScriptedExpert
    cfg = yaml.safe_load(open("configs/expert.yaml"))
    env = SortingEnv(render_images=False)
    env.reset(seed, {"mode": mode, "difficulty": diff})
    rec = ScriptedExpert(env, cfg, np.random.default_rng(seed)).run_episode(imperfect=False)
    m = rec.meta
    return dict(seed=seed, mode=mode, difficulty=diff, success=m["success"], n_correct=m["n_correct"],
                n_steps=m["n_steps"], n_attempts=m["n_attempts"], inferred=m["inferred_bin_order"],
                gt=m["gt_bin_order"], match=m["bin_order_match"],
                failures=[(s["cube"], s["outcome"]) for s in rec.segments if s["outcome"] != "placed"])


def grasp_worker(args):
    seed, mode, diff = args
    from prism.env import SortingEnv
    from prism.env.scene import COLOR_NAMES
    from prism.expert.expert import ScriptedExpert
    cfg = yaml.safe_load(open("configs/expert.yaml"))
    env = SortingEnv(render_images=False)
    env.reset(seed, {"mode": mode, "difficulty": diff})
    rng = np.random.default_rng([seed, 7])
    tags = env.scene.tags
    target = tags.get("edge_cube") or tags.get("occluded_cube") or str(rng.choice(COLOR_NAMES))
    # Re-draw the target cube's yaw uniformly in [0, 90] deg and re-validate the scene.
    for _ in range(20):
        env.scene.cube_yaw[target] = float(rng.uniform(0, np.pi / 2))
        env.apply_scene(env.scene)
        ok, _ = env._validate(env.scene)
        if ok:
            break
    else:
        return dict(seed=seed, mode=mode, difficulty=diff, skipped=True)
    ex = ScriptedExpert(env, cfg, rng)
    from prism.expert.expert import EpisodeRecorder
    ex.rec = EpisodeRecorder()
    ex.obs = env._obs()
    ex.rec.add_gt(env.ground_truth())
    seg = ex.pick_and_place(env.cube_body[target], "none", 0)
    return dict(seed=seed, mode=mode, difficulty=diff, cube=target, yaw_deg=np.degrees(env.scene.cube_yaw[target]),
                grasp_success=bool(seg.get("grasp_success", False)), placed=bool(seg.get("placed", False)),
                outcome=seg["outcome"], skipped=False)


def gif_episode(plan, cfg, out_path, title):
    """Re-simulate a dataset episode (deterministic) with an extra perspective camera."""
    import imageio
    import mujoco

    from prism.env import SortingEnv
    from prism.expert.expert import PHASES, ScriptedExpert
    env = SortingEnv()
    env.reset(plan["seed"], {"mode": plan["mode"], "difficulty": plan["difficulty"]})
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.13, 0.0, 0.03]
    cam.distance, cam.azimuth, cam.elevation = 0.62, 200, -35
    frames = []

    def hook(e):
        if e.t % 2 == 0:
            frames.append((e.render(), e.render(cam, 298, 224)))
    ex = ScriptedExpert(env, cfg, np.random.default_rng([cfg["seed"], plan["index"], 1]), frame_hook=hook)
    rec = ex.run_episode(plan["imperfect"])
    import cv2
    out = []
    for k, (a, b) in enumerate(frames):
        f = np.concatenate([a, b], 1).copy()
        t = min(2 * k, len(rec.phase) - 1)
        txt = f"{title} | t={t/20:4.1f}s {PHASES[rec.phase[t]]}"
        if rec.mistake[t]:
            txt += " [MISTAKE]"
        cv2.putText(f, txt, (4, 216), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(f, txt, (4, 216), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 1, cv2.LINE_AA)
        out.append(f)
    imageio.mimsave(out_path, out, duration=0.1, loop=0)
    return rec.meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-n", type=int, default=60)
    ap.add_argument("--grasp-n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--data", default="data/expert")
    ap.add_argument("--out", default="results/phase2")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open("configs/expert.yaml"))
    report = []

    def say(s=""):
        print(s)
        report.append(s)

    pool = mp.get_context("spawn").Pool(args.workers)

    # ---------------- 1. clean success
    jobs = [(CLEAN_SEED_BASE + i, MODES[i % 6], DIFFS[(i // 6) % 4]) for i in range(args.clean_n)]
    clean = pool.map(clean_worker, jobs)
    say(f"## 1. Expert success on clean scenes (no injected mistakes), n={len(clean)}")
    say(f"overall: {sum(r['success'] for r in clean)}/{len(clean)} = "
        f"{100*np.mean([r['success'] for r in clean]):.1f}%   per-cube: "
        f"{100*np.mean([r['n_correct'] for r in clean])/3:.1f}%")
    for key, vals in (("difficulty", DIFFS), ("mode", MODES)):
        say(f"by {key}: " + ", ".join(
            f"{v} {sum(r['success'] for r in clean if r[key] == v)}/{sum(r[key] == v for r in clean)}" for v in vals))
    for r in clean:
        if not r["success"]:
            say(f"  failure: seed {r['seed']} {r['mode']}/{r['difficulty']}: {r['failures']}")

    # ---------------- 2. single-cube grasp attempts
    gjobs = [(GRASP_SEED_BASE + i, MODES[(i // 4) % 6], DIFFS[i % 4]) for i in range(args.grasp_n)]
    grasps = [g for g in pool.map(grasp_worker, gjobs) if not g["skipped"]]
    with open(out / "grasp_attempts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grasps[0].keys()))
        w.writeheader()
        w.writerows(grasps)
    say()
    say(f"## 2. Single-cube grasp attempts (yaw ~ U[0,90] deg, one attempt, no recovery), n={len(grasps)}")
    say("| difficulty | attempts | grasp success | placed in correct bin | failure outcomes |")
    say("|---|---|---|---|---|")
    for d in DIFFS + ["ALL"]:
        g = [x for x in grasps if d in ("ALL", x["difficulty"])]
        fails = Counter(x["outcome"] for x in g if x["outcome"] != "placed")
        say(f"| {d} | {len(g)} | {100*np.mean([x['grasp_success'] for x in g]):.1f}% | "
            f"{100*np.mean([x['placed'] for x in g]):.1f}% | {dict(fails) or '-'} |")
    pool.close()

    # ---------------- 3. episode lengths + cap
    index = json.load(open(Path(args.data) / "index.json"))
    eps = [e for e in index if "error" not in e]
    lens_ds = np.array([e["n_steps"] for e in eps])
    lens_clean = np.array([r["n_steps"] for r in clean])
    allx = np.concatenate([lens_ds, lens_clean])
    p99 = np.percentile(allx, 99)
    cap = int(np.ceil(1.25 * max(p99, allx.max()) / 50) * 50)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.5))
    bins = np.arange(0, cap + 50, 25)
    ax.hist([lens_ds[[not e["imperfect"] for e in eps]], lens_ds[[e["imperfect"] for e in eps]], lens_clean],
            bins=bins, stacked=True, label=["dataset, clean", "dataset, imperfect", "clean check runs"])
    ax.axvline(cap, color="k", ls="--", label=f"step cap = {cap}")
    ax.axvline(300, color="r", ls=":", label="old 300 cap")
    ax.set_xlabel("episode length (steps @ 20 Hz)")
    ax.set_ylabel("episodes")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "episode_lengths.png", dpi=110)
    say()
    say("## 3. Episode lengths (steps @ 20 Hz)")
    for name, L in (("dataset clean", lens_ds[[not e["imperfect"] for e in eps]]),
                    ("dataset imperfect", lens_ds[[e["imperfect"] for e in eps]]), ("clean check runs", lens_clean)):
        say(f"{name:18s} n={len(L):3d} min {L.min()} median {np.median(L):.0f} p95 {np.percentile(L, 95):.0f} max {L.max()}")
    say(f"episodes > 300 steps: {np.mean(allx > 300)*100:.0f}%  -> step cap = ceil50(1.25 x max(p99, max)) = {cap}"
        f" ({cap/20:.0f} s)")

    # ---------------- 4. bin order inferred vs GT
    rows = [dict(source="dataset", seed=e["seed"], mode=e["mode"], difficulty=e["difficulty"],
                 inferred="-".join(e["inferred_bin_order"]), gt="-".join(e["gt_bin_order"]),
                 match=e["bin_order_match"], cube_to_bin=json.dumps(e["inferred_cube_to_bin"])) for e in eps]
    rows += [dict(source="clean_check", seed=r["seed"], mode=r["mode"], difficulty=r["difficulty"],
                  inferred="-".join(r["inferred"]), gt="-".join(r["gt"]), match=r["match"], cube_to_bin="")
             for r in clean]
    with open(out / "bin_order_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    say()
    say("## 4. Bin order read from scene colours vs ground truth (left->right in overhead image)")
    say(f"match: {sum(r['match'] for r in rows)}/{len(rows)} episodes; distinct orders seen: "
        f"{dict(Counter(r['gt'] for r in rows))}")
    cube_ok = all(all(k == v for k, v in json.loads(r["cube_to_bin"]).items()) for r in rows if r["cube_to_bin"])
    say(f"cube->bin colour matching correct in every dataset episode: {cube_ok}")
    for r in [r for r in rows if r["mode"] in ("layout", "combined")][:4]:
        say(f"  e.g. seed {r['seed']} {r['mode']}: inferred {r['inferred']}  gt {r['gt']}")

    # ---------------- 5. GIFs
    say()
    say("## 5. GIFs")
    picks = []
    clean_easy = [e for e in eps if not e["imperfect"] and e["difficulty"] == "easy" and e["success"]]
    shuffled = [e for e in eps if e["gt_bin_order"] != ["red", "green", "blue"] and e["success"]
                and not e["imperfect"]]
    recovered = [e for e in eps if e["imperfect"] and e["success"] and e["n_recoveries"] > 0]
    for name, lst in (("clean", clean_easy), ("shuffled_bins", shuffled), ("mistake_recovery", recovered)):
        if lst:
            e = lst[0]
            p = out / f"episode_{name}_ep{e['index']:04d}.gif"
            m = gif_episode(e, cfg, p, f"ep{e['index']} {e['mode']}/{e['difficulty']}")
            assert m["n_steps"] == e["n_steps"], "re-simulation diverged from the dataset episode"
            say(f"{p}  ({e['mode']}/{e['difficulty']}, imperfect={e['imperfect']}, mistakes={e['mistakes']})")
            picks.append(e["index"])

    # ---------------- 6. dataset stats
    splits = json.load(open(Path(args.data) / "splits.json"))
    segs = [s for e in eps for s in e["segments"]]
    say()
    say(f"## 6. Dataset stats ({args.data})")
    say(f"episodes {len(eps)} (scene errors {len(index)-len(eps)}), frames {lens_ds.sum()} "
        f"({lens_ds.sum()/20/60:.1f} min @20Hz), size {sum(f.stat().st_size for f in Path(args.data).glob('*.h5'))/1e9:.2f} GB")
    say(f"splits (by episode = unique scene seed): " + ", ".join(f"{k} {len(splits[k])}" for k in ("train", "val", "test")))
    for k in ("train", "val", "test"):
        sub = [e for e in eps if e["index"] in set(splits[k])]
        say(f"  {k:5s}: difficulty {dict(Counter(e['difficulty'] for e in sub))}, "
            f"imperfect {sum(e['imperfect'] for e in sub)}")
    say(f"mode counts: {dict(Counter(e['mode'] for e in eps))}")
    say(f"difficulty counts: {dict(Counter(e['difficulty'] for e in eps))}")
    say(f"imperfect episodes: {sum(e['imperfect'] for e in eps)} ({100*np.mean([e['imperfect'] for e in eps]):.0f}%)")
    say(f"episode success: clean {np.mean([e['success'] for e in eps if not e['imperfect']])*100:.1f}%, "
        f"imperfect (after recovery) {np.mean([e['success'] for e in eps if e['imperfect']])*100:.1f}%")
    say(f"pick attempts {len(segs)}: outcomes {dict(Counter(s['outcome'] for s in segs))}")
    say(f"injected mistakes: {dict(Counter(s['mistake'] for s in segs if s['mistake'] != 'none'))}")
    gs = [s.get("grasp_success", False) for s in segs]
    say(f"grasp success labels: {sum(gs)} positive / {len(gs) - sum(gs)} negative "
        f"(negatives give the world model failure examples)")
    say(f"recovery attempts: {sum(s['attempt'] > 0 for s in segs)}, drop events: {sum(e['n_drops'] for e in eps)}, "
        f"collision steps: {sum(e['n_collision_steps'] for e in eps)} "
        f"({100*sum(e['n_collision_steps'] for e in eps)/lens_ds.sum():.1f}% of frames)")
    import h5py
    ct = Counter()
    for e in eps:
        with h5py.File(Path(args.data) / e["file"]) as f:
            for k in ("coll_table", "coll_bin", "coll_other_cube"):
                ct[k] += int(f["labels"][k][()].sum())
    say(f"collision steps by type: {dict(ct)}")
    (out / "report.md").write_text("\n".join(report) + "\n")
    json.dump({"step_cap": cap}, open(out / "step_cap.json", "w"))
    print(f"\nreport -> {out/'report.md'}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
