"""Export slide-ready outputs (figures, charts, tables, headline numbers) to results/ppt_assets/.

    python scripts/export_ppt_assets.py

Everything is regenerated from results/ files, so re-run after later phases.
Charts are 16:9-friendly (10 x 5.6 in @ 200 dpi, white background, large fonts).
"""
import csv
import json
import re
import shutil
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

R = Path("results")
OUT = R / "ppt_assets"
INK, MUTED, GRID = "#1F2933", "#7B8794", "#E4E7EB"
PRIMARY, ACCENT, GOOD, BAD = "#2E5A88", "#D9822B", "#3C8D5A", "#C0392B"
plt.rcParams.update({"font.size": 14, "axes.titlesize": 17, "axes.labelsize": 14, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
                     "axes.axisbelow": True, "figure.facecolor": "white", "savefig.facecolor": "white"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("  ", name)


def label_bars(ax, bars, fmt="{:.0f}%", dy=1.0):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt.format(b.get_height()),
                ha="center", va="bottom", fontsize=12, color=INK)


# ---------------------------------------------------------------- copied figures
def copy_figures():
    for src, dst in [("phase1/random_scenes.png", "fig_scene_randomisation_grid.png"),
                     ("phase1/sine_tracking.png", "fig_joint_tracking.png"),
                     ("phase1/sine_motion.gif", "anim_arm_sine_motion.gif"),
                     ("phase2/episode_lengths.png", "fig_episode_lengths.png"),
                     ("phase3/overlay_examples.png", "fig_perception_overlay.png"),
                     ("phase4/diversity_act_kl1.png", "fig_candidate_endpoints_PRELIMINARY.png")]:
        shutil.copy(R / src, OUT / dst)
        print("  ", dst)
    for g in sorted((R / "phase2").glob("episode_*.gif")):
        name = re.sub(r"_ep\d+", "", g.stem).replace("episode_", "")
        shutil.copy(g, OUT / f"anim_expert_{name}.gif")
        frames = imageio.mimread(g, memtest=False)
        picks = [frames[int(i)][..., :3] for i in np.linspace(0, len(frames) - 1, 6)[1:-1]]
        strip = np.concatenate([np.pad(p, ((0, 0), (0, 6), (0, 0)), constant_values=255) for p in picks], 1)
        imageio.imwrite(OUT / f"fig_expert_{name}_frames.png", strip)
        print("  ", f"anim_expert_{name}.gif + fig_expert_{name}_frames.png")


# ---------------------------------------------------------------- charts
def chart_expert():
    rep = (R / "phase2/report.md").read_text()
    m = re.search(r"by difficulty: (.*)", rep).group(1)
    clean = {k: (int(a), int(b)) for k, a, b in re.findall(r"(\w+) (\d+)/(\d+)", m)}
    rows = list(csv.DictReader(open(R / "phase2/grasp_attempts.csv")))
    diffs = ["easy", "cluster", "bin_edge", "occluded"]
    grasp = {d: 100 * np.mean([r["grasp_success"] == "True" for r in rows if r["difficulty"] == d]) for d in diffs}
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    b1 = ax.bar(x - 0.2, [100 * clean[d][0] / clean[d][1] for d in diffs], 0.38, color=PRIMARY,
                label="Full sort, clean scenes (60 episodes)")
    b2 = ax.bar(x + 0.2, [grasp[d] for d in diffs], 0.38, color=ACCENT,
                label="Single-cube grasp, yaw 0-90° (200 attempts)")
    label_bars(ax, b1)
    label_bars(ax, b2)
    ax.axhline(90, color=MUTED, ls="--", lw=1.2)
    ax.text(1.005, 90, "90%\ntarget", color=MUTED, fontsize=10, ha="left", va="center",
            transform=ax.get_yaxis_transform())
    ax.set_xticks(x, ["Easy", "Cluster", "Bin edge", "Occluded"])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Success (%)")
    ax.set_title("Scripted expert success by scene difficulty", pad=34)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=11, frameon=False)
    save(fig, "chart_expert_success.png")


def chart_dataset_balance():
    rows = [r for r in csv.DictReader(open(R / "datasets/balance.csv")) if r["split"] == "all"]
    names = ["ACT training set", "World-model set\n(mistake-heavy)"]
    ok = [int(r["grasp_success"]) for r in rows]
    bad = [int(r["grasp_fail"]) for r in rows]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    y = np.arange(2)
    ax.barh(y, ok, color=GOOD, label="Grasp succeeded")
    ax.barh(y, bad, left=ok, color=BAD, label="Grasp failed")
    for i in range(2):
        tot = ok[i] + bad[i]
        ax.text(tot + 10, i, f"{bad[i]} failed / {tot} attempts  ({100*bad[i]/tot:.1f}%)", va="center", fontsize=13)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1150)
    ax.set_xlabel("Grasp attempts")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    ax.set_title("Outcome balance: the world model needs failures to learn from")
    ax.legend(loc="lower right", fontsize=11, frameon=False)
    save(fig, "chart_dataset_grasp_balance.png")


def chart_perception():
    for key, fname, labels in [("mode", "by_mode", None), ("difficulty", "by_difficulty", None)]:
        rows = [r for r in csv.DictReader(open(R / f"phase3/{fname}_baseline.csv")) if r[key] != "ALL"]
        names = [r[key].replace("_", " ").capitalize() for r in rows]
        med = [float(r["vis_err_med_mm"]) for r in rows]
        p95 = [float(r["vis_err_p95_mm"]) for r in rows]
        x = np.arange(len(rows))
        fig, ax = plt.subplots(figsize=(10, 5.6))
        b1 = ax.bar(x - 0.2, med, 0.38, color=PRIMARY, label="Median")
        b2 = ax.bar(x + 0.2, p95, 0.38, color="#9FB3C8", label="95th percentile")
        label_bars(ax, b1, "{:.1f}", 0.08)
        label_bars(ax, b2, "{:.1f}", 0.08)
        ax.set_xticks(x, names)
        ax.set_ylabel("Cube position error (mm)")
        ax.set_ylim(0, max(p95) * 1.25)
        ax.set_title(f"Perception accuracy by {key} (visible cubes; colour accuracy 100%)")
        ax.legend(frameon=False, fontsize=11)
        save(fig, f"chart_perception_error_by_{key}.png")


def chart_perception_fixes():
    # Values from results/phase3/summary.md (same eval set before/after each fix).
    items = [("Visible cube error\n(median, mm)", 3.2, 0.9), ("Partly hidden cube\nerror (median, mm)", 12.2, 2.3),
             ("Hidden cube last-seen\nerror (median, mm)", 11.7, 2.1),
             ("Cube at same-colour bin:\n% off by >10 mm", 10.0, 1.4)]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    x = np.arange(len(items))
    b1 = ax.bar(x - 0.2, [i[1] for i in items], 0.38, color="#BCCCDC", label="Before fix")
    b2 = ax.bar(x + 0.2, [i[2] for i in items], 0.38, color=GOOD, label="After fix")
    label_bars(ax, b1, "{:.1f}", 0.2)
    label_bars(ax, b2, "{:.1f}", 0.2)
    ax.set_xticks(x, [i[0] for i in items], fontsize=12)
    ax.set_ylim(0, 14.5)
    ax.set_title("Perception: problems found in evaluation, and the effect of each fix")
    ax.legend(frameon=False, fontsize=11)
    save(fig, "chart_perception_fixes_before_after.png")


def chart_lighting():
    txt = (R / "phase3/lighting_stress.md").read_text()
    rows = re.findall(r"\| (none|grayworld|grayworld_clahe) \| \d+ \| ([\d.]+)%", txt)
    names = {"none": "No normalisation\n(used)", "grayworld": "Gray-world\nwhite balance",
             "grayworld_clahe": "Gray-world\n+ CLAHE"}
    fig, ax = plt.subplots(figsize=(10, 5.6))
    vals = [float(v) for _, v in rows]
    bars = ax.bar([names[n] for n, _ in rows], vals, color=[GOOD, BAD, MUTED], width=0.55)
    label_bars(ax, bars, "{:.1f}%", 0.3)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Cubes located within 10 mm (%)")
    ax.set_title("Extreme-lighting stress test (300 scenes): normalisation didn't help")
    save(fig, "chart_lighting_stress.png")


def chart_diversity():
    d1 = json.load(open(R / "phase4/diversity_act_kl1.json"))["results"]
    d10 = json.load(open(R / "phase4/diversity_act_kl10.json"))["results"]
    med = lambda rows: float(np.median([r["spread_k_mm"] for r in rows]))  # noqa: E731
    bars_ = [("KL 10\nz ~ N(0,1)", med(d10["z1"]), BAD), ("KL 10\nz × 3", med(d10["z3"]), BAD),
             ("KL 1\nz ~ N(0,1)", med(d1["z1"]), BAD), ("KL 1\nz × 3", med(d1["z3"]), BAD),
             ("KL 1, z + smooth\nnoise 0.3", med(d1["z1n0.3"]), ACCENT),
             ("KL 1, z + smooth\nnoise 0.6 (chosen)", med(d1["z1n0.6"]), GOOD)]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    bars = ax.bar([b[0] for b in bars_], [b[1] for b in bars_], color=[b[2] for b in bars_], width=0.6)
    label_bars(ax, bars, "{:.1f}", 0.3)
    ax.axhline(15, color=INK, ls="--", lw=1.2)
    ax.text(-0.35, 15.6, "15 mm target", fontsize=11, color=INK)
    ax.set_ylabel("Spread of 32 candidate end-points (mm)")
    ax.tick_params(axis="x", labelsize=11)
    ax.set_title("Candidate diversity: the ACT latent collapses; correlated noise restores spread")
    fig.text(0.99, 0.01, "Preliminary: early checkpoints (KL 10 step 1000, KL 1 step 2000)", ha="right",
             fontsize=10, color=MUTED)
    save(fig, "chart_candidate_diversity_PRELIMINARY.png")


def diagram_loop():
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.axis("off")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    steps = [("OBSERVE", "camera + joints\n→ 28-number state"), ("PROPOSE", "ACT: 32 candidate\naction chunks"),
             ("PREDICT", "world model:\nnext state, P(grasp),\nP(drop/collision)"),
             ("SCORE & PICK", "progress to own-\ncolour bin + P(grasp)\n− risk"),
             ("EXECUTE", "first 8 steps\n(0.4 s), then replan")]
    xs = np.linspace(1.25, 10.75, 5)
    for i, ((t, s), x) in enumerate(zip(steps, xs)):
        col = ACCENT if t == "PREDICT" else PRIMARY
        ax.add_patch(FancyBboxPatch((x - 1.08, 2.0), 2.16, 2.2, boxstyle="round,pad=0.05,rounding_size=0.15",
                                    fc="white", ec=col, lw=2.2))
        ax.text(x, 3.75, t, ha="center", va="center", fontsize=14, weight="bold", color=col)
        ax.text(x, 2.85, s, ha="center", va="center", fontsize=11, color=INK)
        if i < 4:
            ax.add_patch(FancyArrowPatch((x + 1.13, 3.1), (xs[i + 1] - 1.13, 3.1), arrowstyle="-|>",
                                         mutation_scale=18, color=MUTED, lw=1.8))
    ax.add_patch(FancyArrowPatch((xs[-1], 1.9), (xs[0], 1.9), connectionstyle="arc3,rad=-0.12",
                                 arrowstyle="-|>", mutation_scale=18, color=MUTED, lw=1.8))
    ax.text(6, 0.25, "every ~0.5 s; bin colours re-read from the image every cycle", ha="center", fontsize=12,
            color=MUTED)
    ax.text(xs[2], 4.65, "Ablation: skip this, execute ACT's own z = 0 output", ha="center", fontsize=11,
            color=ACCENT, style="italic")
    save(fig, "diagram_control_loop.png")


# ---------------------------------------------------------------- headline numbers
HEADLINES = [
    ("Simulation", "SO-101 arm (official MJCF), 3 cubes, 3 bins", "assets/so101/SOURCE.md"),
    ("Simulation", "6 randomisation modes × 4 difficulty levels", "configs/randomisation.yaml"),
    ("Simulation", "Joint tracking error ≤ 0.018 rad RMS", "results/phase1/sine_tracking.png"),
    ("Expert", "95.0% full-sort success on clean scenes (98.3% of cubes)", "results/phase2/report.md"),
    ("Expert", "Grasp success 100 / 98 / 86 / 98% (easy / cluster / bin edge / occluded)", "results/phase2/report.md"),
    ("Expert", "Bin order read from scene colours: 210/210 correct", "results/phase2/bin_order_log.csv"),
    ("Expert", "Episode length median 440 steps (22 s); step cap 1050", "results/phase2/report.md"),
    ("Data", "ACT set: 150 episodes, 70.7k frames, 2.9% failed grasps", "results/datasets/balance.md"),
    ("Data", "World-model set: 150 episodes, 97.5k frames, 31.7% failed grasps", "results/datasets/balance.md"),
    ("Data", "WM set: 118 drops, 1,391 collision steps, 3,432 near-collision steps", "results/datasets/balance.md"),
    ("Perception", "Visible cubes: 100% detected, 100% colour-correct, 0.9 mm median error", "results/phase3/report_baseline.md"),
    ("Perception", "Bins: 1.1 mm median error; bin order correct in 100% of frames", "results/phase3/report_baseline.md"),
    ("Perception", "Held-cube flag: 96.8% recall, 98.9% precision", "results/phase3/report_baseline.md"),
    ("Perception", "Cube touching same-colour bin: 0% merged (300 stress scenes)", "results/phase3/report_baseline.md"),
    ("Perception", "Extreme lighting: 97.2% of cubes within 10 mm without normalisation", "results/phase3/lighting_stress.md"),
    ("Proposer*", "ACT: 51.6M params; trains at 1.7 GiB VRAM, ~150 ms/step (batch 32)", "logs/train_act_kl1_full.log"),
    ("Proposer*", "Latent z collapses (spread < 2 mm at any KL weight)", "results/phase4/diversity_act_*.json"),
    ("Proposer*", "Correlated action noise: 21.7 mm candidate spread (target 15 mm)", "results/phase4/diversity_act_kl1.json"),
]


def headline_outputs():
    md = ["# PRISM — headline numbers for slides", "",
          "*Proposer rows are preliminary: ACT training is paused at step 13k/20k (GPU driver crash).", "",
          "| Area | Result | Source |", "|---|---|---|"]
    md += [f"| {a} | {r} | `{s}` |" for a, r, s in HEADLINES]
    (OUT / "key_numbers.md").write_text("\n".join(md) + "\n")
    with open(OUT / "key_numbers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["area", "result", "source"])
        w.writerows(HEADLINES)
    fig, ax = plt.subplots(figsize=(12, 7.4))
    ax.axis("off")
    tab = ax.table(cellText=[[a, r] for a, r, _ in HEADLINES], colLabels=["Area", "Result"], loc="center",
                   cellLoc="left", colWidths=[0.14, 0.86])
    tab.auto_set_font_size(False)
    tab.set_fontsize(11.5)
    tab.scale(1, 1.55)
    for (i, j), c in tab.get_celld().items():
        c.set_edgecolor(GRID)
        if i == 0:
            c.set_facecolor(PRIMARY)
            c.get_text().set_color("white")
            c.get_text().set_weight("bold")
        elif i % 2 == 0:
            c.set_facecolor("#F5F7FA")
    ax.set_title("PRISM — results so far (* = preliminary)", fontsize=16, color=INK, pad=6)
    save(fig, "table_headline_numbers.png")
    print("   key_numbers.md / key_numbers.csv")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("figures:")
    copy_figures()
    print("charts:")
    chart_expert()
    chart_dataset_balance()
    chart_perception()
    chart_perception_fixes()
    chart_lighting()
    chart_diversity()
    diagram_loop()
    print("numbers:")
    headline_outputs()
    print(f"-> {OUT}/")
