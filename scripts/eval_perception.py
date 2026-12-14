"""Phase 3: evaluate perception against ground truth on RAW HDF5 renders.

    python scripts/eval_perception.py --calibrate          # fit plane heights / held offset on TRAIN
    python scripts/eval_perception.py                       # evaluate on val+test of both datasets
    python scripts/eval_perception.py --normalise grayworld --tag grayworld   # lighting variant

Ground-truth visibility per cube-frame is measured by re-rendering a segmentation
image from the stored state (joint angles + cube poses), so 'hidden under the arm'
is known exactly. Categories per cube-frame:
  visible : >= 50% of the cube's footprint visible, not held
  partial : 5-50% visible, not held
  hidden  : < 5% visible, not held
  held    : in the gripper and off the table (GT)
"""
import argparse
import csv
import json
import multiprocessing as mp
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

COLOURS = ["red", "green", "blue"]
MODES = ["standard", "layout", "lighting", "texture", "base", "combined"]
DIFFS = ["easy", "cluster", "bin_edge", "occluded"]


def load_cfgs(normalise=None):
    ecfg = yaml.safe_load(open("configs/env.yaml"))
    pcfg = yaml.safe_load(open("configs/perception.yaml"))
    if normalise is not None:
        pcfg["seg"]["normalise"] = normalise
    return ecfg, pcfg


def gt_visibility(env, scene, jp, g, cube_pos, cube_quat):
    import mujoco
    d = env.data
    d.qpos[env.arm_qadr] = jp
    d.qpos[env.grip_qadr] = g
    for k, c in enumerate(COLOURS):
        a = env.cube_qadr[c]
        d.qpos[a:a + 3] = cube_pos[k]
        d.qpos[a + 3:a + 7] = cube_quat[k]
    mujoco.mj_forward(env.model, d)
    return env.visible_fractions()


def episode_worker(args):
    path, normalise, stride, calibrate = args
    from prism.env import SortingEnv
    from prism.env.randomisation import SceneConfig
    from prism.perception.state import Perception
    ecfg, pcfg = load_cfgs(normalise)
    P = Perception(ecfg, pcfg)
    env = SortingEnv(render_images=False) if not calibrate else None
    rows, calib = [], defaultdict(list)
    with h5py.File(path) as f:
        scene = json.loads(f.attrs["scene"])
        P.set_calibration(scene["base_offset"])
        if env is not None:
            env.apply_scene(SceneConfig(**scene))
        img, jp, g = f["obs/image"], f["obs/joint_pos"][()], f["obs/gripper"][()]
        cp, cq, held = f["gt/cube_pos"][()], f["gt/cube_quat"][()], f["gt/held"][()]
        bxy = f["gt/bin_xy"][()]
        phase, target = f["labels/phase"][()], f["labels/target"][()]
        for t in range(len(jp)):
            st = P.update(img[t], jp[t], g[t])
            if t % stride:
                continue
            if calibrate:
                tcp, R = P.tcp_pose(jp[t], g[t])
                for k, c in enumerate(COLOURS):
                    dbg = P.debug[c]
                    if dbg["cube_uv"] is not None and not held[t, k] and cp[t, k, 2] < 0.02:
                        calib["cube"].append([*dbg["cube_uv"], *cp[t, k]])
                    if dbg["bin_uv"] is not None and dbg["bin_score"] > 0.5:
                        calib["bin"].append([*dbg["bin_uv"], *bxy[k]])
                    if held[t, k]:
                        calib["held"].append(R.T @ (cp[t, k] - tcp))
                continue
            vis = gt_visibility(env, scene, jp[t], g[t], cp[t], cq[t])
            edge_c, edge_b = scene["tags"].get("edge_cube"), scene["tags"].get("edge_bin")
            for k, c in enumerate(COLOURS):
                s = st.cubes[c]
                gt = cp[t, k]
                cat = ("held" if held[t, k] else "visible" if vis[c] >= 0.5 else
                       "partial" if vis[c] >= 0.05 else "hidden")
                located = s.visible or s.held
                err = float(np.linalg.norm(s.pos[:2] - gt[:2]) * 1000) if not np.any(np.isnan(s.pos)) else np.nan
                err3 = float(np.linalg.norm(s.pos - gt) * 1000) if not np.any(np.isnan(s.pos)) else np.nan
                colour_ok = (int(np.argmin([np.linalg.norm(s.pos[:2] - cp[t, j, :2]) for j in range(3)])) == k
                             if s.visible and not s.held and not np.any(np.isnan(s.pos)) else None)
                near_edge = False
                if edge_c == c:
                    bc = bxy[COLOURS.index(edge_b)]
                    half = 0.038
                    out = np.maximum(np.abs(gt[:2] - bc) - half, 0)
                    # distance from the cube's face (centre - half size) to the outer wall < 2 cm
                    near_edge = bool(np.linalg.norm(out) - 0.015 < 0.02 and gt[2] < 0.02)
                rows.append(dict(ep=Path(path).name, ds=Path(path).parent.name, t=t, phase=int(phase[t]),
                                 is_target=bool(target[t] == k), gt_z=float(gt[2]), mode=scene["mode"],
                                 difficulty=scene["difficulty"], colour=c, cat=cat, vis=vis[c],
                                 p_visible=s.visible, p_held=s.held, located=located, err_mm=err, err3_mm=err3,
                                 colour_ok=colour_ok, age=s.age, near_edge=near_edge,
                                 edge_same_colour=bool(edge_c == c and edge_b == c),
                                 bin_err_mm=float(np.linalg.norm(st.bins[c].xy - bxy[k]) * 1000)
                                 if not np.any(np.isnan(st.bins[c].xy)) else np.nan,
                                 bin_visible=st.bins[c].visible,
                                 bin_order_ok=_order(st, bxy)))
    return rows if not calibrate else dict(calib)


def _order(st, bxy):
    est = [c for c in sorted(COLOURS, key=lambda c: -np.nan_to_num(st.bins[c].xy[1], nan=-9))]
    gt = [COLOURS[k] for k in np.argsort(-bxy[:, 1])]
    return est == gt


def edge_stress_worker(args):
    """Static scenes: a cube touching / within 2 cm of its SAME-coloured bin, any yaw."""
    seed, normalise, mode = args
    from prism.env import SortingEnv
    from prism.perception.state import Perception
    ecfg, pcfg = load_cfgs(normalise)
    env = SortingEnv()
    P = Perception(ecfg, pcfg)
    rng = np.random.default_rng([seed, 99])
    obs = env.reset(seed, {"mode": mode, "difficulty": "easy"})
    c = COLOURS[int(rng.integers(3))]
    b = np.asarray(env.scene.bin_xy[c])
    n = -b / np.linalg.norm(b)
    axis = int(np.argmax(np.abs(n)))
    nn = np.zeros(2)
    nn[axis] = np.sign(n[axis])
    gap = float(rng.choice([0.0, rng.uniform(0, 0.02)]))       # half the cases exactly touching
    yaw = float(rng.uniform(-np.pi / 4, np.pi / 4))
    # Place so the closest cube corner/face is `gap` from the outer wall.
    reach = 0.015 * (abs(np.cos(yaw)) + abs(np.sin(yaw)))
    xy = b + nn * (0.038 + reach + gap) + np.array([-nn[1], nn[0]]) * rng.uniform(-0.02, 0.02)
    env.scene.cube_xy[c], env.scene.cube_yaw[c] = xy.tolist(), yaw
    env.apply_scene(env.scene)
    obs = env._obs()
    P.set_calibration(env.scene.base_offset)
    st = P.update(obs["image"], obs["joint_pos"], obs["gripper"])
    gt = env.ground_truth().cube_pos[c]
    s = st.cubes[c]
    err = float(np.linalg.norm(s.pos[:2] - gt[:2]) * 1000) if s.visible else np.nan
    berr = float(np.linalg.norm(st.bins[c].xy - b) * 1000)
    return dict(seed=seed, mode=mode, colour=c, gap_mm=gap * 1000, yaw_deg=np.degrees(yaw), detected=s.visible,
                err_mm=err, bin_err_mm=berr)


def summarise(rows, key, vals):
    out = []
    for v in vals + ["ALL"]:
        R = [r for r in rows if v == "ALL" or r[key] == v]
        if not R:
            continue
        vis = [r for r in R if r["cat"] == "visible"]
        par = [r for r in R if r["cat"] == "partial"]
        hid = [r for r in R if r["cat"] == "hidden"]
        hel = [r for r in R if r["cat"] == "held"]
        p_held = [r for r in R if r["p_held"]]
        cols = [r["colour_ok"] for r in R if r["colour_ok"] is not None]
        e = np.array([r["err_mm"] for r in vis if r["located"]])
        be = np.array([r["bin_err_mm"] for r in R if not np.isnan(r["bin_err_mm"])])
        frames = {(r["ep"], r["t"]): r["bin_order_ok"] for r in R}
        out.append({
            key: v, "cube_frames": len(R),
            "vis_detect_%": 100 * np.mean([r["located"] for r in vis]) if vis else np.nan,
            "vis_err_med_mm": np.median(e) if len(e) else np.nan,
            "vis_err_p95_mm": np.percentile(e, 95) if len(e) else np.nan,
            "colour_acc_%": 100 * np.mean(cols) if cols else np.nan,
            "partial_detect_%": 100 * np.mean([r["p_visible"] or r["p_held"] for r in par]) if par else np.nan,
            "partial_err_med_mm": np.nanmedian([r["err_mm"] for r in par]) if par else np.nan,
            "hidden_flagged_%": 100 * np.mean([not r["p_visible"] for r in hid]) if hid else np.nan,
            "hidden_lastseen_err_med_mm": np.nanmedian([r["err_mm"] for r in hid]) if hid else np.nan,
            "held_recall_%": 100 * np.mean([r["p_held"] for r in hel]) if hel else np.nan,
            "held_precision_%": 100 * np.mean([r["cat"] == "held" for r in p_held]) if p_held else np.nan,
            "held_err3_med_mm": np.nanmedian([r["err3_mm"] for r in hel if r["p_held"]]) if hel else np.nan,
            "bin_err_med_mm": np.median(be) if len(be) else np.nan,
            "bin_err_p95_mm": np.percentile(be, 95) if len(be) else np.nan,
            "bin_order_ok_%": 100 * np.mean(list(frames.values())),
            "n_visible": len(vis), "n_partial": len(par), "n_hidden": len(hid), "n_held": len(hel),
        })
    return out


def md_table(rows, cols):
    f = lambda x: "-" if isinstance(x, float) and np.isnan(x) else (f"{x:.1f}" if isinstance(x, float) else str(x))
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        s += "| " + " | ".join(f(r[c]) for c in cols) + " |\n"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--normalise", default=None)
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--datasets", nargs="+", default=["data/expert", "data/wm_expert"])
    ap.add_argument("--edge-n", type=int, default=300)
    args = ap.parse_args()
    out = Path("results/phase3")
    out.mkdir(parents=True, exist_ok=True)
    pool = mp.get_context("spawn").Pool(args.workers)

    if args.calibrate:
        sp = json.load(open("data/expert/splits.json"))
        files = [f"data/expert/ep_{i:04d}.h5" for i in sp["train"][:40]]
        res = pool.map(episode_worker, [(p, args.normalise, 3, True) for p in files])
        from prism.perception.camera import Camera
        ecfg, _ = load_cfgs()
        cam = Camera.from_config(ecfg["camera"])
        cube = np.concatenate([r["cube"] for r in res if "cube" in r])
        binr = np.concatenate([r["bin"] for r in res if "bin" in r])
        held = np.concatenate([r["held"] for r in res if "held" in r])

        def fit(data):
            zs = np.arange(-0.01, 0.04, 0.0005)
            med = [np.median(np.linalg.norm(cam.unproject_to_plane(data[:, :2], z)[:, :2] - data[:, 2:4], axis=1))
                   for z in zs]
            return float(zs[int(np.argmin(med))]), float(min(med))
        zc, ec = fit(cube)
        zb, eb = fit(binr)
        off = np.median(held, 0)
        cal = {"cube_plane_z": round(zc, 4), "cube_train_median_err_mm": ec * 1000, "n_cube": len(cube),
               "bin_plane_z": round(zb, 4), "bin_train_median_err_mm": eb * 1000, "n_bin": len(binr),
               "held_offset_site": np.round(off, 4).tolist(), "n_held": len(held)}
        json.dump(cal, open(out / "calibration.json", "w"), indent=1)
        print(json.dumps(cal, indent=1))
        return

    files = []
    for ds in args.datasets:
        sp = json.load(open(Path(ds) / "splits.json"))
        files += [str(Path(ds) / f"ep_{i:04d}.h5") for i in sp["val"] + sp["test"]]
    rows = [r for rr in pool.map(episode_worker, [(p, args.normalise, args.stride, False) for p in files])
            for r in rr]
    edge_jobs = [(200000 + i, args.normalise, MODES[i % 6]) for i in range(args.edge_n)]
    edge = pool.map(edge_stress_worker, edge_jobs)
    pool.close()

    tag = args.tag
    with open(out / f"frames_{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    cols = ["cube_frames", "vis_detect_%", "vis_err_med_mm", "vis_err_p95_mm", "colour_acc_%", "partial_detect_%",
            "partial_err_med_mm",
            "hidden_flagged_%", "hidden_lastseen_err_med_mm", "held_recall_%", "held_precision_%",
            "held_err3_med_mm", "bin_err_med_mm", "bin_err_p95_mm", "bin_order_ok_%"]
    by_mode = summarise(rows, "mode", MODES)
    by_diff = summarise(rows, "difficulty", DIFFS)
    for name, tab, key in (("mode", by_mode, "mode"), ("difficulty", by_diff, "difficulty")):
        with open(out / f"by_{name}_{tag}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(tab[0].keys()))
            w.writeheader()
            w.writerows(tab)
    ne = [r for r in rows if r["near_edge"] and r["cat"] in ("visible", "partial")]
    ne_same = [r for r in ne if r["edge_same_colour"]]
    edge_tab = []
    for name, R in (("bin_edge episodes, edge cube near ANY bin", ne),
                    ("bin_edge episodes, edge cube near SAME-colour bin", ne_same)):
        e = np.array([r["err_mm"] for r in R if r["p_visible"]])
        edge_tab.append(dict(case=name, n=len(R), detect=100 * np.mean([r["p_visible"] for r in R]) if R else np.nan,
                             med=np.median(e) if len(e) else np.nan, p95=np.percentile(e, 95) if len(e) else np.nan,
                             gt10=100 * np.mean(e > 10) if len(e) else np.nan))
    for gname, sel in (("stress: same-colour, touching (gap 0)", lambda r: r["gap_mm"] == 0),
                       ("stress: same-colour, gap 0-20 mm", lambda r: r["gap_mm"] > 0)):
        R = [r for r in edge if sel(r)]
        e = np.array([r["err_mm"] for r in R if r["detected"]])
        edge_tab.append(dict(case=gname, n=len(R), detect=100 * np.mean([r["detected"] for r in R]),
                             med=np.median(e), p95=np.percentile(e, 95), gt10=100 * np.mean(e > 10)))
    with open(out / f"edge_stress_{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(edge[0].keys()))
        w.writeheader()
        w.writerows(edge)

    md = [f"# Perception evaluation ({tag}, normalise={load_cfgs(args.normalise)[1]['seg']['normalise']})",
          f"Raw HDF5 renders, val+test splits of {args.datasets}, every {args.stride}nd frame; "
          f"{len(set(r['ep'] for r in rows))} episodes, {len(rows)} cube-frames.", "",
          "## By mode", md_table(by_mode, ["mode"] + cols), "## By difficulty", md_table(by_diff, ["difficulty"] + cols),
          "## bin_edge (cube near a bin wall)",
          md_table(edge_tab, ["case", "n", "detect", "med", "p95", "gt10"]),
          "(detect = % detected; med/p95 = xy error mm; gt10 = % of detections off by > 10 mm, i.e. merged/biased)"]
    (out / f"report_{tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
