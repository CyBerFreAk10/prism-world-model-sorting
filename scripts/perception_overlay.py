"""Overlay figure: perception estimates vs ground truth on representative frames.

    python scripts/perception_overlay.py   -> results/phase3/overlay_examples.png
White ring = GT cube centre; coloured cross = estimate (circle if 'held', x if hidden/last-seen);
square = estimated bin; title shows the flags.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import h5py  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from prism.perception.state import Perception  # noqa: E402

COLOURS = ["red", "green", "blue"]
RGB = {"red": (255, 40, 40), "green": (40, 220, 40), "blue": (60, 120, 255)}


def main():
    d = pd.read_csv("results/phase3/frames_baseline.csv")
    picks = [("standard / visible", (d["mode"] == "standard") & (d.cat == "visible") & (d.t > 50)),
             ("lighting / visible", (d["mode"] == "lighting") & (d.cat == "visible")),
             ("texture / visible", (d["mode"] == "texture") & (d.cat == "visible")),
             ("combined / visible", (d["mode"] == "combined") & (d.cat == "visible")),
             ("held in gripper", (d.cat == "held") & d.p_held),
             ("partly occluded", (d.cat == "partial") & (d.vis < 0.3)),
             ("hidden -> last seen", (d.cat == "hidden") & ~d.is_target),
             ("cube at same-colour bin", d.near_edge & d.edge_same_colour & (d.cat == "visible"))]
    ecfg = yaml.safe_load(open("configs/env.yaml"))
    pcfg = yaml.safe_load(open("configs/perception.yaml"))
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6))
    for (title, sel), ax in zip(picks, axes.flat):
        r = d[sel].sample(1, random_state=3).iloc[0]
        P = Perception(ecfg, pcfg)
        with h5py.File(f"data/{r.ds}/{r.ep}") as f:
            P.set_calibration(json.loads(f.attrs["scene"])["base_offset"])
            for t in range(r.t + 1):
                st = P.update(f["obs/image"][t], f["obs/joint_pos"][t], f["obs/gripper"][t])
            img = f["obs/image"][r.t].copy()
            gt = f["gt/cube_pos"][r.t]
        big = cv2.resize(img, (448, 448), interpolation=cv2.INTER_NEAREST)
        for k, c in enumerate(COLOURS):
            g = P.cam.project(gt[k])[0] * 2
            cv2.circle(big, tuple(g.astype(int)), 9, (255, 255, 255), 2)
            s = st.cubes[c]
            if not np.any(np.isnan(s.pos)):
                e = (P.cam.project(s.pos)[0] * 2).astype(int)
                if s.held:
                    cv2.circle(big, tuple(e), 6, RGB[c], 2)
                elif s.visible:
                    cv2.drawMarker(big, tuple(e), RGB[c], cv2.MARKER_CROSS, 14, 2)
                else:
                    cv2.drawMarker(big, tuple(e), RGB[c], cv2.MARKER_TILTED_CROSS, 14, 2)
            b = st.bins[c]
            if not np.any(np.isnan(b.xy)):
                bc = (P.cam.project(np.array([*b.xy, 0.0205]))[0] * 2).astype(int)
                cv2.rectangle(big, tuple(bc - 36), tuple(bc + 36), RGB[c], 1)
        c = r.colour
        s = st.cubes[c]
        ax.imshow(big)
        ax.set_title(f"{title}\n{r.ep} t={r.t} {c}: vis={s.visible} held={s.held} age={s.age:.1f}s "
                     f"err={r.err_mm:.1f}mm (GT vis {r.vis:.2f})", fontsize=8)
        ax.axis("off")
    fig.suptitle("Perception vs ground truth (white ring = GT; + = seen, o = held, x = hidden/last-seen; "
                 "square = bin estimate)", fontsize=11)
    fig.tight_layout()
    fig.savefig("results/phase3/overlay_examples.png", dpi=90)
    print("saved results/phase3/overlay_examples.png")


if __name__ == "__main__":
    main()
