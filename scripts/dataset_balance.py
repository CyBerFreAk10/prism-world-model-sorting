"""Outcome balance per dataset (grasp success/failure, drops, collisions, ...).

    python scripts/dataset_balance.py  -> results/datasets/balance.md (+ .csv)
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

DATASETS = {"ACT set (data/expert)": "data/expert", "World-model set (data/wm_expert)": "data/wm_expert"}


def stats(root):
    idx = [e for e in json.load(open(Path(root) / "index.json")) if "error" not in e]
    splits = json.load(open(Path(root) / "splits.json"))
    split_of = {i: k for k in ("train", "val", "test") for i in splits[k]}
    rows = []
    for split in ("train", "val", "test", "all"):
        E = [e for e in idx if split == "all" or split_of[e["index"]] == split]
        segs = [s for e in E for s in e["segments"]]
        g = [s for s in segs if "grasp_success" in s]
        near = coll = frames = 0
        for e in E:
            with h5py.File(Path(root) / e["file"]) as f:
                lab = f["labels"]
                frames += len(lab["phase"])
                coll += int(lab["collision"][()].sum())
                near += int(lab["near_collision"][()].sum()) if "near_collision" in lab else 0
        mk = Counter(s["mistake"] for s in segs if s["mistake"] != "none")
        rows.append({
            "split": split, "episodes": len(E), "frames": frames,
            "grasp_attempts": len(g), "grasp_success": sum(s["grasp_success"] for s in g),
            "grasp_fail": sum(not s["grasp_success"] for s in g),
            "grasp_fail_%": 100 * np.mean([not s["grasp_success"] for s in g]),
            "drops": sum(e["n_drops"] for e in E),
            "early_release": mk["early_release"], "slip": mk["slip"], "low_transit": mk["low_transit"],
            "collision_steps": coll, "near_collision_steps": near if near else "n/a (v1 labels)",
            "bin_edge_eps": sum(e["difficulty"] == "bin_edge" for e in E),
            "episode_success_%": 100 * np.mean([e["success"] for e in E]),
        })
    return rows


def main():
    out = Path("results/datasets")
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Dataset outcome balance", ""]
    allrows = []
    for name, root in DATASETS.items():
        rows = stats(root)
        cols = list(rows[0].keys())
        md += [f"## {name}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in rows:
            md.append("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in r.values()) + " |")
            allrows.append({"dataset": root, **r})
        md.append("")
    (out / "balance.md").write_text("\n".join(md) + "\n")
    with open(out / "balance.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0].keys()))
        w.writeheader()
        w.writerows(allrows)
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
