"""Convert the HDF5 expert dataset to a LeRobotDataset (v3) for ACT training.

    python scripts/convert_to_lerobot.py --split train      # -> data/lerobot/prism_sort_train
    python scripts/convert_to_lerobot.py --split all --limit 3 --root data/lerobot_test

Features:
  observation.images.overhead  video (224x224x3)
  observation.state            float32[6]  5 arm joints + gripper (rad)
  action                       float32[6]  joint-position targets (rad)
  plus per-frame labels kept for analysis: phase, target, mistake (int64)
Ground-truth poses are deliberately NOT exported: the proposer must learn from
observations only.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from prism.data.hdf5_io import read_episode  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TASK = "Sort the red, green and blue cubes into the bins of matching colour."


def features(h, w):
    return {
        "observation.images.overhead": {"dtype": "video", "shape": (h, w, 3),
                                        "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (6,), "names": JOINTS},
        "action": {"dtype": "float32", "shape": (6,), "names": JOINTS},
        "label.phase": {"dtype": "int64", "shape": (1,), "names": None},
        "label.target": {"dtype": "int64", "shape": (1,), "names": None},
        "label.mistake": {"dtype": "int64", "shape": (1,), "names": None},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/expert")
    ap.add_argument("--split", default="train", choices=["train", "val", "test", "all"])
    ap.add_argument("--root", default="data/lerobot")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    src = Path(args.src)
    splits = json.load(open(src / "splits.json"))
    ids = sorted(splits["train"] + splits["val"] + splits["test"]) if args.split == "all" else splits[args.split]
    ids = ids[: args.limit] if args.limit else ids
    repo_id = f"prism/prism_sort_{args.split}"
    root = Path(args.root) / f"prism_sort_{args.split}"
    if root.exists():
        shutil.rmtree(root)

    first = read_episode(src / f"ep_{ids[0]:04d}.h5")
    h, w = first["obs/image"].shape[1:3]
    ds = LeRobotDataset.create(repo_id=repo_id, fps=args.fps, features=features(h, w), root=root,
                               robot_type="so101_sim", use_videos=True)
    n_frames = 0
    for k, i in enumerate(ids):
        ep = first if k == 0 else read_episode(src / f"ep_{i:04d}.h5")
        state = np.concatenate([ep["obs/joint_pos"], ep["obs/gripper"][:, None]], 1).astype(np.float32)
        for t in range(len(ep["action"])):
            ds.add_frame({
                "observation.images.overhead": ep["obs/image"][t],
                "observation.state": state[t],
                "action": ep["action"][t].astype(np.float32),
                "label.phase": np.array([ep["labels/phase"][t]], np.int64),
                "label.target": np.array([ep["labels/target"][t]], np.int64),
                "label.mistake": np.array([ep["labels/mistake"][t]], np.int64),
                "task": TASK,
            })
        ds.save_episode()
        n_frames += len(ep["action"])
        print(f"[{k+1}/{len(ids)}] ep_{i:04d}: {len(ep['action'])} frames", flush=True)
    ds.finalize()
    # Map LeRobot episode_index -> source HDF5 file, so results can be traced back.
    json.dump({"lerobot_episode_index_to_hdf5": {k: f"ep_{i:04d}.h5" for k, i in enumerate(ids)}},
              open(root / "prism_source_map.json", "w"), indent=1)
    print(f"wrote {len(ids)} episodes / {n_frames} frames to {root}")


if __name__ == "__main__":
    main()
