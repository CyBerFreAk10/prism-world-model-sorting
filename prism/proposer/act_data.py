"""Training data for ACT from the RAW HDF5 episodes (no video codec in the loop).

Sample = (overhead image at t, state at t = 5 joints + gripper, actions t..t+chunk-1).
Chunks running past the episode end are padded and masked (`action_is_pad`), as in LeRobot.
Steps labelled as injected mistakes are also masked, so ACT learns the recoveries but
is never trained to reproduce the mistake itself.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

# ImageNet statistics: the ResNet18 backbone was pretrained with them, so we normalise the
# same way (rather than with dataset statistics) to keep its features meaningful.
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def episode_files(root, split):
    sp = json.load(open(Path(root) / "splits.json"))
    return [Path(root) / f"ep_{i:04d}.h5" for i in sp[split]]


def compute_stats(files) -> dict:
    """Mean/std of state and action over the given episodes (for normalisation)."""
    S, A = [], []
    for p in files:
        with h5py.File(p) as f:
            S.append(np.concatenate([f["obs/joint_pos"][()], f["obs/gripper"][()][:, None]], 1))
            A.append(f["action"][()])
    S, A = np.concatenate(S), np.concatenate(A)
    return {"state_mean": S.mean(0).tolist(), "state_std": (S.std(0) + 1e-3).tolist(),
            "action_mean": A.mean(0).tolist(), "action_std": (A.std(0) + 1e-3).tolist()}


class ACTEpisodeDataset(Dataset):
    def __init__(self, files, chunk: int, stats: dict, mask_mistakes: bool = True):
        self.files = [str(f) for f in files]
        self.chunk = chunk
        self.mask_mistakes = mask_mistakes
        self.s_mean, self.s_std = np.array(stats["state_mean"], np.float32), np.array(stats["state_std"], np.float32)
        self.a_mean, self.a_std = np.array(stats["action_mean"], np.float32), np.array(stats["action_std"], np.float32)
        self.index, self.meta = [], []
        for fi, p in enumerate(self.files):
            with h5py.File(p) as f:
                mistake = f["labels/mistake"][()]
                state = np.concatenate([f["obs/joint_pos"][()], f["obs/gripper"][()][:, None]], 1).astype(np.float32)
                actions = f["action"][()].astype(np.float32)
            self.meta.append((state, actions, mistake))
            for t in range(len(actions)):
                if mask_mistakes and mistake[t]:
                    continue          # never start a chunk inside a mistake
                self.index.append((fi, t))
        self._h5 = {}

    def __len__(self):
        return len(self.index)

    def _img(self, fi, t):
        if fi not in self._h5:           # opened lazily, per DataLoader worker
            self._h5[fi] = h5py.File(self.files[fi], "r")
        return self._h5[fi]["obs/image"][t]

    def __getitem__(self, i):
        fi, t = self.index[i]
        state, actions, mistake = self.meta[fi]
        T = len(actions)
        idx = np.arange(t, t + self.chunk)
        pad = idx >= T
        idx = np.minimum(idx, T - 1)
        a = actions[idx]
        if self.mask_mistakes:
            pad = pad | (mistake[idx] > 0)
        img = torch.from_numpy(self._img(fi, t)).permute(2, 0, 1)          # uint8 CHW
        return {
            "image": img,
            "state": torch.from_numpy((state[t] - self.s_mean) / self.s_std),
            "action": torch.from_numpy((a - self.a_mean) / self.a_std),
            "action_is_pad": torch.from_numpy(pad),
        }


def to_float_image(img_u8: torch.Tensor) -> torch.Tensor:
    """uint8 (B,3,H,W) -> ImageNet-normalised float."""
    x = img_u8.float() / 255.0
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


def augment(img_u8: torch.Tensor, cfg: dict, gen: torch.Generator) -> torch.Tensor:
    """Mild colour jitter + small random shift, per sample, on GPU. Returns uint8."""
    import torchvision.transforms.v2.functional as TF
    B = img_u8.shape[0]
    dev = img_u8.device
    x = img_u8.float() / 255.0
    u = lambda r: (torch.rand(B, generator=gen, device="cpu") * 2 - 1) * r     # noqa: E731
    br, ct, sa, hu = 1 + u(cfg["brightness"]), 1 + u(cfg["contrast"]), 1 + u(cfg["saturation"]), u(cfg["hue"])
    out = []
    s = cfg["shift_px"]
    padded = torch.nn.functional.pad(x, (s, s, s, s), mode="replicate")
    H, W = x.shape[2:]
    for b in range(B):
        y = TF.adjust_brightness(x[b], float(br[b]))
        y = TF.adjust_contrast(y, float(ct[b]))
        y = TF.adjust_saturation(y, float(sa[b]))
        y = TF.adjust_hue(y, float(hu[b]))
        dy, dx = (torch.randint(0, 2 * s + 1, (2,), generator=gen)).tolist()
        p = torch.nn.functional.pad(y.unsqueeze(0), (s, s, s, s), mode="replicate")[0]
        out.append(p[:, dy:dy + H, dx:dx + W])
    del padded
    return (torch.stack(out).clamp(0, 1) * 255).to(torch.uint8).to(dev)
