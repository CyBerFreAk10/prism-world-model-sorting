"""Pinhole model of the fixed overhead camera (the sim equivalent of a calibrated camera).

Intrinsics/extrinsics come from the MuJoCo camera definition, exactly as a real
camera would be calibrated once. Pixel convention: (u, v) = (column, row), origin
top-left, pixel centres at integer + 0.5.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    pos: np.ndarray      # (3,) world position
    R: np.ndarray        # (3,3) columns = camera x, y, z axes in world (MuJoCo: looks along -z)
    f: float             # focal length in pixels
    width: int
    height: int

    @classmethod
    def from_config(cls, cam_cfg: dict) -> "Camera":
        # Rebuild exactly what scene.py writes: xyaxes = (0,-1,0), (1,0,0)  -> straight down.
        x = np.array([0.0, -1.0, 0.0])
        y = np.array([1.0, 0.0, 0.0])
        R = np.stack([x, y, np.cross(x, y)], 1)
        f = 0.5 * cam_cfg["height"] / np.tan(np.radians(cam_cfg["fovy"]) / 2)
        return cls(np.asarray(cam_cfg["pos"], float), R, f, cam_cfg["width"], cam_cfg["height"])

    def project(self, p_world) -> np.ndarray:
        """(N,3) world points -> (N,2) pixel (u, v)."""
        p = np.atleast_2d(p_world) - self.pos
        pc = p @ self.R                     # camera-frame coordinates
        depth = -pc[:, 2]
        u = self.width / 2 + self.f * pc[:, 0] / depth
        v = self.height / 2 - self.f * pc[:, 1] / depth
        return np.stack([u, v], 1)

    def unproject_to_plane(self, uv, z: float) -> np.ndarray:
        """(N,2) pixels -> (N,3) world points on the horizontal plane at height z."""
        uv = np.atleast_2d(uv).astype(float)
        dc = np.stack([(uv[:, 0] - self.width / 2) / self.f,
                       -(uv[:, 1] - self.height / 2) / self.f,
                       -np.ones(len(uv))], 1)           # ray directions in camera frame
        dw = dc @ self.R.T
        t = (z - self.pos[2]) / dw[:, 2]
        return self.pos + t[:, None] * dw

    @property
    def metres_per_pixel_at_table(self) -> float:
        return self.pos[2] / self.f
