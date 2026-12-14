"""Colour segmentation of the overhead image: bins and cubes per colour.

Pipeline per colour (red / green / blue):
  1. saturated-colour mask: hue window AND S >= s_min AND V >= v_min. This contains
     the cube AND the bin's thin wall outline (same paint). The pale bin floor
     and the (desaturated) table are excluded by the saturation threshold.
  2. bin: correlate the mask with a hollow-square 'ring' template of the bin's known
     outline size; the peak is the bin centre. A cube touching the wall adds only a
     small blob to the ring, so it barely moves the peak (this is the bin_edge fix:
     cube and bin never 'merge' into one estimate).
  3. cube: mask minus the detected wall band (dilated ring at the bin centre), small
     morphological opening, largest remaining blob within a plausible size range.

Thresholds come from measured HSV statistics of the rendered scene (see
configs/perception.yaml). Optional lighting normalisation is applied first.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

COLOURS = ["red", "green", "blue"]


@dataclass
class Blob:
    uv: np.ndarray       # centroid (u, v) pixels
    area: int
    bbox: tuple
    pixels: np.ndarray = None   # boolean mask of the blob


@dataclass
class BinDet:
    uv: np.ndarray       # ring centre (u, v)
    score: float         # normalised template response (0..1)


def normalise(img: np.ndarray, method: str | None) -> np.ndarray:
    """Optional lighting normalisation (RGB uint8 -> RGB uint8)."""
    if not method or method == "none":
        return img
    x = img.astype(np.float32)
    if method in ("grayworld", "grayworld_clahe"):
        # Gray-world white balance: scale channels so the (mostly table) mean is grey.
        # Removes coloured light tints, which otherwise shift hues.
        mean = x.reshape(-1, 3).mean(0) + 1e-6
        x = np.clip(x * (mean.mean() / mean), 0, 255)
    out = x.astype(np.uint8)
    if method in ("clahe", "grayworld_clahe"):
        # Contrast-limited histogram equalisation on lightness only: lifts dim scenes
        # without touching hue.
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return out


def colour_masks(img: np.ndarray, cfg: dict) -> dict:
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    sv = (s >= cfg["s_min"]) & (v >= cfg["v_min"])
    out = {}
    for c in COLOURS:
        lo, hi = cfg["hue"][c]
        hm = ((h >= lo) | (h <= hi)) if lo > hi else ((h >= lo) & (h <= hi))   # red wraps around 180
        out[c] = (hm & sv).astype(np.uint8)
    return out


def ring_template(outer_px: float, width_px: float) -> np.ndarray:
    n = int(np.ceil(outer_px)) + 4
    n += (n + 1) % 2                                   # odd size -> well-defined centre
    yy, xx = np.mgrid[:n, :n] - n // 2
    r_out, r_in = outer_px / 2, outer_px / 2 - width_px
    sq = np.maximum(np.abs(xx), np.abs(yy))
    return ((sq <= r_out) & (sq >= r_in)).astype(np.float32)


def detect_bin(mask: np.ndarray, tmpl: np.ndarray) -> BinDet | None:
    resp = cv2.filter2D(mask.astype(np.float32), -1, tmpl, borderType=cv2.BORDER_CONSTANT) / tmpl.sum()
    v, u = np.unravel_index(np.argmax(resp), resp.shape)
    score = float(resp[v, u])
    # Sub-pixel refinement: response-weighted centroid in a 3x3 window.
    y0, y1, x0, x1 = max(v - 1, 0), min(v + 2, resp.shape[0]), max(u - 1, 0), min(u + 2, resp.shape[1])
    w = resp[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    uv = np.array([(xx * w).sum() / w.sum(), (yy * w).sum() / w.sum()]) + 0.5
    return BinDet(uv, score)


def detect_cube(mask: np.ndarray, wall_band: np.ndarray | None, cfg: dict) -> Blob | None:
    m = mask.copy()
    if wall_band is not None:
        m[wall_band > 0] = 0
    k = cfg["open_kernel"]
    if k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    best = None
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < cfg["cube_min_area"] or area > cfg["cube_max_area"]:
            continue
        if best is None or area > best.area:
            x, y, w, h = stats[i, :4]
            best = Blob(cents[i] + 0.5, area, (int(x), int(y), int(w), int(h)), lab == i)
    if best is not None and cfg.get("refine_kernel", 0) > 1:
        best = _refine(mask, best, cfg)
    return best


def _refine(mask: np.ndarray, blob: "Blob", cfg: dict) -> "Blob":
    """Undo the wall-band bias for cubes touching a wall.

    Subtracting the wall band also removes the cube's pixels next to the wall, pulling
    the centroid away from it by 2-3 px. Opening the UNsubtracted mask with a kernel
    wider than a wall (<= 5 px) but narrower than a cube (~13 px) erases the walls and
    keeps the whole cube, so its centroid is unbiased. Guarded by area so a wide wall
    region (e.g. near the image edge) can never be absorbed."""
    k = cfg["refine_kernel"]
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    ids = lab[blob.pixels]
    ids = ids[ids > 0]
    if not len(ids):
        return blob                     # too small to survive the bigger opening (e.g. a sliver)
    i = int(np.bincount(ids).argmax())
    area = int(stats[i, cv2.CC_STAT_AREA])
    if area > 1.6 * blob.area + 40 or area > cfg["cube_max_area"]:
        return blob
    x, y, w, h = stats[i, :4]
    return Blob(cents[i] + 0.5, area, (int(x), int(y), int(w), int(h)), lab == i)


def wall_band_mask(shape, uv, tmpl: np.ndarray, dilate: int) -> np.ndarray:
    band = np.zeros(shape, np.uint8)
    n = tmpl.shape[0]
    u, v = int(round(uv[0] - 0.5)), int(round(uv[1] - 0.5))
    y0, x0 = v - n // 2, u - n // 2
    ys, xs = slice(max(y0, 0), min(y0 + n, shape[0])), slice(max(x0, 0), min(x0 + n, shape[1]))
    band[ys, xs] = tmpl[ys.start - y0: ys.stop - y0, xs.start - x0: xs.stop - x0] > 0
    if dilate:
        band = cv2.dilate(band, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    return band
