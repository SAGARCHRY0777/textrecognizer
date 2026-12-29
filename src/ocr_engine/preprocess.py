"""Preprocessing shared by training and inference: scale, grayscale, sharpen, fit-and-pad, normalise.

`fit_pad` replicates docTR's Resize(preserve_aspect_ratio=True): int-truncated target size, padding
before normalisation (zero, like docTR, unless a fill colour is given), right/bottom for the
recognizer, centred (ceil on left/top) for the detector.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class Fit:
    """How an image was placed on the model canvas, to map boxes back."""

    scale_y: float
    scale_x: float
    top: int
    left: int
    content_h: int
    content_w: int


def to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """BT.601 luma replicated to 3 channels (the models expect 3)."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


def sharpen(rgb: np.ndarray, amount: float = 1.0, sigma: float = 1.0) -> np.ndarray:
    """Unsharp mask: rgb + amount * (rgb - blur)."""
    blur = cv2.GaussianBlur(rgb, (0, 0), sigma)
    return cv2.addWeighted(rgb, 1.0 + amount, blur, -amount, 0)


def scale(rgb: np.ndarray, max_side: int, max_aspect: float = math.inf) -> np.ndarray:
    """Downscale so the long side is at most max_side. A page longer than max_aspect:1 counts as only
    that long: the detector reads it in tiles, which bound its cost, and shrinking it to max_side
    would shrink its text too (a 576x14000 receipt at 0.29x left 53 words readable after redaction).
    Callers derive the per-axis factors from the shapes: each axis is rounded separately, so one
    nominal factor would misplace boxes."""
    h, w = rgb.shape[:2]
    f = max_side / min(max(h, w), max_aspect * min(h, w))
    if f >= 1.0:
        return rgb
    return cv2.resize(
        rgb, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA
    )


def crop(img: np.ndarray, x0: float, y0: float, x1: float, y1: float, pad: float) -> np.ndarray:
    """What the recognizer sees of a word box: the box plus pad x its height on every side, widened
    to whole pixels (floor/ceil) and clipped to the image. The CORD replay builder cuts with it too."""
    p = pad * (y1 - y0)
    h, w = img.shape[:2]
    return img[
        max(0, math.floor(y0 - p)) : min(h, math.ceil(y1 + p)),
        max(0, math.floor(x0 - p)) : min(w, math.ceil(x1 + p)),
    ]


def border_color(img: np.ndarray) -> np.ndarray:
    """Per-channel median of the outermost rows and columns (the background, for tight crops)."""
    return np.median(np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]), axis=0)


def fit_pad(
    img: np.ndarray, size: tuple[int, int], symmetric: bool, max_scale: float = math.inf, fill=0
) -> tuple[np.ndarray, Fit]:
    """Resize keeping aspect ratio to fit (H, W) = size, then pad with `fill` (0 = docTR).

    `max_scale` caps enlargement: an image smaller than the canvas is placed at most that much
    bigger instead of being stretched to fill it. Returns (canvas uint8, Fit).
    """
    th, tw = size
    h, w = img.shape[:2]
    if h / w > th / tw:
        nh, nw = th, max(int(th / (h / w)), 1)
    else:
        nh, nw = max(int(tw * (h / w)), 1), tw
    if nh > h * max_scale:
        nh, nw = max(int(h * max_scale), 1), max(int(w * max_scale), 1)
    interp = cv2.INTER_AREA if nh < h else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    top = math.ceil((th - nh) / 2) if symmetric else 0
    left = math.ceil((tw - nw) / 2) if symmetric else 0
    canvas = np.empty((th, tw, img.shape[2]), dtype=img.dtype)
    canvas[:] = fill
    canvas[top : top + nh, left : left + nw] = resized
    return canvas, Fit(nh / h, nw / w, top, left, nh, nw)


def resize_pad(img: np.ndarray, size: tuple[int, int] = (32, 128)) -> np.ndarray:
    """Recognizer input: aspect kept, zero pad right/bottom (docTR symmetric_pad=False)."""
    return fit_pad(img, size, symmetric=False)[0]


def normalize(batch: np.ndarray, mean, std) -> np.ndarray:
    """(N,H,W,3) uint8 -> (N,3,H,W) float32: (x/255 - mean) / std."""
    x = batch.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))
