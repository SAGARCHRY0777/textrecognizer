"""Inpainting-based text removal, per region. Never blur or pixelate: both are reversible.

Box format everywhere: (x0, y0, x1, y1) ints, exclusive right/bottom, already clipped to the image.
"""

from __future__ import annotations

import cv2
import numpy as np

INPAINT_RADIUS = 3
# Navier-Stokes, not TELEA (measured 24 Dec on three pages): OpenCV's TELEA leaks the masked pixels'
# own values into its fill, so white text on a red banner came back as a faint light ghost (glyph-pixel
# p95 |dBGR| 9-10) even with pure-background sources; NS reproduced the background exactly (0) and
# filled 20-35% faster.
INPAINT = cv2.INPAINT_NS


def grow(box, h: int, w: int, frac: float = 0.2) -> tuple[int, int, int, int]:
    """Dilate a box by frac * its height on every side, clipped to the image."""
    x0, y0, x1, y1 = box
    m = max(1, round((y1 - y0) * frac))
    return max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)


def stroke_mask(roi: np.ndarray) -> np.ndarray:
    """uint8 {0,255} mask of glyph strokes inside a box ROI.

    Otsu split; the background class is the one closer to the ROI border median, so light-on-dark
    text works too. Dilated by ~0.15 * height. Falls back to the whole box if the foreground share is
    implausible (<5% or >60%), which means Otsu split something other than text from background.
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    if h < 3 or w < 3:
        return np.full((h, w), 255, np.uint8)
    thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.median(np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]]))
    dark = gray <= thr
    mu_dark = gray[dark].mean() if dark.any() else 0.0
    mu_bright = gray[~dark].mean() if (~dark).any() else 255.0
    fg = (
        ~dark if abs(border - mu_dark) <= abs(border - mu_bright) else dark
    )  # text = non-background class
    share = fg.mean()
    if not 0.05 <= share <= 0.60:
        return np.full((h, w), 255, np.uint8)
    k = max(3, int(round(0.15 * h)) | 1)
    return cv2.dilate(
        fg.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )


def inpaint_regions(rgb: np.ndarray, boxes, full_box: bool = False) -> np.ndarray:
    """Inpaint inside each box only (cost scales with text area, not page area).

    Every box is masked from the untouched image first; then each box's region is filled with that
    shared mask. Filled one box at a time with only its own mask, a word borrowed ink from the next
    word, not yet masked, and kept it as a smear (typical invoice: max glyph-pixel |dBGR| 105 -> 0).
    Pixels outside the mask are never changed.
    """
    out = rgb.copy()
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    grown = [g for g in (grow(b, h, w) for b in boxes) if g[2] > g[0] and g[3] > g[1]]
    for x0, y0, x1, y1 in grown:
        m = mask[y0:y1, x0:x1]
        np.maximum(m, 255 if full_box else stroke_mask(rgb[y0:y1, x0:x1]), out=m)
    pad = INPAINT_RADIUS * 3
    for x0, y0, x1, y1 in grown:
        # an ROI with context around the hole; paste back only the masked pixels
        X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        roi, m = out[Y0:Y1, X0:X1], mask[Y0:Y1, X0:X1]
        hole = m > 0
        if not hole.any():  # filled already by an overlapping box
            continue
        filled = cv2.inpaint(roi, m, INPAINT_RADIUS, INPAINT)
        roi[hole] = filled[hole]
        m[hole] = 0  # filled: regions done later read these pixels as known
    return out


def fill_regions(rgb: np.ndarray, boxes) -> np.ndarray:
    """Last resort: paint each (grown) box with the median colour of a ring around it."""
    out = rgb.copy()
    h, w = rgb.shape[:2]
    for box in boxes:
        x0, y0, x1, y1 = grow(box, h, w)
        X0, Y0, X1, Y1 = grow((x0, y0, x1, y1), h, w, frac=0.3)
        ring = np.ones((Y1 - Y0, X1 - X0), bool)
        ring[y0 - Y0 : y1 - Y0, x0 - X0 : x1 - X0] = False
        px = out[Y0:Y1, X0:X1][ring]
        color = np.median(px, axis=0) if len(px) else np.full(3, 255.0)
        out[y0:y1, x0:x1] = color.astype(np.uint8)
    return out
