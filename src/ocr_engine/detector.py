"""DBNet word detector: ONNX Runtime session + DB post-processing.

Post-processing adapted from docTR / OnnxTR `DBPostProcessor` (Apache-2.0, see NOTICE) for upright pages:
sigmoid -> threshold -> 3x3 opening -> contours -> boundingRect -> mean-probability score -> unclip by
d = area * ratio / perimeter. For an axis-aligned rectangle the round-join polygon offset followed by
boundingRect equals expanding each side by d, so pyclipper is not needed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

from .preprocess import Fit, border_color, fit_pad, normalize

SMALL_BOX_H, SMALL_SCALE = 14, 2.0  # small images: re-read at up to 2x if median box < 14 px
MIN_GAIN = 1.2  # a second pass that cannot enlarge by at least this much is not worth a run
TILE_ASPECT = 2.0  # large pages longer than 2:1 are read in tiles, not squeezed into one canvas
TILE_OVERLAP = 0.25  # of the canvas side: a text line up to 256 px tall lies whole in some tile
MAX_TILES = 16  # bounds the cost: a page that needs more is downscaled until 16 tiles cover it


@dataclass(frozen=True, slots=True)
class ProbMap:
    prob: np.ndarray  # (H, W) float32 in [0, 1] on the model canvas
    fit: Fit
    image_hw: tuple[int, int]
    max_scale: float = 1.0  # the enlargement cap used; pass it back to read again the same way


class Detector:
    def __init__(self, path: str, options: ort.SessionOptions):
        self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        meta = {
            k: json.loads(v) for k, v in self.session.get_modelmeta().custom_metadata_map.items()
        }
        if "vocab" in meta:  # a recognizer carries every key read below: it would load silently
            raise ValueError(f"{path} is a recognizer (it has a vocab), not a detector")
        self.mean, self.std = meta["mean"], meta["std"]
        self.size = tuple(meta["input_shape"][1:])  # (H, W)
        self.symmetric = bool(meta["symmetric_pad"])
        self.unclip_ratio = float(meta.get("unclip_ratio", 1.5))

    def prob_map(self, rgb: np.ndarray, max_scale: float | None = None) -> ProbMap:
        """Text probability on the model canvas.

        Pages larger than the canvas are fitted exactly as docTR does. Smaller images are not
        stretched to fill it: an 80x40 word crop enlarged 13x is out of distribution for DBNet and
        breaks into fragments or nothing. They are centred at native size on their own border
        colour, and read again enlarged (2x, or as much as the canvas allows) if the text found is
        tiny (median box under 14 px) or absent. Chosen on 24 Dec on the 400 val crops and six
        small synthetic pages: words joined == label (case-insensitive alphanumerics) 85.5% vs 85.3%
        native-only; small-page recall 0.96 vs 0.75. Stretching as docTR does scored about 1%.

        `max_scale` skips that decision and reads at a known cap: redaction verifies at the scale
        detection used (pm.max_scale), in one run.
        """
        h, w = rgb.shape[:2]
        if h > self.size[0] or w > self.size[1]:
            if max(h, w) > TILE_ASPECT * min(h, w):
                return self._tiled(rgb)
            return self._prob(rgb, 1.0, 0)
        fill = border_color(rgb).astype(rgb.dtype)
        if max_scale is not None:
            return self._prob(rgb, max_scale, fill)
        pm = self._prob(rgb, 1.0, fill)
        gain = min(SMALL_SCALE, self.size[0] / h, self.size[1] / w)  # the canvas caps the 2x
        if gain >= MIN_GAIN:
            b = self.boxes(pm)
            if len(b) == 0 or np.median(b[:, 3] - b[:, 1]) < SMALL_BOX_H:
                pm = self._prob(rgb, gain, fill)
        return pm

    def _prob(self, rgb: np.ndarray, max_scale: float, fill) -> ProbMap:
        canvas, fit = fit_pad(rgb, self.size, self.symmetric, max_scale=max_scale, fill=fill)
        return ProbMap(self._run(canvas), fit, rgb.shape[:2], max_scale)

    def _run(self, canvas: np.ndarray) -> np.ndarray:
        logits = self.session.run(None, {"input": normalize(canvas[None], self.mean, self.std)})[0]
        return 1.0 / (1.0 + np.exp(-logits[0, 0].astype(np.float32)))

    def _tiled(self, rgb: np.ndarray) -> ProbMap:
        """Long pages (receipts, strips): fitted whole, their text shrinks to a few pixels and
        DBNet finds nothing (a 576x8000 receipt: 0 words, output unchanged). Here the short side is
        fitted to the canvas (never enlarged), canvas-size tiles overlapping by a quarter slide
        along the long side, each placed on the canvas as a large page is (zero pad), and their
        probabilities are stitched by max into one map in page coordinates."""
        h, w = rgb.shape[:2]
        side = min(self.size)
        step = side - int(side * TILE_OVERLAP)
        s = min(1.0, side / min(h, w), (side + (MAX_TILES - 1) * step) / max(h, w))
        ph, pw = max(1, round(h * s)), max(1, round(w * s))
        img = rgb if (ph, pw) == (h, w) else cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA)
        tall = ph >= pw
        n = ph if tall else pw
        starts = list(range(0, max(n - side, 0) + 1, step))
        if starts[-1] + side < n:
            starts.append(n - side)
        prob = np.zeros((ph, pw), np.float32)
        for a in starts:
            tile = img[a : a + side] if tall else img[:, a : a + side]
            th, tw = tile.shape[:2]
            top = (side - th + 1) // 2 if self.symmetric else 0  # ceil, as fit_pad centres
            left = (side - tw + 1) // 2 if self.symmetric else 0
            canvas = np.zeros((side, side, 3), img.dtype)
            canvas[top : top + th, left : left + tw] = tile
            region = prob[a : a + side] if tall else prob[:, a : a + side]
            np.maximum(region, self._run(canvas)[top : top + th, left : left + tw], out=region)
        return ProbMap(prob, Fit(ph / h, pw / w, 0, 0, ph, pw), (h, w), 1.0)

    def boxes(self, pm: ProbMap, bin_thresh: float = 0.3, box_thresh: float = 0.1) -> np.ndarray:
        """(N, 5) float array: x0, y0, x1, y1 in image pixels (exclusive right/bottom), score."""
        bitmap = cv2.morphologyEx(  # docTR: >= threshold, then a 3x3 opening drops specks
            (pm.prob >= bin_thresh).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        contours, _ = cv2.findContours(bitmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        f, (ih, iw) = pm.fit, pm.image_hw
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w < 3 or h < 3:  # docTR: contour point extent (= w - 1) below 2
                continue
            score = float(pm.prob[y : y + h + 1, x : x + w + 1].mean())  # docTR's inclusive window
            if score < box_thresh:
                continue
            d = (w * h) * self.unclip_ratio / (2 * (w + h))
            # docTR offsets the polygon on integer coords (pyclipper rounds), then boundingRect adds 1
            x0, y0 = math.floor(x - d + 0.5), math.floor(y - d + 0.5)
            x1, y1 = math.floor(x + w + d + 0.5) + 1, math.floor(y + h + d + 0.5) + 1
            # canvas -> image: remove the letterbox offset, then undo the scale; clip to the image
            x0, x1 = (x0 - f.left) / f.scale_x, (x1 - f.left) / f.scale_x
            y0, y1 = (y0 - f.top) / f.scale_y, (y1 - f.top) / f.scale_y
            x0, y0 = max(0.0, x0), max(0.0, y0)
            x1, y1 = min(float(iw), x1), min(float(ih), y1)
            if x1 - x0 >= 1 and y1 - y0 >= 1:
                out.append((x0, y0, x1, y1, score))
        return np.asarray(out, dtype=np.float32).reshape(-1, 5)
