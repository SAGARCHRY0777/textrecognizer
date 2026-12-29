"""Crop handling, round 2: cap x1 + border-median pad, plus 'one box covering most of the image ->
read the whole image'. 200 val crops; results appended to argv[2]."""

import json
import math
import sys

import cv2
import numpy as np

sys.path.insert(0, sys.argv[1])
from ocr_engine import EngineConfig, OCREngine, decode  # noqa: E402
from ocr_engine.detector import ProbMap  # noqa: E402
from ocr_engine.preprocess import Fit, normalize  # noqa: E402
from training.data import DEFAULT_RAW, IMG_SUBDIR, OUT  # noqa: E402
from training.metrics import adapt  # noqa: E402

eng = OCREngine.load(config=EngineConfig(tau=0.0))  # run before the JSON cut existed (tau 0)
det = eng.det


def prob_map_capped(rgb, max_scale, pad):
    th, tw = det.size
    h, w = rgb.shape[:2]
    s = min(th / h, tw / w, max_scale)
    nh, nw = max(int(h * s), 1), max(int(w * s), 1)
    interp = cv2.INTER_AREA if nh < h else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    top, left = math.ceil((th - nh) / 2), math.ceil((tw - nw) / 2)
    if pad == "black":
        canvas = np.zeros((th, tw, 3), np.uint8)
    else:  # border median colour
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        canvas = np.full((th, tw, 3), np.median(border, 0).astype(np.uint8), np.uint8)
    canvas[top : top + nh, left : left + nw] = resized
    logits = det.session.run(None, {"input": normalize(canvas[None], det.mean, det.std)})[0]
    prob = 1 / (1 + np.exp(-logits[0, 0].astype(np.float32)))
    return ProbMap(prob, Fit(nh / h, nw / w, top, left, nh, nw), (h, w))



labels = {r["name"]: r for r in map(json.loads, (OUT / "labels.jsonl").open(encoding="utf-8"))}
val = sorted(json.loads((OUT / "splits.json").read_text())["val"])[::2]
log = open(sys.argv[2], "a")
stats = {t: 0 for t in (0.3, 0.5, 0.7)}
base = whole = trig = 0
readable_after = 0
for n in val:
    rgb = decode((DEFAULT_RAW / IMG_SUBDIR / n).read_bytes())
    gt = adapt(labels[n]["chars"], False)
    h, w = rgb.shape[:2]
    pm = prob_map_capped(rgb, 1.0, "median")
    img, f = eng._view(rgb)
    boxes = det.boxes(pm, eng.config.bin_thresh, eng.config.box_thresh)
    joined = adapt("".join(t for t, _ in eng._read(img, boxes)), False) if len(boxes) else ""
    whole_txt = adapt(eng.rec.recognize([rgb])[0][0], False)
    base += joined == gt
    whole += whole_txt == gt
    if len(boxes) == 1:
        x0, y0, x1, y1 = boxes[0, :4]
        cover = (x1 - x0) * (y1 - y0) / (w * h)
    else:
        cover = 0.0
    for t in stats:
        stats[t] += (whole_txt if cover >= t else joined) == gt
    # redaction under the capped detector: is the GT still readable?
    orig = det.prob_map
    det.prob_map = lambda im: prob_map_capped(im, 1.0, "median")
    try:
        _, red = eng.process(rgb)
    finally:
        det.prob_map = orig
    readable_after += adapt(eng.rec.recognize([red])[0][0], False) == gt
k = len(val)
print(f"cap1+median boxes: {base / k:.3f} | whole image always: {whole / k:.3f} | "
      + " | ".join(f"one box covering >= {t:.0%} -> whole: {v / k:.3f}" for t, v in stats.items())
      + f" | GT readable after redaction: {readable_after}/{k}", file=log, flush=True)
