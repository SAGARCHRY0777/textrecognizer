"""Audit-2 #2: choose the small-image rule. Variants differ only in Detector.prob_map.

Metrics: IIIT val crops (CharsetAdapter CI exact = lowercase alnum; strict = upper join), recall on
the auditor's small synthetic pages, and box count on the two full-size pages (must not change).
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
import probe_canvas_cases as pc  # noqa: E402

from ocr_engine import EngineConfig, OCREngine, decode  # noqa: E402
from ocr_engine.detector import Detector, ProbMap  # noqa: E402
from ocr_engine.preprocess import border_color, fit_pad, normalize  # noqa: E402
from training.benchmark import synthetic_page  # noqa: E402

ROOT = HERE.parents[2]
IIIT = ROOT.parent / "data" / "IIIT5K-Word_V3.0" / "IIIT5K"  # the raw data, next to the repo
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400

_cache = {}


def raw(self, rgb, ms):
    key = (id(rgb), ms)
    if key not in _cache:
        h, w = rgb.shape[:2]
        small = h <= self.size[0] and w <= self.size[1]
        fill = border_color(rgb).astype(rgb.dtype) if small else 0
        canvas, fit = fit_pad(rgb, self.size, self.symmetric, max_scale=ms, fill=fill)
        logits = self.session.run(None, {"input": normalize(canvas[None], self.mean, self.std)})[0]
        prob = 1.0 / (1.0 + np.exp(-logits[0, 0].astype(np.float32)))
        _cache[key] = ProbMap(prob, fit, rgb.shape[:2])
    return _cache[key]


def make(h_min, ms2):
    def prob_map(self, rgb):
        pm = raw(self, rgb, 1.0)
        if h_min is None:
            return pm
        h, w = rgb.shape[:2]
        if h > self.size[0] or w > self.size[1]:
            return pm
        b = self.boxes(pm)
        if len(b) == 0 or np.median(b[:, 3] - b[:, 1]) < h_min:
            return raw(self, rgb, ms2)
        return pm

    return prob_map


def ci(s):
    return "".join(c for c in s.lower() if c.isalnum())


eng = OCREngine.load(config=EngineConfig(tau=0.0))  # run before the JSON cut existed (tau 0)
labels = {}
for line in (ROOT / "data/labels.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    labels[r["name"]] = r.get("chars") or r["gt"]
val = json.loads((ROOT / "data/splits.json").read_text())["val"][:N]
crops = [(decode((IIIT / n).read_bytes()), labels[n]) for n in val]
pages = pc.small_cases()
big = [
    ("invoice", decode((ROOT / "tests/pages/synthetic_invoice.png").read_bytes())),
    ("dense", synthetic_page()),
]
keep = [img for img, _ in crops] + [img for _, (img, _) in pages] + [img for _, img in big]  # ids stay valid

variants = [
    ("h<14 -> x2", 14, 2.0),
    ("h<14 -> x3", 14, 3.0),
    ("h<16 -> x3", 16, 3.0),
    ("h<14 -> x4", 14, 4.0),
]
for name, hm, ms2 in variants:
    Detector.prob_map = make(hm, ms2) if hm is not None else make(None, None)
    n_ci = n_strict = 0
    for img, gt in crops:
        words = eng.run(img)
        j = "".join(w.word for w in words)
        n_ci += ci(j) == ci(gt)
        n_strict += j.upper() == gt.upper()
    rec = [pc.recall(eng.run(img), gt) for _, (img, gt) in pages]
    nb = [len(eng.run(img)) for _, img in big]
    print(
        f"{name:20s} IIIT CI {n_ci / len(crops):.3f} strict {n_strict / len(crops):.3f} | small pages "
        + " ".join(f"{r:.2f}" for r in rec)
        + f" mean {np.mean(rec):.3f} | big pages words {nb}",
        flush=True,
    )
print("small pages:", [n for n, _ in pages])
