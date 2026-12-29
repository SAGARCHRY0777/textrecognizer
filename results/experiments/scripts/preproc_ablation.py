"""Preprocessing ablation (24 Dec): do the spec's grayscale / sharpen steps help? -> preproc_ablation.json

    python results/experiments/scripts/preproc_ablation.py

1. Recognizer only: the shipped rec.onnx on the 400 IIIT val crops, each crop as is, grayscale,
   sharpened, or both; CER and case-insensitive accuracy, paired bootstrap 95% CI of the change.
2. Whole engine: the 98 CORD dev photos end to end at the shipped tau (the steps act on the page,
   before detection); word P/R/F1 (IoU >= 0.5, exact text), page-bootstrap 95% CI of the F1 change.
"""

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

from ocr_engine import EngineConfig, OCREngine, decode  # noqa: E402
from ocr_engine.engine import MODEL_DIR  # noqa: E402
from ocr_engine.preprocess import sharpen, to_grayscale  # noqa: E402
from ocr_engine.recognizer import Recognizer  # noqa: E402
from training import cord  # noqa: E402
from training.data import DEFAULT_RAW, IMG_SUBDIR, OUT  # noqa: E402
from training.metrics import METRICS, paired_diff, per_sample, word_f1, word_matches  # noqa: E402

STEPS = {
    "none": lambda c: c,
    "grayscale": to_grayscale,
    "sharpen": sharpen,
    "grayscale+sharpen": lambda c: sharpen(to_grayscale(c)),
}
t0 = time.perf_counter()
report = {"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "crops": {}, "pages": {}}

val = sorted(json.loads((OUT / "splits.json").read_text())["val"])
labels = {r["name"]: r["chars"] for r in map(json.loads, (OUT / "labels.jsonl").open(encoding="utf-8"))}
gts = [labels[n] for n in val]
crops = [decode((DEFAULT_RAW / IMG_SUBDIR / n).read_bytes()) for n in val]
rec = Recognizer(str(MODEL_DIR / "rec.onnx"), ort.SessionOptions())
ps = {k: per_sample([t for t, _ in rec.recognize([f(c) for c in crops])], gts) for k, f in STEPS.items()}
for k, s in ps.items():
    d = [round(100 * x, 2) for x in paired_diff(s, ps["none"], "cer")]
    report["crops"][k] = {"cer_pct": round(100 * METRICS["cer"](s), 2),
                          "acc_pct": round(100 * METRICS["acc"](s), 2), "d_cer_pt": d}  # fmt: skip

base = OCREngine.load(MODEL_DIR, EngineConfig(tau=0.0))
tau = EngineConfig().tau
flags = {"none": {}, "grayscale": {"grayscale": True}, "sharpen": {"sharpen": True},
         "grayscale+sharpen": {"grayscale": True, "sharpen": True}}  # fmt: skip
per_page = {k: [] for k in flags}  # (matches, predicted, ground truth) per page
for _, rgb, gt in cord.dev_pages():
    for k, f in flags.items():
        eng = OCREngine(base.det, base.rec, replace(base.config, **f))
        words = [((w.bounding_box[1], w.bounding_box[0], w.bounding_box[3], w.bounding_box[2]), w.word)
                 for w in eng.run(rgb) if w.confidence >= tau]  # fmt: skip
        per_page[k].append((word_matches(words, gt), len(words), len(gt)))
rng = np.random.default_rng(0)
idx = rng.integers(0, len(per_page["none"]), (10_000, len(per_page["none"])))


def f1(rows, sel=None):
    a = np.asarray(rows, float) if sel is None else np.asarray(rows, float)[sel]
    m, p, g = a.sum(axis=-2).T
    return 2 * m / np.maximum(p + g, 1)


for k, rows in per_page.items():
    m, p, g = np.asarray(rows).sum(0)
    diff = f1(rows, idx) - f1(per_page["none"], idx)
    report["pages"][k] = {**word_f1(int(m), int(p), int(g)),
                          "d_f1_pt": [round(100 * float(x), 2) for x in
                                      (diff.mean(), *np.percentile(diff, [2.5, 97.5]))]}  # fmt: skip
report.update(pages_n=len(per_page["none"]), tau=tau, seconds=round(time.perf_counter() - t0))
out = ROOT / "results" / "experiments" / "preproc_ablation.json"
out.write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
