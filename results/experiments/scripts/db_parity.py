"""Measured share of our DB boxes matching docTR's DBPostProcessor at IoU >= 0.95 (gate >= 0.99)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from doctr.models.detection.differentiable_binarization.base import DBPostProcessor  # noqa: E402

from ocr_engine import EngineConfig, OCREngine, decode  # noqa: E402
from ocr_engine.detector import ProbMap  # noqa: E402
from ocr_engine.preprocess import Fit  # noqa: E402
from training.benchmark import synthetic_page  # noqa: E402
from training.test_doctr_parity import _best_iou  # noqa: E402

eng = OCREngine.load(config=EngineConfig(tau=0.0))  # run before the JSON cut existed (tau 0)
pages = {"invoice": decode((ROOT / "tests/pages/synthetic_invoice.png").read_bytes()), "dense": synthetic_page()}
out = {}
for name, page in pages.items():
    prob = eng.det.prob_map(eng._view(page)[0]).prob
    h, w = prob.shape
    for bt, xt in [(0.3, 0.1), (0.2, 0.05)]:
        ours = eng.det.boxes(ProbMap(prob, Fit(1, 1, 0, 0, h, w), (h, w)), bt, xt)
        ref = DBPostProcessor(box_thresh=xt, bin_thresh=bt)(prob[None, ..., None])[0][0][:, :4] * [w, h, w, h]
        out[f"{name}@{bt}/{xt}"] = {
            "ours": len(ours), "doctr": len(ref),
            "matched_iou95": round(float((_best_iou(ours[:, :4], ref) >= 0.95).mean()), 4),
        }
out["min_matched_iou95"] = min(v["matched_iou95"] for v in out.values())
out["before_fix_matched_iou95"] = 0.71  # audit 2, binarisation without >= and the 3x3 opening
(ROOT / "results/experiments/db_parity.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
