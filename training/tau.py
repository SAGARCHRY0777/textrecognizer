"""Tune tau, the minimum recognition confidence for a JSON word, on CORD dev.

    python -m training.tau        # results/tau.json; then set EngineConfig.tau to its "tau"

One engine pass per page at tau = 0 keeps every word's confidence; each tau on the grid then filters
those words and scores end-to-end word F1 (IoU >= 0.5, exact text). The highest F1 wins; a tie goes
to the lower tau (more words kept). Redaction ignores tau: it masks every detected box. Frozen
before any CORD test run; the ledger marks it stale if the engine code, models or config change.
44 of 2,132 CORD dev ground-truth words hold a space ("SUB TOTAL") and can never match one detected
word, which caps recall at 97.9% at every tau: the same for every candidate.
"""

from __future__ import annotations

import json
import time

import numpy as np

from ocr_engine import EngineConfig, OCREngine
from ocr_engine.engine import MODEL_DIR
from training import cord, ledger
from training.data import ROOT
from training.metrics import word_f1, word_matches
from training.quantize import sha256

REPORT = ROOT / "results" / "tau.json"
GRID = [round(float(t), 2) for t in np.arange(0, 0.96, 0.05)]


def sweep(pages: list[tuple[list, list]]) -> list[dict]:
    """pages: [(predicted [(box, text, conf)], ground truth [(box, text)])] -> F1 per tau."""
    curve = []
    for tau in GRID:
        m = n_pred = n_gt = 0
        for words, gt in pages:
            kept = [(b, t) for b, t, c in words if c >= tau]
            m, n_pred, n_gt = m + word_matches(kept, gt), n_pred + len(kept), n_gt + len(gt)
        curve.append({"tau": tau, **word_f1(m, n_pred, n_gt)})
    return curve


def best(curve: list[dict]) -> dict:
    return max(curve, key=lambda r: (r["f1"], -r["tau"]))


def main() -> int:
    t0 = time.perf_counter()
    eng = OCREngine.load(MODEL_DIR, EngineConfig(tau=0.0, precision="fp32"))
    pages = []
    for _, rgb, gt in cord.dev_pages():
        words = [((w.bounding_box[1], w.bounding_box[0], w.bounding_box[3], w.bounding_box[2]),
                  w.word, w.confidence) for w in eng.run(rgb)]  # fmt: skip
        pages.append((words, gt))
    curve = sweep(pages)
    pick = best(curve)
    report = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "tau": pick["tau"], "at_tau": pick, "at_0": curve[0],
        "pages": len(pages), "data": "CORD-v2 validation photos packed into cord_dev",
        "models_sha256": {n: sha256(MODEL_DIR / f"{n}.onnx") for n in ("det", "rec")},
        "engine": ledger.engine_fingerprint(),
        "curve": curve, "seconds": round(time.perf_counter() - t0),
    }  # fmt: skip
    REPORT.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("tau", "at_tau", "at_0", "pages")}))
    ledger.sync()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
