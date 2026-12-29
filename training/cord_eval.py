"""Word precision / recall / F1 of the whole engine on CORD receipts: the spec's metrics on
documents, where IIIT-5K (cropped words) cannot measure detection.

    python -m training.cord_eval --split dev     # any time
    python -m training.cord_eval --split test    # once per engine; refused a second time

One engine pass per photo at tau 0 keeps every read and its confidence. Against the ground-truth
words, one-to-one at IoU >= 0.5 (metrics.word_matches), four rows:
- detection_read / detection_json: boxes only, text ignored; every box the recognizer read as some
  text (98% of the detector's boxes on dev; redaction also covers the rest, and more found at a lower
  threshold), or only the JSON's (conf >= tau);
- e2e_exact / e2e_case_insensitive: the JSON words with the same text.
Each with a 95% CI that resamples whole photos. A ground-truth word holding a space ("SUB TOTAL",
2% on dev) can never match one detected word, so it caps recall on every row alike.
Test: refused unless tau.json was tuned on this exact engine and EngineConfig.tau is its value (tau
is frozen before the look), and refused if results/cord_test_runs.log already names this engine or
these models (so no edit to code or config can reopen the look; a new model can). The
started line is written before the first page and done before the numbers reach disk, so a crash
still counts as the look.
-> results/cord_<split>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

import numpy as np

from ocr_engine import EngineConfig, OCREngine, decode
from ocr_engine.engine import MODEL_DIR
from training import cord, ledger
from training.data import ROOT
from training.metrics import _ratio, cluster_ci, word_matches

TAU = ROOT / "results" / "tau.json"
LOG = ROOT / "results" / "cord_test_runs.log"
PRF = {
    "precision": lambda s: _ratio(s["m"], s["np"]),
    "recall": lambda s: _ratio(s["m"], s["ng"]),
    "f1": lambda s: _ratio(2 * s["m"], s["np"] + s["ng"]),
}


def pages(split: str):
    """(image id, RGB, ground truth [(x0, y0, x1, y1), text]) per photo."""
    if split == "dev":
        yield from cord.dev_pages()
        return
    for gt, data in cord.rows("test"):
        rgb = decode(data)
        words = [(b, t) for b, t in cord.boxes(gt, rgb.shape[:2]) if t]
        yield f"test/{gt['meta']['image_id']}", rgb, words


def page_counts(words: list, gt: list, tau: float) -> dict[str, tuple[int, int]]:
    """{row: (matches, predictions)} for one photo; words = [(box, text, conf)]."""
    kept = [(b, t) for b, t, c in words if c >= tau]

    def low(ws):
        return [(b, t.lower()) for b, t in ws]

    return {
        "detection_read": (word_matches([(b, t) for b, t, _ in words], gt, text=False), len(words)),
        "detection_json": (word_matches(kept, gt, text=False), len(kept)),
        "e2e_exact": (word_matches(kept, gt), len(kept)),
        "e2e_case_insensitive": (word_matches(low(kept), low(gt)), len(kept)),
    }


def system_key() -> str:
    """The models alone: what a CORD test number describes. Code edits or config tweaks (thresholds,
    padding) made after seeing test numbers would be tuning on test, so neither reopens the look;
    a new model does."""
    return hashlib.sha256(
        b"".join(
            hashlib.sha256((MODEL_DIR / f"{n}.onnx").read_bytes()).digest() for n in ("det", "rec")
        )
    ).hexdigest()


def refusal(fp: str, key: str) -> str | None:
    tau = json.loads(TAU.read_text()) if TAU.exists() else {}
    if tau.get("engine") != fp or tau.get("tau") != EngineConfig().tau:
        return "tau.json was not tuned on this engine or differs from EngineConfig.tau: run python -m training.tau"
    lines = LOG.read_text().splitlines() if LOG.exists() else []
    hits = [ln for ln in lines if {fp, key} & set(ln.split("\t")[:2])]
    if any("\tdone\t" in ln for ln in hits):
        return "this engine (or these models) was already scored on CORD test"
    if hits:
        return (f"this engine started a CORD test run that never finished, so no number reached disk; delete "
                f"that line from {LOG.name} to run it")  # fmt: skip
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    a = ap.parse_args(argv)
    t0, fp, key, tau = (
        time.perf_counter(),
        ledger.engine_fingerprint(),
        system_key(),
        EngineConfig().tau,
    )
    if a.split == "test":
        if why := refusal(fp, key):
            print(f"refused: {why}", file=sys.stderr)
            return 1
        with LOG.open("a") as f:
            f.write(f"{fp}\t{key}\tstarted\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\n")

    eng = OCREngine.load(MODEL_DIR, EngineConfig(tau=0.0, precision="fp32"))
    counts: dict[str, list] = {}
    n_gt = []
    for _, rgb, gt in pages(a.split):
        words = [((w.bounding_box[1], w.bounding_box[0], w.bounding_box[3], w.bounding_box[2]),
                  w.word, w.confidence) for w in eng.run(rgb)]  # fmt: skip
        for row, c in page_counts(words, gt, tau).items():
            counts.setdefault(row, []).append(c)
        n_gt.append(len(gt))
    n_gt = np.array(n_gt, float)
    report = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "split": a.split, "pages": len(n_gt),
        "gt_words": int(n_gt.sum()), "tau": tau, "iou": 0.5, "engine": fp,
        "tau_json_sha256": hashlib.sha256(TAU.read_bytes()).hexdigest() if TAU.exists() else None,
        "rows": {},
    }  # fmt: skip
    for row, c in counts.items():
        m, n_pred = (np.array(x, float) for x in zip(*c, strict=True))
        ci = cluster_ci({"m": m, "np": n_pred, "ng": n_gt}, np.arange(len(m)), PRF)
        report["rows"][row] = {"matched": int(m.sum()), "predicted": int(n_pred.sum()),
                               **{k: [round(x, 4) for x in v] for k, v in ci.items()}}  # fmt: skip
    report["seconds"] = round(time.perf_counter() - t0)
    if a.split == "test":
        with LOG.open("a") as f:
            f.write(f"{fp}\t{key}\tdone\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
    dest = ROOT / "results" / f"cord_{a.split}.json"
    dest.write_text(json.dumps(report, indent=1))
    for row, r in report["rows"].items():
        print(f"{row:22s} P {100 * r['precision'][0]:5.1f}  R {100 * r['recall'][0]:5.1f}  "
              f"F1 {100 * r['f1'][0]:5.1f} [{100 * r['f1'][1]:.1f}, {100 * r['f1'][2]:.1f}]")  # fmt: skip
    print(f"-> {dest.relative_to(ROOT)}  ({report['pages']} photos, {report['gt_words']} words)")
    ledger.sync()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
