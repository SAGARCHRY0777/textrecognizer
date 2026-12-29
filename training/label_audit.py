"""Pick 50 IIIT-5K test labels for review, before the one test run.

    python -m training.label_audit     # results/eda/private/label_audit_top50.{csv,png} (never shipped)

Fairness: our shipped recognizer never chooses which labels get looked at. Candidates come only from
signals independent of it: (1) the stage-c rule flags (audit/label_flags.csv); (2) two zero-shot models
we neither trained nor ship, docTR's pretrained vgg16 CRNN and PARSeq, agreeing confidently (both >= 0.9)
on a case-folded reading that differs from the label. Flags first, then agreement by the lower of the two
confidences. The review fills `decision` (keep / relabel / drop) and `new_label`; the frozen file's
sha256 is logged in results/test_runs.log (and test_report_test.json) by evaluate.py --split test.
"""

from __future__ import annotations

import csv
import json

import numpy as np

from ocr_engine import decode
from ocr_engine.engine import MODEL_DIR
from training.data import DEFAULT_RAW, IMG_SUBDIR, OUT, ROOT
from training.eda import mosaic
from training.evaluate import predict
from training.metrics import adapt
from training.quantize import sha256

PRIVATE = ROOT / "results" / "eda" / "private"
VGG16 = OUT / "models" / "pretrained_crnn_vgg16_bn" / "rec.onnx"
N, MIN_CONF = 50, 0.9


def pick(names, gts, flagged: set[str], a, b) -> list[dict]:
    """a, b: [(text, conf)] from the two independent models, aligned with names."""
    rows = []
    for n, g, (ta, ca), (tb, cb) in zip(names, gts, a, b, strict=True):
        agree = adapt(ta, False) == adapt(tb, False) != adapt(g, False) and min(ca, cb) >= MIN_CONF
        if n in flagged or agree:
            reason = (
                "rule flag" + (" + models agree" if agree else "")
                if n in flagged
                else "models agree"
            )
            rows.append({"name": n, "label": g, "vgg16": ta, "parseq": tb,
                         "conf": round(min(ca, cb), 3), "reason": reason})  # fmt: skip
    rows.sort(key=lambda r: (r["reason"] == "models agree", -r["conf"]))
    return rows[:N]


def main() -> int:
    if sha256(VGG16) == sha256(
        MODEL_DIR / "rec.onnx"
    ):  # the latency switch made vgg16 the shipped model
        raise SystemExit("vgg16 now ships: pick a model we do not ship in its place, then re-run")
    labels = {r["name"]: r for r in map(json.loads, (OUT / "labels.jsonl").open(encoding="utf-8"))}
    names = sorted(n for n in labels if n.startswith("test/"))
    with (ROOT / "audit" / "label_flags.csv").open(newline="", encoding="utf-8") as f:
        flagged = {r["name"] for r in csv.DictReader(f) if r["name"].startswith("test/")}
    crops = [decode((DEFAULT_RAW / IMG_SUBDIR / n).read_bytes()) for n in names]
    a, b = predict(f"onnx:{VGG16}", crops), predict("doctr:parseq", crops)
    rows = pick(names, [labels[n]["chars"] for n in names], flagged, a, b)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with (PRIVATE / "label_audit_top50.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, [*rows[0], "decision", "new_label", "note"])
        w.writeheader()
        w.writerows(rows)
    pos = {n: i for i, n in enumerate(names)}
    sheet = mosaic(
        [crops[pos[r["name"]]] for r in rows], cols=5, cell=(64, 240),
        captions=[f"{k + 1}. {r['label']} | {r['vgg16']}" for k, r in enumerate(rows)],
    )  # fmt: skip
    import cv2

    cv2.imwrite(str(PRIVATE / "label_audit_top50.png"), np.ascontiguousarray(sheet[..., ::-1]))
    agree = sum(r["reason"] != "rule flag" for r in rows)
    print(json.dumps({"rows": len(rows), "rule_flags": len(flagged), "models_agree_in_top": agree}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
