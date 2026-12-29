"""INT8 models: static QDQ, signed 8-bit weights and activations,
per-channel weights, calibrated on synthetic words, CORD train crops and synthetic/CORD train pages
(never IIIT test). INT8 stays opt-in (OCR_PRECISION=int8) and is bundled only if every gate passes.

    python -m training.quantize             # data/models/int8/{det,rec}_int8.onnx + results/int8_report.json
    python -m training.quantize --install   # also copy them next to det.onnx / rec.onnx if the gates pass

Gates, all label-free FP32 vs INT8 comparisons except the last:
- recognizer: identical greedy reads on >= 99% of >= 5k crops (held-out synthetic + CORD dev);
- detector: >= 99% of FP32 boxes have an INT8 box at IoU >= 0.9 on the CORD dev pages;
- end to end on the CORD dev pages: word F1 (IoU >= 0.5, exact text) drops by <= 0.5 pt.
The recognizer quantizes Conv, MatMul and Gemm only: its LSTM stays FP32 (no QDQ LSTM kernel in ORT).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)

from ocr_engine import EngineConfig, OCREngine
from ocr_engine.detector import Detector
from ocr_engine.engine import MODEL_DIR, _session_options
from ocr_engine.preprocess import border_color, fit_pad, normalize
from ocr_engine.recognizer import Recognizer
from training import cord, ledger
from training.benchmark import synthetic_page, typical_invoice
from training.data import OUT, ROOT, onnx_reads
from training.metrics import iou, word_f1, word_matches
from training.pack import PACKED

INT8_DIR = OUT / "models" / "int8"
REPORT = ROOT / "results" / "int8_report.json"
REC_OPS = ["Conv", "MatMul", "Gemm"]
N_CAL_CROPS, N_CAL_PAGES = 300, 40
N_GATE_SYNTH = 3000  # the last synth rows: scored by rec_gate, never calibrated on
GATES = {"rec_agreement": 0.99, "min_crops": 5000, "det_boxes_iou90": 0.99, "f1_drop_pt": 0.5}


class Batches(CalibrationDataReader):
    def __init__(self, batches: list[np.ndarray]):
        self.it = iter(batches)

    def get_next(self):
        return next(({"input": b} for b in self.it), None)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def det_input(det: Detector, rgb: np.ndarray) -> np.ndarray:
    """The detector's first-pass input for a page, as Detector.prob_map builds it."""
    h, w = rgb.shape[:2]
    big = h > det.size[0] or w > det.size[1]
    fill = 0 if big else border_color(rgb).astype(rgb.dtype)
    canvas, _ = fit_pad(rgb, det.size, det.symmetric, max_scale=1.0, fill=fill)
    return normalize(canvas[None], det.mean, det.std)


def quantize(fp32: Path, out: Path, batches: list[np.ndarray], ops: list[str] | None) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pre = Path(tmp) / "pre.onnx"
        quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)  # fails on the DBNet graph
        quantize_static(
            str(pre), str(out), Batches(batches),
            quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
            per_channel=True, op_types_to_quantize=ops,
            # not CalibMaxIntermediateOutputs: ORT 1.32 drops the cleared batches instead of merging them
        )  # fmt: skip
    m, src = onnx.load(str(out)), onnx.load(str(fp32), load_external_data=False)
    del m.metadata_props[:]
    m.metadata_props.extend(
        src.metadata_props
    )  # mean/std/vocab/pad: the engine reads them from here
    onnx.save(m, str(out))


def calibration(fp32_dir: Path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(0)
    rec = Recognizer(str(fp32_dir / "rec.onnx"), _session_options(None))
    rows = []
    for name, n in (("synth", N_CAL_CROPS // 2), ("cord_train", N_CAL_CROPS // 2)):
        x = np.load(PACKED / f"{name}_x.npy", mmap_mode="r")
        pool = len(x) - (N_GATE_SYNTH if name == "synth" else 0)  # rec_gate scores the last rows
        rows.append(np.asarray(x[np.sort(rng.choice(pool, n, replace=False))]))
    crops = np.concatenate(rows)
    rec_b = [normalize(crops[i : i + 50], rec.mean, rec.std) for i in range(0, len(crops), 50)]
    det = Detector(str(fp32_dir / "det.onnx"), _session_options(None))
    pages = [typical_invoice(s) for s in range(5)] + [synthetic_page(seed=s) for s in range(5)]
    # train photos that cord.py kept (a train photo also in dev/test would calibrate on the gate pages)
    kept = {
        s.rsplit("/", 1)[0]
        for s in json.loads((PACKED / "cord_train_meta.json").read_text())["source"]
    }
    for k, (gt, data) in enumerate(cord.rows("train")):
        if k % 15 == 0 and f"train/{gt['meta']['image_id']}" in kept:  # spread over the split
            pages.append(cord.decode(data))
        if len(pages) >= N_CAL_PAGES:
            break
    return [det_input(det, p) for p in pages], rec_b


def rec_gate(fp32: Path, int8: Path) -> dict:
    """Identical reads on held-out synthetic rows (not calibration-sampled ones) + all of CORD dev."""
    xs = np.load(PACKED / "synth_x.npy", mmap_mode="r")
    xd = np.load(PACKED / "cord_dev_x.npy", mmap_mode="r")
    sets = {"synth": np.asarray(xs[-N_GATE_SYNTH:]), "cord_dev": np.asarray(xd)}
    out, same, n = {}, 0, 0
    for k, x in sets.items():
        a, b = onnx_reads(x, fp32), onnx_reads(x, int8)
        eq = sum(p == q for p, q in zip(a, b, strict=True))
        out[k] = {"n": len(a), "agree": eq / len(a)}
        same, n = same + eq, n + len(a)
    y = np.load(PACKED / "cord_dev_y.npy")
    out["cord_dev"]["fp32_exact"] = float(np.mean([p == t for p, t in zip(a, y, strict=True)]))
    out["cord_dev"]["int8_exact"] = float(np.mean([p == t for p, t in zip(b, y, strict=True)]))
    return {"n": n, "agree": same / n, "sets": out}


def page_gates(fp32_dir: Path, int8_dir: Path) -> dict:
    """Detector box agreement and end-to-end word F1 on the CORD dev pages."""
    # tau 0: compare every read, before the JSON cut (tau.py tunes that cut afterwards)
    e32 = OCREngine.load(fp32_dir, EngineConfig(precision="fp32", tau=0.0))
    e8 = OCREngine.load(int8_dir, EngineConfig(precision="int8", tau=0.0))
    boxes_fp32 = boxes_kept = 0
    tally = {"fp32": [0, 0, 0], "int8": [0, 0, 0]}  # matched, predicted, ground truth
    pages = 0
    for _, rgb, gt in cord.dev_pages():
        pages += 1
        b32 = e32.det.boxes(e32.det.prob_map(rgb))[:, :4]
        b8 = e8.det.boxes(e8.det.prob_map(rgb))[:, :4]
        boxes_fp32 += len(b32)
        boxes_kept += sum(any(iou(a, b) >= 0.9 for b in b8) for a in b32)
        for name, eng in (("fp32", e32), ("int8", e8)):
            words = [((w.bounding_box[1], w.bounding_box[0], w.bounding_box[3], w.bounding_box[2]), w.word)
                     for w in eng.run(rgb)]  # fmt: skip
            t = tally[name]
            t[0] += word_matches(words, gt)
            t[1] += len(words)
            t[2] += len(gt)
    f1 = {k: word_f1(*v) for k, v in tally.items()}
    return {
        "pages": pages,
        "tau": 0.0,
        "det_boxes_iou90": boxes_kept / max(boxes_fp32, 1),
        "fp32_boxes": boxes_fp32,
        "e2e": f1,
        "f1_drop_pt": 100 * (f1["fp32"]["f1"] - f1["int8"]["f1"]),
    }


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--fp32-dir", type=Path, default=MODEL_DIR)
    a.add_argument(
        "--install", action="store_true", help="copy into --fp32-dir if every gate passes"
    )
    args = a.parse_args(argv)
    INT8_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    det_b, rec_b = calibration(args.fp32_dir)
    for name, batches, ops in (("det", det_b, None), ("rec", rec_b, REC_OPS)):
        quantize(args.fp32_dir / f"{name}.onnx", INT8_DIR / f"{name}_int8.onnx", batches, ops)
        print(
            f"{name}_int8.onnx: {(INT8_DIR / f'{name}_int8.onnx').stat().st_size / 2**20:.1f} MB",
            flush=True,
        )
    for name in ("det", "rec"):  # the engine loads det_int8 + rec_int8 from one folder
        shutil.copy(args.fp32_dir / f"{name}.onnx", INT8_DIR / f"{name}.onnx")
    rec = rec_gate(args.fp32_dir / "rec.onnx", INT8_DIR / "rec_int8.onnx")
    print("recognizer agreement", json.dumps(rec), flush=True)
    page = page_gates(args.fp32_dir, INT8_DIR)
    print("pages", json.dumps(page), flush=True)
    checks = {
        "rec_agreement": rec["agree"] >= GATES["rec_agreement"] and rec["n"] >= GATES["min_crops"],
        "det_boxes_iou90": page["det_boxes_iou90"] >= GATES["det_boxes_iou90"],
        "f1_drop_pt": page["f1_drop_pt"] <= GATES["f1_drop_pt"],
    }
    report = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "fp32_sha256": {n: sha256(args.fp32_dir / f"{n}.onnx") for n in ("det", "rec")},
        "int8_sha256": {n: sha256(INT8_DIR / f"{n}_int8.onnx") for n in ("det", "rec")},
        "int8_mb": {n: round((INT8_DIR / f"{n}_int8.onnx").stat().st_size / 2**20, 1) for n in ("det", "rec")},
        "calibration": {"crops": N_CAL_CROPS, "pages": len(det_b), "sources": "synth + CORD train crops; synthetic + CORD train pages"},
        "rec": rec, "pages": page, "gates": GATES, "checks": checks, "pass": all(checks.values()),
        "seconds": round(time.perf_counter() - t0),
    }  # fmt: skip
    if args.install and report["pass"]:
        for n in ("det", "rec"):
            shutil.copy(INT8_DIR / f"{n}_int8.onnx", args.fp32_dir / f"{n}_int8.onnx")
        report["installed"] = str((args.fp32_dir).relative_to(ROOT).as_posix())
    REPORT.write_text(json.dumps(report, indent=2))
    ledger.sync()
    print("gate/int8:", "pass" if report["pass"] else "fail", json.dumps(checks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
