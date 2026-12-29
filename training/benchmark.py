"""CPU latency + peak memory of the full CLI path (OCR + redaction).

    python -m training.benchmark                    # synthetic 1700x2200 page, default threads
    python -m training.benchmark --threads 1 --page tests/pages/synthetic_invoice.png
    python -m training.benchmark --model-dir data/models/pretrained_crnn_vgg16_bn   # det.onnx + rec.onnx
    python -m training.benchmark --page tests/pages/typical_invoice.png --window quiet  # the run that decides the vgg16 switch

One configuration per process, so peak RSS belongs to that configuration. Appends a row to
results/bench.csv. Gate: p95 <= 1.0 s/page and peak RSS <= 1 GB.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from ocr_engine import EngineConfig, OCREngine, decode
from ocr_engine.engine import MODEL_DIR

WORDS = [
    "Invoice",
    "No.",
    "2026-0457",
    "Date",
    "23/12/2026",
    "Total",
    "Due",
    "Qty",
    "Rate",
    "Amount",
    "GST",
    "18%",
    "INR",
    "1,250.00",
    "Paid",
    "Bank",
    "IFSC",
    "Account",
]


def synthetic_page(h: int = 2200, w: int = 1700, seed: int = 0) -> np.ndarray:
    """Letter page at 200 dpi: ~45 lines of 10-12 pt-like Hershey text (cap height ~20 px)."""
    rng = np.random.default_rng(seed)
    page = np.full((h, w, 3), 255, np.uint8)
    for y in range(120, h - 80, 46):
        x = 100
        while True:
            word = str(rng.choice(WORDS))
            (tw, _), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            if x + tw > w - 100:
                break
            cv2.putText(
                page, word, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA
            )
            x += tw + 24
    return page


def typical_invoice(seed: int = 0) -> np.ndarray:
    """The latency gate page: a 1700x2200 (letter, 200 dpi) invoice of about 250 words, laid out as
    invoices are (header, parties, an 18-row item table, totals, bank details, terms).
    Written once to tests/pages/typical_invoice.png:
        python -c "import cv2; from training.benchmark import typical_invoice as t; cv2.imwrite('tests/pages/typical_invoice.png', t()[..., ::-1])"
    """
    rng = np.random.default_rng(seed)
    page = np.full((2200, 1700, 3), 255, np.uint8)

    def put(text: str, x: int, y: int, size: float = 0.8, bold: int = 2) -> None:
        cv2.putText(
            page, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (25, 25, 25), bold, cv2.LINE_AA
        )

    put("TAX INVOICE", 100, 150, 1.6, 4)
    for i, s in enumerate(
        [
            "Northwind Office Supplies Pvt. Ltd.",
            "41 Lake View Road, Pune 411001",
            "GSTIN 27ABCDE1234F1Z5",
            "accounts@northwind.example",
        ]
    ):
        put(s, 100, 220 + 38 * i, 0.75)
    for i, s in enumerate(
        ["Invoice No. INV-2026-0418", "Date 12/12/2026", "Due 11/01/2027", "PO 7741-B"]
    ):
        put(s, 1120, 220 + 38 * i, 0.75)
    for col, head, lines in [
        (100, "Bill To", ["Riverside Clinic LLP", "8 Station Road", "Mumbai 400001"]),
        (900, "Ship To", ["Riverside Clinic Store", "Unit 3, Dock Lane", "Thane 400601"]),
    ]:
        put(head, col, 430, 0.85, 3)
        for i, s in enumerate(lines):
            put(s, col, 470 + 36 * i, 0.75)
    cols = [100, 170, 820, 980, 1110, 1330]
    for x, s in zip(cols, ["No.", "Description", "HSN", "Qty", "Rate", "Amount"], strict=True):
        put(s, x, 640, 0.8, 3)
    cv2.line(page, (100, 655), (1600, 655), (60, 60, 60), 2)
    items = ["A4 copier paper", "Blue ball pens", "Stapler heavy duty", "Box files", "Printer toner black",
             "Whiteboard markers", "Desk organiser tray", "Sticky notes pack", "Envelopes C4 brown",
             "Archive boxes", "Glue sticks", "Scissors steel", "Highlighter set", "Paper clips large",
             "Notebook ruled A5", "Calculator basic", "Label roll white", "Cable ties pack"]  # fmt: skip
    subtotal = 0.0
    for i, item in enumerate(items):
        y = 700 + 44 * i
        qty, rate = (
            int(rng.integers(1, 40)),
            float(rng.integers(20, 900)) + 0.5 * int(rng.integers(0, 2)),
        )
        subtotal += qty * rate
        for x, s in zip(
            cols,
            [f"{i + 1}.", item, str(4800 + 17 * i), str(qty), f"{rate:,.2f}", f"{qty * rate:,.2f}"],
            strict=True,
        ):
            put(s, x, y, 0.75)
    y = 700 + 44 * len(items) + 30
    tax = round(subtotal * 0.09, 2)
    for i, (k, v) in enumerate(
        [
            ("Subtotal", subtotal),
            ("CGST 9%", tax),
            ("SGST 9%", tax),
            ("Total Rs.", subtotal + 2 * tax),
        ]
    ):
        put(k, 1110, y + 42 * i, 0.8, 3 if k.startswith("Total") else 2)
        put(f"{v:,.2f}", 1330, y + 42 * i, 0.8, 3 if k.startswith("Total") else 2)
    y += 220
    for i, s in enumerate(["Bank: State Bank, Pune Main Branch", "Account 3920 1177 4410", "IFSC SBIN0001234",
                           "Terms: payment due within 30 days of the invoice date.",
                           "Late payments carry interest at 1.5% per month.", "Thank you for your business!"]):  # fmt: skip
        put(s, 100, y + 40 * i, 0.75)
    return page


def peak_rss_mb() -> float:
    import psutil

    mi = psutil.Process().memory_info()
    if hasattr(mi, "peak_wset"):  # Windows: true peak working set
        return mi.peak_wset / 2**20
    import resource  # Linux/macOS: ru_maxrss is KiB on Linux, bytes on macOS

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 1024


def cpu_info() -> dict:
    name, vnni = platform.processor(), "not detected"
    if sys.platform == "win32":
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        )
        name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    elif Path("/proc/cpuinfo").exists():
        text = Path("/proc/cpuinfo").read_text()
        name = next(
            (
                ln.split(":", 1)[1].strip()
                for ln in text.splitlines()
                if ln.startswith("model name")
            ),
            name,
        )
        flags = {
            f
            for ln in text.splitlines()
            if ln.startswith("flags")
            for f in ln.split(":", 1)[1].split()
        }
        vnni = ",".join(sorted(flags & {"avx512_vnni", "avx_vnni"})) or "none"
    from numpy._core._multiarray_umath import __cpu_features__ as feat

    if vnni == "not detected" and feat.get("AVX512VNNI"):
        vnni = "avx512_vnni"
    # Note: AVX-VNNI (non-AVX-512) is invisible to numpy on Windows; the CPU name settles it.
    return {"cpu": name, "vnni": vnni, "logical_cpus": os.cpu_count()}


def add_row(path: Path, row: dict) -> None:
    """Append row to the CSV under the union of old and new columns (appending under an older
    header would shift them); written to a temp file and swapped in, so a crash loses nothing."""
    old = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            old = list(csv.DictReader(f))
    cols = list(dict.fromkeys([*row, *(k for r in old for k in r if k)]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=cols, restval="", extrasaction="ignore"
        )  # None key: stray cells
        w.writeheader()
        w.writerows([*old, row])
    os.replace(tmp, path)
    # Note: two benchmarks writing one CSV at once can lose a row; one run per window by design


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--page", type=Path, help="image to time (default: synthetic 1700x2200 page)")
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--precision", choices=("fp32", "int8"), default="fp32")
    ap.add_argument(
        "--window",
        default="",
        help="label of the measuring window; 'quiet' (user paused other jobs) decides the vgg16 switch",
    )
    ap.add_argument(
        "--model-dir", type=Path, default=MODEL_DIR, help="folder with det.onnx + rec.onnx"
    )
    ap.add_argument("--out", type=Path, default=Path("results/bench.csv"))
    a = ap.parse_args(argv)

    rgb = decode(a.page.read_bytes()) if a.page else synthetic_page()
    t0 = time.perf_counter()
    engine = OCREngine.load(a.model_dir, EngineConfig(threads=a.threads, precision=a.precision))
    load_s = time.perf_counter() - t0
    sfx = "_int8" if a.precision == "int8" else ""
    sha8 = lambda n: hashlib.sha256((a.model_dir / f"{n}{sfx}.onnx").read_bytes()).hexdigest()[:8]  # noqa: E731
    arch = json.loads(engine.rec.session.get_modelmeta().custom_metadata_map["arch"])
    rec_id = f"{arch} {sha8('rec')} det {sha8('det')}"  # which models were timed
    print(
        f"timing {rec_id} on {a.page or 'synthetic_1700x2200'}: {a.warmup} warm-up + {a.runs} runs",
        flush=True,
    )
    for _ in range(a.warmup):
        engine.process(rgb)
    times = []
    for _ in range(a.runs):
        t = time.perf_counter()
        words, _ = engine.process(rgb)
        times.append(time.perf_counter() - t)
    t = np.array(times)
    row = {
        **cpu_info(),
        "page": str(a.page or "synthetic_1700x2200"),
        "hw": f"{rgb.shape[0]}x{rgb.shape[1]}",
        "words": len(words),
        "precision": a.precision,
        "rec": rec_id,
        "window": a.window,
        "threads": a.threads or "default",
        "runs": a.runs,
        "load_s": round(load_s, 3),
        "p50_s": round(float(np.percentile(t, 50)), 4),
        "p95_s": round(float(np.percentile(t, 95)), 4),
        "mean_s": round(float(t.mean()), 4),
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }
    row["gate_pass"] = row["p95_s"] <= 1.0 and row["peak_rss_mb"] <= 1024
    print(json.dumps(row, indent=2))
    add_row(a.out, row)
    from training import ledger

    ledger.sync()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
