"""Independent redaction check with Tesseract on CORD test.

    python -m training.residual          # results/redaction_residual.json

residual = ground-truth words of >= 3 characters that Tesseract re-reads on the redacted page
(similarity >= 0.8 to one of its tokens) / those it read on the original. Gate: <= 1%. Tesseract is
a different method from our detector, so it sees what our own verify pass is blind to. It also
re-reads the tests/pages/ pages, where no word of >= 3 alphanumerics it read before may survive.
Tesseract is a dev-only tool (Apache-2.0): TESSERACT=path, else PATH, else the Windows default.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from ocr_engine import EngineConfig, OCREngine, decode, encode_png
from ocr_engine.engine import MODEL_DIR
from training import cord, ledger
from training.data import ROOT
from training.quantize import sha256

REPORT = ROOT / "results" / "redaction_residual.json"
TAU = ROOT / "results" / "tau.json"
SIM, MIN_LEN = 0.8, 3


def tesseract_exe() -> str:
    exe = os.environ.get("TESSERACT") or shutil.which("tesseract")
    return exe or r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def tesseract(rgb, exe: str) -> list[str]:
    """Tokens Tesseract reads (sparse-text mode: it looks for text anywhere on the page)."""
    out = subprocess.run(
        [exe, "stdin", "stdout", "--psm", "11", "-l", "eng"],
        input=encode_png(rgb), capture_output=True, check=True,
    )  # fmt: skip
    return out.stdout.decode("utf-8", "replace").split()


def near(word: str, tokens: list[str]) -> bool:
    return bool(tokens) and process.extractOne(
        word.lower(), [t.lower() for t in tokens], scorer=Levenshtein.normalized_similarity,
        score_cutoff=SIM,
    ) is not None  # fmt: skip


def page(eng: OCREngine, rgb, gt_words: list[str], exe: str) -> dict:
    red = eng.redact(rgb)
    before, after = tesseract(rgb, exe), tesseract(red, exe)
    seen = [w for w in gt_words if near(w, before)]
    return {"gt": len(gt_words), "seen": len(seen), "left": [w for w in seen if near(w, after)]}


def main() -> int:
    t0, exe = time.perf_counter(), tesseract_exe()
    version = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout
    version = version.splitlines()[0]
    eng = OCREngine.load(MODEL_DIR, EngineConfig(precision="fp32"))
    n_gt = n_seen = 0
    left = []
    for gt, data in cord.rows("test"):
        rgb = decode(data)
        words = [t for _, t in cord.boxes(gt, rgb.shape[:2]) if len(t.strip()) >= MIN_LEN]
        r = page(eng, rgb, words, exe)
        n_gt, n_seen = n_gt + r["gt"], n_seen + r["seen"]
        left += [{"image": gt["meta"]["image_id"], "word": w} for w in r["left"]]
    samples = {}
    for p in sorted((ROOT / "tests" / "pages").glob("*.png")):
        if p.stem.endswith("_redacted"):
            continue
        rgb = decode(p.read_bytes())
        before = [t for t in tesseract(rgb, exe) if sum(c.isalnum() for c in t) >= MIN_LEN]
        r = page(eng, rgb, before, exe)
        samples[p.name] = {"tesseract_words": r["seen"], "left": r["left"]}
    report = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "tesseract": version, "psm": 11,
        "cord_test": {"gt_words": n_gt, "tesseract_read": n_seen, "left": len(left),
                      "residual_pct": round(100 * len(left) / max(n_seen, 1), 3), "examples": left[:50]},
        "samples": samples, "models_sha256": {n: sha256(MODEL_DIR / f"{n}.onnx") for n in ("det", "rec")},
        "engine": ledger.engine_fingerprint(),
        "tau_json_sha256": sha256(TAU) if TAU.exists() else None,  # tau frozen before CORD test
        "seconds": round(time.perf_counter() - t0),
    }  # fmt: skip
    REPORT.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report["cord_test"].items() if k != "examples"}))
    print(json.dumps({k: len(v["left"]) for k, v in samples.items()}))
    ledger.sync()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
