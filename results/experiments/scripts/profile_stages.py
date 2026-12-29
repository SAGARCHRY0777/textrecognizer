"""Where a page's time goes: engine.process() split by phase (read / redact / verify) and call."""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import ocr_engine.engine as E  # noqa: E402
from ocr_engine import EngineConfig, OCREngine, decode  # noqa: E402
from training.benchmark import synthetic_page  # noqa: E402

eng = OCREngine.load(config=EngineConfig(tau=0.0))  # run before the JSON cut existed (tau 0)
acc, phase = defaultdict(float), ["read"]


def timed(name, fn):
    def wrap(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            acc[(phase[-1], name)] += time.perf_counter() - t

    return wrap


def in_phase(name, fn):
    def wrap(*a, **k):
        phase.append(name)
        try:
            return fn(*a, **k)
        finally:
            phase.pop()

    return wrap


eng._view = timed("preprocess (scale)", eng._view)
eng.det.prob_map = timed("detector (DBNet ONNX)", eng.det.prob_map)
eng.det.boxes = timed("boxes (DB post-process)", eng.det.boxes)
eng.rec.recognize = timed("recognizer (CRNN ONNX + CTC)", eng.rec.recognize)
E.inpaint_regions = timed("inpaint (TELEA)", E.inpaint_regions)
E.fill_regions = timed("fill fallback", E.fill_regions)
eng._redact = in_phase("redact", eng._redact)
eng._residual = in_phase("verify", eng._residual)

pages = {"invoice (28 words)": decode((ROOT / "tests/pages/synthetic_invoice.png").read_bytes()),
         "dense (648 words)": synthetic_page()}  # fmt: skip
out = {}
for name, rgb in pages.items():
    for _ in range(2):
        eng.process(rgb)
    acc.clear()
    runs, t0 = 5, time.perf_counter()
    for _ in range(runs):
        eng.process(rgb)
    total = (time.perf_counter() - t0) / runs
    stages = {f"{p}: {n}": round(1000 * v / runs, 1) for (p, n), v in sorted(acc.items())}
    out[name] = {"total_ms": round(1000 * total, 1), "hw": list(rgb.shape[:2]), "stages_ms": stages,
                 "other_ms": round(1000 * total - sum(stages.values()), 1)}  # fmt: skip
(ROOT / "results/experiments/profile.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
