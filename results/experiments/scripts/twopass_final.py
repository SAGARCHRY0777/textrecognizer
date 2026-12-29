"""Re-measure the shipped two-pass rule (detector.prob_map as is) on IIIT val + the small-page probes."""

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
import probe_canvas_cases as pc  # noqa: E402

from ocr_engine import EngineConfig, OCREngine, decode  # noqa: E402
from training.benchmark import synthetic_page  # noqa: E402

ROOT = HERE.parents[2]
IIIT = ROOT.parent / "data" / "IIIT5K-Word_V3.0" / "IIIT5K"  # the raw data, next to the repo


def ci(s):
    return "".join(c for c in s.lower() if c.isalnum())


eng = OCREngine.load(config=EngineConfig(tau=0.0))  # run before the JSON cut existed (tau 0)
labels = {}
for line in (ROOT / "data/labels.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    labels[r["name"]] = r.get("chars") or r["gt"]
val = json.loads((ROOT / "data/splits.json").read_text())["val"]
t0 = time.perf_counter()
n_ci = n_strict = 0
for n in val:
    j = "".join(w.word for w in eng.run(decode((IIIT / n).read_bytes())))
    n_ci += ci(j) == ci(labels[n])
    n_strict += j.upper() == labels[n].upper()
pages = pc.small_cases()
rec = {name: round(pc.recall(eng.run(img), gt), 3) for name, (img, gt) in pages}
big = {
    "invoice": len(eng.run(decode((ROOT / "tests/pages/synthetic_invoice.png").read_bytes()))),
    "dense": len(eng.run(synthetic_page())),
}
out = {
    "rule": "native, then up to x2 (gain=min(2,1024/h,1024/w), skipped below 1.2) if median box h<14 or no box",
    "iiit_val_n": len(val),
    "iiit_val_ci_exact": round(n_ci / len(val), 4),
    "iiit_val_strict_exact": round(n_strict / len(val), 4),
    "small_page_recall": rec,
    "small_page_mean": round(float(np.mean(list(rec.values()))), 3),
    "big_page_words": big,
    "seconds": round(time.perf_counter() - t0, 1),
}
(ROOT / "results/experiments/twopass_final.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
