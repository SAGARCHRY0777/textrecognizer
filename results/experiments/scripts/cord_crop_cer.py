"""CORD dev crop CER of every recognizer the ship rule compared (pretrained and IIIT fine-tuned):
reads of the 2,088 packed cord_dev crops through each ONNX export, CharsetAdapter case-insensitive
(as d_rule.py), photo-clustered paired bootstrap against the shipped model. Reported, never used to
choose.    python results/experiments/scripts/cord_crop_cer.py -> results/experiments/cord_crop_cer.json"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np  # noqa: E402

from ocr_engine.engine import MODEL_DIR  # noqa: E402
from training.data import ROOT, onnx_reads  # noqa: E402
from training.metrics import SUM_METRICS, cluster_ci, per_sample, sum_columns  # noqa: E402
from training.pack import PACKED, check_packed  # noqa: E402

check_packed("cord_dev")
x = np.load(PACKED / "cord_dev_x.npy", mmap_mode="r")
y = [str(t) for t in np.load(PACKED / "cord_dev_y.npy")]
photo = [
    s.rsplit("/", 1)[0] for s in json.loads((PACKED / "cord_dev_meta.json").read_text())["source"]
]
sel = json.loads((ROOT / "results" / "selection.json").read_text())["models"]
ref = sum_columns(per_sample(onnx_reads(x, MODEL_DIR / "rec.onnx"), y))
cer = {"cer": SUM_METRICS["cer"]}
out = {"data": f"cord_dev, {len(y)} crops from {len(set(photo))} photos", "metric": "CER, case-insensitive alphanumerics",
       "ref": "shipped src/ocr_engine/models/rec.onnx", "models": {}}  # fmt: skip
for name, r in sorted(sel.items()):
    cols = sum_columns(per_sample(onnx_reads(x, ROOT / r["onnx"]), y))
    out["models"][name] = {"onnx": r["onnx"], "cer": cluster_ci(cols, photo, cer)["cer"],
                           "minus_shipped": cluster_ci(cols, photo, cer, ref=ref)["cer"]}  # fmt: skip
    print(name, [round(100 * v, 2) for v in out["models"][name]["cer"]],
          [round(100 * v, 2) for v in out["models"][name]["minus_shipped"]], flush=True)  # fmt: skip
(ROOT / "results" / "experiments" / "cord_crop_cer.json").write_text(json.dumps(out, indent=1))
