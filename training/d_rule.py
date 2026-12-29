"""Rule D, fixed on 25 Dec before any D run was trained: may a recognizer fine-tuned WITHOUT IIIT-5K
(own synthetic words + CORD train crops on docTR's Apache-2.0 weights, so licence-clean) replace the
shipped pretrained docTR mobilenet?

    python -m training.train crnn_mobilenet_v3_large --no-iiit --replay synth,cord_train \
        --punct-val cord_dev --seed N --name d_mbv3_sN          # N = 0, 1, 2
    python -m training.d_rule                                    # -> results/d_rule.json

Each seed is exported to data/models/d_mbv3_sN/ (the shipped det.onnx beside it) and compared with
the shipped model on the same samples; 95% CIs from 10k resamples of whole photos (IIIT: split groups):
1. CORD dev crops (2,088): CER (CharsetAdapter, case-insensitive) lower, the CI of the difference < 0.
2. IIIT val (400 crops): CER at most 0.5 pt worse (upper CI bound of the difference <= +0.5 pt).
3. CORD dev pages: end-to-end word F1 (IoU 0.5, exact text) higher, CI of the difference > 0; each
   model at its own tau, picked by training/tau.py's grid and tie rule.
4. cord_dev punctuation recall at most 2 pt below the shipped model's (the training gate).
D ships only if all three seeds pass all four; then seed 0 ships (named now, so no seed is picked on
these numbers), and tau, golden, residual, benchmark, CORD test (a new model) and IIIT test follow.
Bias: IIIT val picks each checkpoint, so 2 is optimistic; tau is tuned in-sample on CORD dev for both
models alike; cord_dev was the punctuation monitor of the 24 Dec recipe ablations.
"""

from __future__ import annotations

import json
import shutil
import time

import numpy as np

from ocr_engine import EngineConfig, OCREngine
from ocr_engine.engine import MODEL_DIR
from training import cord, cord_eval, ledger
from training import tau as tau_rule
from training.data import OUT, ROOT, onnx_reads
from training.metrics import (
    SUM_METRICS,
    cluster_ci,
    per_sample,
    punct_precision,
    punct_recall,
    sum_columns,
)
from training.pack import PACKED, check_packed
from training.ship_rule import MOBILENET, PUNCT_DROP_PT, to_onnx, val

SEEDS, SHIP_SEED = (0, 1, 2), 0
IIIT_MARGIN = 0.005  # CER, as a fraction
REPORT = ROOT / "results" / "d_rule.json"
CER = {"cer": SUM_METRICS["cer"]}


def checks(crop_cer, iiit_cer, e2e_f1, punct_drop_pt) -> dict[str, bool]:
    """The four conditions; each CI is (difference, lo, hi) of D minus shipped."""
    return {
        "cord_crop_cer_lower": crop_cer[2] < 0,
        "iiit_val_cer_within_0.5pt": iiit_cer[2] <= IIIT_MARGIN,
        "cord_e2e_f1_higher": e2e_f1[1] > 0,
        f"punct_recall_drop_le_{PUNCT_DROP_PT}pt": punct_drop_pt <= PUNCT_DROP_PT,
    }


def export(seed: int):
    name = f"d_mbv3_s{seed}"
    ckpt = ROOT / "runs" / name / "best.pt"
    if not ckpt.exists():
        raise SystemExit(
            f"{ckpt} is missing: train it first (the command is in training/d_rule.py's docstring)"
        )
    rec = to_onnx(name, MOBILENET, ckpt)
    shutil.copyfile(MODEL_DIR / "det.onnx", rec.parent / "det.onnx")
    return rec.parent


def measure(model_dir, cord_x, cord_y) -> dict:
    rec = model_dir / "rec.onnx"
    iiit, _, names = val(rec)
    reads = onnx_reads(cord_x, rec)
    eng = OCREngine.load(model_dir, EngineConfig(tau=0.0, precision="fp32"))
    pages = []
    for _, rgb, gt in cord.dev_pages():
        words = [((w.bounding_box[1], w.bounding_box[0], w.bounding_box[3], w.bounding_box[2]),
                  w.word, w.confidence) for w in eng.run(rgb)]  # fmt: skip
        pages.append((words, gt))
    tau = tau_rule.best(tau_rule.sweep(pages))["tau"]
    m, n_pred = zip(*(cord_eval.page_counts(w, g, tau)["e2e_exact"] for w, g in pages), strict=True)
    e2e = {"m": np.array(m, float), "np": np.array(n_pred, float)}
    e2e["ng"] = np.array([len(g) for _, g in pages], float)
    return {"iiit": iiit, "names": names, "reads": reads, "crops": per_sample(reads, cord_y),
            "tau": tau, "e2e": e2e}  # fmt: skip


def main() -> int:
    t0 = time.perf_counter()
    check_packed("cord_dev")  # x, y and meta from one packing run, before an hour of work
    cord_x = np.load(PACKED / "cord_dev_x.npy", mmap_mode="r")
    cord_y = [str(t) for t in np.load(PACKED / "cord_dev_y.npy")]
    photo = [s.rsplit("/", 1)[0] for s in json.loads((PACKED / "cord_dev_meta.json").read_text())["source"]]  # fmt: skip
    group = json.loads((OUT / "splits.json").read_text())["group_of"]
    dirs = {seed: export(seed) for seed in SEEDS}  # every checkpoint exists before the slow part
    base = measure(MODEL_DIR, cord_x, cord_y)
    pages = np.arange(len(base["e2e"]["m"]))
    f1 = {"f1": cord_eval.PRF["f1"]}
    out = {"shipped": {"tau": base["tau"], "punct_recall": punct_recall(base["reads"], cord_y),
                       "e2e_f1": float(cord_eval.PRF["f1"]({k: v.sum() for k, v in base["e2e"].items()}))},
           "seeds": {}}  # fmt: skip
    for seed, d in dirs.items():
        m = measure(d, cord_x, cord_y)
        if m["names"] != base["names"]:
            raise SystemExit("IIIT val predictions of the two models cover different crops")
        crop = cluster_ci(sum_columns(m["crops"]), photo, CER, ref=sum_columns(base["crops"]))[
            "cer"
        ]
        iiit = cluster_ci(sum_columns(m["iiit"]), [group[n] for n in m["names"]], CER,
                          ref=sum_columns(base["iiit"]))["cer"]  # fmt: skip
        e2e = cluster_ci(m["e2e"], pages, f1, ref=base["e2e"])["f1"]
        drop = 100 * (out["shipped"]["punct_recall"] - punct_recall(m["reads"], cord_y))
        c = checks(crop, iiit, e2e, drop)
        out["seeds"][seed] = {
            "onnx": (d / "rec.onnx").relative_to(ROOT).as_posix(), "tau": m["tau"],
            "minus_shipped": {"cord_crop_cer": crop, "iiit_val_cer": iiit, "cord_e2e_f1": e2e,
                              "punct_recall_pt": -drop},
            "punct_precision": punct_precision(m["reads"], cord_y), "checks": c, "pass": all(c.values()),
        }  # fmt: skip
        print(seed, json.dumps(out["seeds"][seed]["minus_shipped"]), c, flush=True)
    ok = all(s["pass"] for s in out["seeds"].values())
    out |= {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "rule": __doc__.split("\n\n", 2)[2].strip(),
        "pass": ok, "seconds": round(time.perf_counter() - t0),
        "decision": f"pass: ship d_mbv3_s{SHIP_SEED} (licence-clean)" if ok
        else "fail: keep the shipped pretrained docTR mobilenet",
    }  # fmt: skip
    REPORT.write_text(json.dumps(out, indent=1))
    print(out["decision"])
    ledger.sync()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
