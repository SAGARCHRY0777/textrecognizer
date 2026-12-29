"""Word confidence: min over every CTC step (ours until 24 Dec) vs min over characters, each the
best step of its run (docTR 1.2's CTCPostProcessor, the engine's since). One engine pass per CORD dev
page and definition; each definition gets the tau rule (best end-to-end F1 on training.tau's grid),
then a page-clustered paired bootstrap of the F1 difference at the two picks. IIIT val crops:
precision / recall at tau, photo-clustered.    python results/experiments/scripts/confidence_def.py
-> results/experiments/confidence.json"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np  # noqa: E402

from ocr_engine import EngineConfig, OCREngine, decode  # noqa: E402
from ocr_engine import recognizer as R  # noqa: E402
from ocr_engine.engine import MODEL_DIR  # noqa: E402
from training import cord  # noqa: E402
from training.data import DEFAULT_RAW, IMG_SUBDIR, OUT, ROOT  # noqa: E402
from training.metrics import _ratio, cluster_ci, per_sample, word_matches  # noqa: E402
from training.tau import GRID  # noqa: E402
from training.test_report import TAU_METRICS  # noqa: E402


def step_min(logits, vocab):
    """The confidence before 24 Dec: the weakest max-class probability over all steps, blanks too."""
    probs = R.softmax(logits.astype(np.float32))
    out = []
    for seq, c in zip(probs.argmax(-1), probs.max(-1).min(-1), strict=True):
        keep = np.r_[True, seq[1:] != seq[:-1]] & (seq != len(vocab))
        out.append(("".join(vocab[i] for i in seq[keep]), float(c)))
    return out


DEFS = {"step_min": step_min, "char_min": R.ctc_greedy}
F1 = {
    "f1": lambda s: _ratio(2 * s["m"], s["np"] + s["ng"]),
    "precision": lambda s: _ratio(s["m"], s["np"]),
    "recall": lambda s: _ratio(s["m"], s["ng"]),
}
splits = json.loads((OUT / "splits.json").read_text())
names, group = splits["val"], splits["group_of"]
lab = {
    r["name"]: r["chars"] for r in map(json.loads, (OUT / "labels.jsonl").open(encoding="utf-8"))
}
crops = [decode((DEFAULT_RAW / IMG_SUBDIR / n).read_bytes()) for n in names]
dev = list(cord.dev_pages())
eng = OCREngine.load(MODEL_DIR, EngineConfig(tau=0.0, precision="fp32"))
pages, reads = {}, {}
for d, fn in DEFS.items():  # one clean pass each, so a wide crop takes the min of its own pieces
    R.ctc_greedy = fn
    pages[d] = [([((w.bounding_box[1], w.bounding_box[0], w.bounding_box[3], w.bounding_box[2]),
                   w.word, w.confidence) for w in eng.run(rgb)], gt) for _, rgb, gt in dev]  # fmt: skip
    reads[d] = eng.rec.recognize(crops)
R.ctc_greedy = DEFS["char_min"]


def cols(d, tau):
    c = {"m": [], "np": [], "ng": []}
    for words, gt in pages[d]:
        kept = [(b, t) for b, t, cf in words if cf >= tau]
        c["m"].append(word_matches(kept, gt)), c["np"].append(len(kept)), c["ng"].append(len(gt))
    return {k: np.array(v, float) for k, v in c.items()}


out, picks = {"pages": len(dev), "grid": GRID, "cord_dev": {}, "iiit_val": {}}, {}
for d in DEFS:
    curve = {
        t: {k: float(f({k2: v.sum() for k2, v in cols(d, t).items()})) for k, f in F1.items()}
        for t in GRID
    }
    picks[d] = max(GRID, key=lambda t: (curve[t]["f1"], -t))
    out["cord_dev"][d] = {"tau": picks[d], "at_tau": curve[picks[d]], "curve": curve}
diff = cluster_ci(
    cols("char_min", picks["char_min"]),
    np.arange(len(dev)),
    F1,
    ref=cols("step_min", picks["step_min"]),
)
out["cord_dev"]["char_minus_step"] = {k: [round(x, 4) for x in v] for k, v in diff.items()}
for d in DEFS:
    exact = per_sample([t for t, _ in reads[d]], [lab[n] for n in names])["exact"].astype(bool)
    kept = np.array([c for _, c in reads[d]]) >= picks[d]
    r = cluster_ci(
        {"kept": kept, "hit": exact & kept, "n": np.ones(len(names))},
        [group[n] for n in names],
        TAU_METRICS,
    )
    out["iiit_val"][d] = {"tau": picks[d], **{k: [round(x, 4) for x in v] for k, v in r.items()}}
(ROOT / "results" / "experiments" / "confidence.json").write_text(json.dumps(out, indent=1))
for k in ("cord_dev", "iiit_val"):
    print(k, json.dumps({d: v if k == "iiit_val" or d == "char_minus_step" else {"tau": v["tau"], **v["at_tau"]}
                         for d, v in out[k].items()}))  # fmt: skip
