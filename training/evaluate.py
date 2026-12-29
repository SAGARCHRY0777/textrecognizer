"""Score a word recognizer on IIIT-5K validation, or on test once per model.

    python -m training.evaluate --model onnx:src/ocr_engine/models/rec.onnx
    python -m training.evaluate --model doctr:crnn_vgg16_bn
    python -m training.evaluate --model onnx:path.onnx --split test   # refused if already run or labels not reviewed

Writes results/eval/<split>_<tag>_<sha8>.json (metrics with 95% bootstrap CIs, CI and CS) and
<split>_<tag>_<sha8>_preds.jsonl (per-sample predictions, for paired comparisons). Test is scored on the
four nested views T0-T3 from data/test_views.json. ONNX models also get lexicon rows (ci lex50 / lex1k):
the word from the shuffled 50- or 1k-word IIIT lexicon with the highest CTC probability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

from ocr_engine import decode
from training import ledger, test_report
from training.data import DEFAULT_RAW, IMG_SUBDIR, OUT, ROOT
from training.metrics import ece, lexicon_decode, per_sample, score

RESULTS = ROOT / "results" / "eval"
TEST_LOG = ROOT / "results" / "test_runs.log"


def model_id(spec: str) -> tuple[str, str]:
    """(tag, content hash). ONNX: sha256 of the file. docTR zoo: arch + docTR version."""
    kind, _, ref = spec.partition(":")
    if kind == "onnx":
        digest = hashlib.sha256(Path(ref).read_bytes()).hexdigest()
    elif kind == "doctr":
        import doctr

        digest = hashlib.sha256(f"doctr:{ref}:{doctr.__version__}".encode()).hexdigest()
    else:
        raise SystemExit(f"--model must be onnx:<path> or doctr:<arch>, got {spec!r}")
    return re.sub(r"\W+", "_", f"{kind}_{Path(ref).stem}"), digest


def weights_digest(spec: str) -> str:
    """sha256 of the weights alone: per-tensor hashes (dtype, shape, bytes), sorted, so metadata,
    tensor names, a re-export or a docTR upgrade cannot make the same weights look like a new model.
    ONNX: the initializers only (export.py keeps every weight there; Constant nodes hold shapes and
    zero LSTM states that differ between exports of the same weights);
    docTR zoo: the pretrained state_dict."""
    kind, _, ref = spec.partition(":")
    if kind == "onnx":
        import onnx
        from onnx import numpy_helper

        arrays = [numpy_helper.to_array(t) for t in onnx.load(ref).graph.initializer]
    else:
        from doctr.models import recognition

        model = recognition.__dict__[ref](pretrained=True)
        arrays = [v.detach().cpu().numpy() for v in model.state_dict().values()]
    tensors = [
        hashlib.sha256(f"{a.dtype}{a.shape}".encode() + a.tobytes()).hexdigest() for a in arrays
    ]
    return hashlib.sha256("".join(sorted(tensors)).encode()).hexdigest()


def weights_of(spec: str) -> str:
    """Where the weights came from: "docTR pretrained" or the checkpoint export.py was given."""
    kind, _, ref = spec.partition(":")
    if kind != "onnx":
        return "docTR pretrained"
    import onnxruntime as ort

    meta = ort.InferenceSession(ref, providers=["CPUExecutionProvider"]).get_modelmeta()
    return json.loads(meta.custom_metadata_map.get("weights", '"unknown"'))


def predict(spec: str, crops: list[np.ndarray]) -> list[tuple[str, float]]:
    kind, _, ref = spec.partition(":")
    if kind == "onnx":
        import onnxruntime as ort

        from ocr_engine.recognizer import Recognizer

        return Recognizer(ref, ort.SessionOptions()).recognize(crops)
    from doctr.models import recognition_predictor

    return [(t, float(c)) for t, c in recognition_predictor(ref, pretrained=True)(crops)]


def lexicon_reads(spec: str, crops: list[np.ndarray], lexicons: dict, names: list[str]) -> dict:
    """{lex50, lex1k: [word per crop]}. Wide crops are scored whole (the engine splits >8:1 ones)."""
    import onnxruntime as ort

    from ocr_engine.recognizer import Recognizer

    rec = Recognizer(spec.partition(":")[2], ort.SessionOptions())
    logits = rec.logits(crops)
    return {
        key: lexicon_decode(logits, [lexicons[n][size] for n in names], rec.vocab)
        for key, size in (("lex50", "small"), ("lex1k", "medium"))
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    a = ap.parse_args(argv)

    tag, digest = model_id(a.model)
    if a.split == "test":
        if re.fullmatch(r"doctr:crnn_\w+", a.model):  # its ONNX export holds the same weights
            print("refused: score the ONNX export of this pretrained CRNN instead (same weights, one "
                  "look per model)", file=sys.stderr)  # fmt: skip
            return 1
        wdigest = weights_digest(a.model)
        lines = TEST_LOG.read_text().splitlines() if TEST_LOG.exists() else []
        hits = [ln for ln in lines if digest in ln.split() or wdigest in ln.split()]
        if hits:
            done = any("\tdone\t" in ln for ln in hits)
            why = (
                "was already scored on test"
                if done
                else (
                    "started a test run that never finished; if it printed no number, delete that line"
                    f" from {TEST_LOG.name} to run it again"
                )
            )
            print(f"refused: model {digest[:12]} {why}", file=sys.stderr)
            return 1
        try:  # the audited labels are frozen before the first look, and their sha logged with it
            labels_sha = test_report.frozen_labels_sha()
        except SystemExit as e:
            print(f"refused: {e}", file=sys.stderr)
            return 1
        earlier = {
            f.removeprefix("labels=")
            for ln in lines
            for f in ln.split("\t")
            if f.startswith("labels=")
        }
        if earlier - {
            labels_sha
        }:  # edited after another model's look: every model gets the same labels
            print(f"refused: the label review changed after an earlier test run ({TEST_LOG.name} logged "
                  f"{sorted(earlier)[0][:12]}, the file is now {labels_sha[:12]}); restore it", file=sys.stderr)  # fmt: skip
            return 1
        views = json.loads((OUT / "test_views.json").read_text())
        TEST_LOG.parent.mkdir(parents=True, exist_ok=True)
        with TEST_LOG.open("a") as f:  # before predicting: a crashed run still counts as a look
            f.write(
                f"{digest}\t{wdigest}\tstarted\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{a.model}"
                f"\tlabels={labels_sha}\n"
            )
    else:
        views = {"val": json.loads((OUT / "splits.json").read_text())["val"]}

    labels = {r["name"]: r for r in map(json.loads, (OUT / "labels.jsonl").open(encoding="utf-8"))}
    names = sorted(set().union(*views.values()))
    crops = [decode((a.raw / IMG_SUBDIR / n).read_bytes()) for n in names]
    t0 = time.perf_counter()
    preds = predict(a.model, crops)
    secs = time.perf_counter() - t0
    lex = {}
    if a.model.startswith("onnx:"):  # docTR zoo predictors hide their logits
        lex = lexicon_reads(a.model, crops, json.loads((OUT / "lexicons.json").read_text()), names)

    pos = {n: i for i, n in enumerate(names)}
    texts, conf = [p for p, _ in preds], np.array([c for _, c in preds])
    gts = [labels[n]["chars"] for n in names]
    # repo-relative, so result files (shipped) carry no user name or machine folders
    shown = a.model.replace(str(ROOT) + os.sep, "").replace(os.sep, "/")
    report = {"model": shown, "sha256": digest, "split": a.split, "seconds": round(secs, 2)}
    report["weights"] = weights_of(a.model)
    for view, members in views.items():
        idx = [pos[n] for n in members]
        out = {"n": len(idx)}
        for mode, cs in (("ci", False), ("cs", True)):
            ps = per_sample([texts[i] for i in idx], [gts[i] for i in idx], cs=cs)
            out[mode] = {k: [round(x, 4) for x in v] for k, v in score(ps).items()}
            out[mode]["ece"] = round(ece(conf[idx], ps["exact"]), 4)
        for key, words in lex.items():  # lexicons are upper-case: case-insensitive only
            ps = per_sample([words[i] for i in idx], [gts[i] for i in idx], cs=False)
            out["ci"][key] = [round(x, 4) for x in score(ps)["acc"]]
        report[view] = out

    if a.split == "test":  # before the numbers reach disk: a crash after this point is still a look
        with TEST_LOG.open("a") as f:
            f.write(f"{digest}\t{wdigest}\tdone\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{a.model}\n")
    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = RESULTS / f"{a.split}_{tag}_{digest[:8]}"  # one file per model: never overwritten
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2))
    with stem.with_name(stem.name + "_preds.jsonl").open("w", encoding="utf-8") as f:
        for n, (t, c) in zip(names, preds, strict=True):
            f.write(
                json.dumps({"name": n, "pred": t, "conf": round(c, 4)}, ensure_ascii=False) + "\n"
            )
    summary = {v: {m: report[v][m]["acc"][0] for m in ("ci", "cs")} for v in views}
    print(json.dumps({"model": a.model, "acc": summary, "seconds": report["seconds"]}))
    ledger.sync()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
