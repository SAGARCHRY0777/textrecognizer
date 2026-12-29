"""Ship rule (rules 1 and 2, fixed before training): which recognizer ships. Writes results/selection.json, which the
ledger turns into gate/ship-rule.

    python -m training.ship_rule

1. Every finished recipe run (ledger train rows with candidate=True) and each architecture's pretrained
   weights are exported to data/models/<name>/rec.onnx (the shipped models are not touched) and scored
   on IIIT val by evaluate.py: the engine's path (wide crops split), not the train-time CER.
2. Rule 1 (+ the punctuation gate): a fine-tuned run is eligible only if its val CER beats its own
   architecture's pretrained model with a paired-bootstrap 95% CI that excludes 0, and its cord_dev
   punctuation recall is at most 2 pt below that pretrained model's.
3. Rule 2, among eligible runs only: mobilenet, unless vgg16's val CER beats the mobilenet seed mean (≥2
   seeds) by more than the seed range AND the paired CI of that difference excludes 0 AND a vgg16 run
   is eligible. The chosen architecture's lowest-CER eligible run ships; if none is eligible, the
   pinned pretrained docTR mobilenet ships (data/models/rec_pretrained.onnx).

Bias: the same 400 val crops chose the recipe and each run's checkpoint, so the paired CI
is optimistic. A fail stays a fail; a pass would need confirming on data no choice was made on.
Reported, never used to select: punctuation precision on cord_dev, CPU seconds on val, edits on wide crops.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ocr_engine.engine import MODEL_DIR
from ocr_engine.recognizer import CRITICAL_AR
from training import evaluate, ledger
from training.data import OUT, ROOT, onnx_reads, pinned_rec
from training.export import export_rec, load_rec, parity
from training.metrics import METRICS, paired_diff, per_sample, punct_precision, punct_recall
from training.pack import PACKED

MOBILENET, VGG = "crnn_mobilenet_v3_large", "crnn_vgg16_bn"
SELECTION = ROOT / "results" / "selection.json"
PUNCT_DROP_PT = 2  # punctuation gate: punctuation recall may drop at most this much


def to_onnx(name: str, arch: str, ckpt: Path | None) -> Path:
    """The pinned pretrained mobilenet as is; anything else exported to data/models/<name>/."""
    if arch == MOBILENET and ckpt is None:
        return pinned_rec()
    out = OUT / "models" / name
    out.mkdir(parents=True, exist_ok=True)
    rec = load_rec(arch, ckpt)
    path = export_rec(rec, arch, ckpt, out)
    gap = parity(rec, path, torch.rand((16, *rec.cfg["input_shape"])))
    if gap > 1e-3:
        raise SystemExit(f"{name}: export parity {gap:.2e} > 1e-3")
    return path


def val(path: Path) -> tuple[dict, float, list[str]]:
    """Per-sample CI counts on IIIT val from evaluate.py's own predictions file, and its CPU seconds."""
    spec = f"onnx:{path.resolve().relative_to(ROOT).as_posix()}"  # no machine path in eval files
    tag, digest = evaluate.model_id(spec)
    stem = evaluate.RESULTS / f"val_{tag}_{digest[:8]}"
    done = stem.with_suffix(".json")
    code = max(
        (ROOT / "src" / "ocr_engine" / f).stat().st_mtime
        for f in ("recognizer.py", "preprocess.py")
    )
    if (
        not done.exists() or done.stat().st_mtime < code
    ):  # older reads would not compare like with like
        evaluate.main(["--model", spec])
    with stem.with_name(stem.name + "_preds.jsonl").open(encoding="utf-8") as f:
        preds = {r["name"]: r["pred"] for r in map(json.loads, f)}
    with (OUT / "labels.jsonl").open(encoding="utf-8") as f:
        labels = {r["name"]: r["chars"] for r in map(json.loads, f)}
    names = sorted(preds)
    if names != sorted(json.loads((OUT / "splits.json").read_text())["val"]):
        raise SystemExit(
            f"{stem.name}: predictions are not the current val split; delete it and re-run"
        )
    secs = json.loads(stem.with_suffix(".json").read_text())["seconds"]
    return per_sample([preds[n] for n in names], [labels[n] for n in names]), secs, names


def wide_mask(names: list[str]) -> np.ndarray:
    """Crops wider than CRITICAL_AR: the engine reads them in 6:1 pieces, train.py squeezes them (audit
    4 #10), so a fine-tune can look better in training and worse through the engine on these alone."""
    with (OUT / "manifest.csv").open(encoding="utf-8") as f:
        wh = {r["name"]: int(r["w"]) / int(r["h"]) for r in csv.DictReader(f)}
    return np.array([wh[n] > CRITICAL_AR for n in names])


def mean_ps(ps: list[dict]) -> dict:
    """Per-sample counts averaged over seeds: CER of the result = the seed mean's CER, paired."""
    return {k: np.mean([p[k] for p in ps], axis=0) for k in ps[0]}


def cer(ps: dict) -> float:
    return float(METRICS["cer"](ps))


def decide(res: dict, ps: dict) -> tuple[str, str, dict | None, str]:
    """(architecture, model that ships, rule-2 numbers, decision text). Adds minus_pretrained_cer,
    punct_drop_pt and eligible to every trained entry of res; ps holds each model's per-sample val counts.
    Rule 1 first, then rule 2 picks among the runs that passed it (never the other way round)."""
    arches = sorted({r["arch"] for r in res.values()})
    for (
        name,
        r,
    ) in res.items():  # rule 1 + punctuation gate: beat your own pretrained model, keep punctuation
        if r["trained"]:
            base = f"pretrained_{r['arch']}"
            d = [float(v) for v in paired_diff(ps[name], ps[base], "cer")]
            drop = 100 * (res[base]["cord_dev_punct_recall"] - r["cord_dev_punct_recall"])
            r["minus_pretrained_cer"], r["punct_drop_pt"] = d, drop
            r["eligible"] = d[2] < 0 and drop <= PUNCT_DROP_PT

    seeds = {a: [n for n, r in res.items() if r["trained"] and r["arch"] == a] for a in arches}
    rule4 = None
    if len(seeds.get(MOBILENET, [])) >= 2 and seeds.get(VGG):  # rule 2: a seed range needs ≥2 seeds
        mb = [res[n]["val_cer"] for n in seeds[MOBILENET]]
        d = [float(v) for v in paired_diff(mean_ps([ps[n] for n in seeds[VGG]]),
                                           mean_ps([ps[n] for n in seeds[MOBILENET]]), "cer")]  # fmt: skip
        rule4 = {"mobilenet_seed_mean_cer": float(np.mean(mb)), "mobilenet_seed_range": max(mb) - min(mb),
                 "vgg16_minus_mobilenet_mean_cer": d}  # fmt: skip
        rule4["vgg16_wins"] = -d[0] > rule4["mobilenet_seed_range"] and d[2] < 0
    ok = {
        a: sorted((n for n in s if res[n]["eligible"]), key=lambda n: res[n]["val_cer"])
        for a, s in seeds.items()
    }
    arch = VGG if rule4 and rule4["vgg16_wins"] and ok.get(VGG) else MOBILENET
    ship = ok[arch][0] if ok.get(arch) else f"pretrained_{MOBILENET}"
    decision = (
        f"pass: ship {ship} ({arch.removeprefix('crnn_')}; beats its pretrained model, CI excludes 0); "
        "confirm on unseen data"
        if ok.get(arch)
        else "fail: ship the pretrained docTR mobilenet; "
        + (
            f"{', '.join(n for a in ok.values() for n in a)} passed rule 1 but rule 2 did not pick vgg16 "
            "(it needs ≥2 mobilenet seeds and a win beyond their range)"
            if any(ok.values())
            else "no fine-tuned run beat its own pretrained model with a paired 95% CI excluding 0 "
            f"and punctuation recall within {PUNCT_DROP_PT} pt"
        )
    )
    return arch, ship, rule4, decision


def main() -> int:
    rows = ledger.latest().values()
    runs = ledger.candidates(rows)
    if gone := sorted(
        {r["id"].split("/", 1)[1] for r in rows if r["kind"] == "train" and r.get("candidate")}
        - set(runs)
    ):
        print("skipped, checkpoint no longer on disk:", ", ".join(gone))
    if not runs:
        raise SystemExit("no finished recipe run with a checkpoint on disk")
    # the pretrained mobilenet is the fallback, so it is always scored
    archs = {MOBILENET, *(r["model"] for r in runs.values())}
    models = {f"pretrained_{a}": (a, None) for a in sorted(archs)}
    models |= {n: (r["model"], ROOT / r["source"] / "best.pt") for n, r in runs.items()}
    cord_x = np.load(PACKED / "cord_dev_x.npy", mmap_mode="r")
    cord_y = [str(t) for t in np.load(PACKED / "cord_dev_y.npy")]

    res, ps = {}, {}
    for name, (arch, ckpt) in sorted(models.items()):
        path = to_onnx(name, arch, ckpt)
        ps[name], secs, names = val(path)
        wide = wide_mask(names)
        reads = onnx_reads(cord_x, path)
        res[name] = {
            "arch": arch, "trained": ckpt is not None, "onnx": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "val_cer": cer(ps[name]), "val_acc_ci": float(METRICS["acc"](ps[name])),
            "val_seconds_cpu": secs, "val_edits_wide": int(ps[name]["dist"][wide].sum()),
            "val_edits_rest": int(ps[name]["dist"][~wide].sum()), "cord_dev_punct_recall": punct_recall(reads, cord_y),
            "cord_dev_punct_precision": punct_precision(reads, cord_y),
        }  # fmt: skip
        print(name, {k: v for k, v in res[name].items() if k.startswith(("val", "cord"))})

    arch, ship, rule4, decision = decide(res, ps)
    out = {
        "rule": f"rule 1 (beat own pretrained, paired 95% CI excludes 0; punctuation recall drop ≤{PUNCT_DROP_PT} pt) "
                "then rule 2 among eligible runs (vgg16 only if it beats the mobilenet seed mean by more than the "
                "seed range, CI excludes 0)",
        "candidates": {n: r["model_sha256"] for n, r in runs.items()},
        "bias": "val also chose the recipe and each checkpoint: CIs are optimistic, so a fail is safe and a pass "
                "needs confirming",
        "data": "IIIT-5K val, 400 crops, engine path (ONNX); punctuation on cord_dev (2088 crops)",
        "models": res, "rule4": rule4, "architecture": arch, "ship": ship,
        "ship_onnx": res[ship]["onnx"], "ship_sha256": res[ship]["sha256"], "decision": decision,
        "shipped_already": res[ship]["sha256"] == hashlib.sha256((MODEL_DIR / "rec.onnx").read_bytes()).hexdigest(),
    }  # fmt: skip
    SELECTION.write_text(json.dumps(out, indent=2))
    print(decision)
    ledger.sync()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
