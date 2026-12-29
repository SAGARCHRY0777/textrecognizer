"""Offline report on saved predictions: never runs a model, so the one test look stays one.

    python -m training.test_report --split val      # dry run on every val model
    python -m training.test_report --split test     # after `training.evaluate --split test`

Reads results/eval/<split>_*_preds.jsonl (written by training.evaluate). For every model and view
(val; or test T0-T3), on the original labels (primary) and, on test, the audited labels:
- the evaluate metrics with 95% CIs that resample whole photos (crops of one scene are not
  independent), case-insensitive and case-sensitive;
- word precision and recall when the JSON cut tau drops low-confidence reads (the spec's P/R; a
  crop counts as correct when its read equals the label), and the risk-coverage curve. tau is the
  shipped engine's, tuned on CRNN confidences: for PARSeq it is only indicative;
- McNemar and paired CER / accuracy differences against the shipped recognizer (reporting only).
Slices on the primary view: length, case, polarity, aspect, character height, word seen in
training (IIIT train; IIIT train + replay), scene seen in training, word in the 0.5M lexicon.

Audited labels are the reviewed `results/eda/private/label_audit_top50.csv` (decision keep /
relabel / drop). evaluate refuses a test run until every row is decided, and logs the file's
sha256; this report refuses audited rows if the file changed after the test run. The candidates
were picked partly by vgg16 and PARSeq, so their audited rows are flagged as biased.
-> results/test_report_<split>.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from ocr_engine import EngineConfig
from ocr_engine.engine import MODEL_DIR
from training.data import (
    AUDIT,
    DEFAULT_RAW,
    IMG_SUBDIR,
    OUT,
    ROOT,
    len_bucket,
    scene_of,
)
from training.metrics import (
    SUM_METRICS,
    _ratio,
    adapt,
    cluster_ci,
    mcnemar,
    per_sample,
    sum_columns,
)

EVAL = ROOT / "results" / "eval"
AUDITED = ROOT / "results" / "eda" / "private" / "label_audit_top50.csv"
TEST_LOG = ROOT / "results" / "test_runs.log"
DECISIONS = ("keep", "relabel", "drop")
LOW_N = 30
TAU_METRICS = {
    "precision": lambda s: _ratio(s["hit"], s["kept"]),  # nan on a resample that keeps none
    "recall": lambda s: s["hit"] / s["n"],
    "coverage": lambda s: s["kept"] / s["n"],
}


def audited_labels(path: Path | None = None) -> dict[str, str | None]:
    """{name: new label, or None to drop} for the reviewed rows; refuses an unfinished review."""
    path = path or AUDITED
    if not path.exists():
        raise SystemExit(f"no label review at {path}")
    out, todo = {}, []
    with path.open(newline="", encoding="utf-8-sig") as f:  # -sig: Excel's "CSV UTF-8" adds a BOM
        rows = csv.DictReader(f)
        if not {"name", "decision", "new_label"} <= set(rows.fieldnames or ()):
            raise SystemExit(f"{path.name} needs the columns name, decision, new_label")
        for r in rows:
            d = (r.get("decision") or "").strip().lower()
            new = (r.get("new_label") or "").strip()
            if d not in DECISIONS or (d == "relabel" and not new):
                todo.append(r["name"])
            elif d != "keep":
                out[r["name"]] = new if d == "relabel" else None
    if todo:
        raise SystemExit(
            f"label review unfinished: {len(todo)} rows lack a decision, e.g. {todo[:3]}"
        )
    return out


def frozen_labels_sha(path: Path | None = None) -> str:
    path = path or AUDITED
    audited_labels(path)  # complete, or SystemExit
    return hashlib.sha256(path.read_bytes()).hexdigest()


def logged_labels_sha(digest: str) -> str | None:
    """The labels sha evaluate logged when this model's test run started."""
    for line in TEST_LOG.read_text().splitlines() if TEST_LOG.exists() else []:
        f = line.split("\t")
        if f[0] == digest and "started" in f:
            return next((x.removeprefix("labels=") for x in f if x.startswith("labels=")), None)
    return None


def risk_coverage(conf: np.ndarray, exact: np.ndarray) -> dict:
    """Error rate among the k most confident reads, at 10%..100% coverage, and its area (AURC)."""
    exact = np.asarray(exact, bool)
    o = np.argsort(-conf, kind="stable")
    risk = np.cumsum(~exact[o]) / np.arange(1, len(o) + 1)
    at = {
        f"{c}%": round(float(risk[max(0, int(len(o) * c / 100) - 1)]), 4)
        for c in range(10, 101, 10)
    }
    return {"risk_at_coverage": at, "aurc": round(float(risk.mean()), 4)}


def _r(t):
    return [round(x, 4) for x in t]


def _slices(rows: list[dict], train_words, replay_words, train_scenes, lexicon) -> dict:
    """{family: [bucket per row]} on the rows' original labels and image statistics."""

    def aspect(a):
        return "<2" if a < 2 else "2-4" if a < 4 else "4-8" if a < 8 else ">=8"

    def height(h):
        return "<16" if h < 16 else "16-31" if h < 32 else ">=32"

    names = ("1-2", "3-4", "5-6", "7-9", "10+")  # data.LEN_BUCKETS
    word = [adapt(r["chars"], cs=False) for r in rows]
    return {
        "length": [names[len_bucket(len(r["chars"]))] for r in rows],
        "case": [r["case"] for r in rows],
        "polarity": [
            "light on dark" if r["light_on_dark"] == "True" else "dark on light" for r in rows
        ],
        "aspect": [aspect(float(r["aspect"])) for r in rows],
        "char_height": [height(float(r["char_h"])) for r in rows],
        "word_in_iiit_train": [w in train_words for w in word],
        "word_in_train_or_replay": [w in train_words or w in replay_words for w in word],
        "scene_in_train": [scene_of(r["name"]) in train_scenes for r in rows],
        "word_in_lexicon": [r["chars"].upper() in lexicon for r in rows],
    }


def report(split: str, labels_path: Path | None = None, n_boot: int = 10_000) -> dict:
    labels_path = labels_path or AUDITED
    splits = json.loads((OUT / "splits.json").read_text())
    views = (
        {"val": splits["val"]}
        if split == "val"
        else json.loads((OUT / "test_views.json").read_text())
    )
    label = {
        r["name"]: r["chars"]
        for r in map(json.loads, (OUT / "labels.jsonl").open(encoding="utf-8"))
    }
    with (AUDIT / "quality.csv").open(newline="", encoding="utf-8") as f:
        quality = {r["name"]: r for r in csv.DictReader(f)}
    group = splits["group_of"]
    cluster = {n: (group[n] if split == "val" else scene_of(n)) for v in views.values() for n in v}

    train_words = {adapt(label[n], cs=False) for n in splits["train"]}
    replay_words = {
        adapt(str(w), cs=False)
        for s in ("synth", "cord_train")
        for w in np.load(OUT / "packed" / f"{s}_y.npy")
    }
    train_scenes = {scene_of(n) for n in splits["train"]}
    lexicon = set(
        (DEFAULT_RAW / IMG_SUBDIR / "lexicon.txt")
        .read_text(encoding="utf-8", errors="replace")
        .upper()
        .split()  # as eda.py: a few non-UTF-8 bytes
    )

    audited = audited_labels(labels_path) if split == "test" else {}
    label_sets = {"original": label}
    if audited:  # an all-keep review changes no label: the original view is the audited one
        label_sets["audited"] = {**label, **{n: v for n, v in audited.items() if v is not None}}

    models, seen = {}, set()
    for path in sorted(EVAL.glob(f"{split}_*_preds.jsonl")):
        meta = json.loads(
            path.with_name(path.name.removesuffix("_preds.jsonl") + ".json").read_text()
        )
        if (
            meta["sha256"] in seen
        ):  # one model exported under two names (rec.onnx, rec_pretrained.onnx)
            continue
        seen.add(meta["sha256"])
        preds = {r["name"]: r for r in map(json.loads, path.open(encoding="utf-8"))}
        models[path.name.removesuffix("_preds.jsonl")] = (meta, preds)
    shipped = hashlib.sha256((MODEL_DIR / "rec.onnx").read_bytes()).hexdigest()
    ref = next((t for t, (m, _) in models.items() if m["sha256"] == shipped), None)

    out = {"split": split, "tau": EngineConfig().tau, "ref": ref, "n_boot": n_boot, "models": {}}
    if split == "test":
        sha = frozen_labels_sha(labels_path)
        out["labels"] = {"file": labels_path.name, "sha256": sha, "dropped": sorted(n for n, v in audited.items() if v is None),
                         "relabelled": sorted(n for n, v in audited.items() if v is not None)}  # fmt: skip
        stale = [t for t, (m, _) in models.items() if logged_labels_sha(m["sha256"]) != sha]
        if stale:
            raise SystemExit(
                f"labels changed after the test run (or were never logged) for {stale}"
            )

    for tag, (meta, preds) in models.items():
        res = {"model": meta["model"], "sha256": meta["sha256"], "views": {}}
        # the label-audit candidates were picked partly by these (label_audit.py): their audited rows flatter them
        res["audit_biased"] = meta["model"] in ("doctr:crnn_vgg16_bn", "doctr:parseq") or (
            "pretrained_crnn_vgg16_bn" in meta["model"]
        )
        for view, names in views.items():
            for lset, lab in label_sets.items():
                keep = [n for n in names if not (lset == "audited" and audited.get(n, "") is None)]
                cl = [cluster[n] for n in keep]
                texts, gts = [preds[n]["pred"] for n in keep], [lab[n] for n in keep]
                conf = np.array([preds[n]["conf"] for n in keep])
                entry = {"n": len(keep), "photos": len(set(cl))}
                for mode, cs in (("ci", False), ("cs", True)):
                    ps = per_sample(texts, gts, cs=cs)
                    entry[mode] = {
                        k: _r(v)
                        for k, v in cluster_ci(
                            sum_columns(ps), cl, SUM_METRICS, n_boot=n_boot
                        ).items()
                    }
                    if mode == "ci":
                        exact = ps["exact"].astype(bool)
                        kept = conf >= out["tau"]
                        tau_cols = {"kept": kept, "hit": exact & kept, "n": np.ones(len(keep))}
                        entry["at_tau"] = {
                            k: _r(v)
                            for k, v in cluster_ci(tau_cols, cl, TAU_METRICS, n_boot=n_boot).items()
                        }
                        entry.update(risk_coverage(conf, exact))  # fmt: skip
                        if ref and tag != ref:
                            ref_ps = per_sample([models[ref][1][n]["pred"] for n in keep], gts)
                            d = cluster_ci(
                                sum_columns(ps),
                                cl,
                                SUM_METRICS,
                                ref=sum_columns(ref_ps),
                                n_boot=n_boot,
                            )
                            entry["vs_ref"] = {"mcnemar": mcnemar(exact, ref_ps["exact"]),
                                               "d_acc": _r(d["acc"]), "d_cer": _r(d["cer"])}  # fmt: skip
                res["views"].setdefault(view, {})[lset] = entry
        primary = next(iter(views))
        names = views[primary]
        rows = [{**quality[n], "chars": label[n]} for n in names]
        ps = per_sample([preds[n]["pred"] for n in names], [label[n] for n in names])
        cols, cl = sum_columns(ps), np.array([cluster[n] for n in names])
        res["slices"] = {}
        for fam, buckets in _slices(rows, train_words, replay_words, train_scenes, lexicon).items():
            b = np.array([str(x) for x in buckets])
            res["slices"][fam] = {}
            for v in sorted(set(b)):
                sel = b == v
                ci = cluster_ci({k: c[sel] for k, c in cols.items()}, cl[sel],
                                {m: SUM_METRICS[m] for m in ("acc", "cer")}, n_boot=min(n_boot, 2000))  # fmt: skip
                res["slices"][fam][v] = {"n": int(sel.sum()), "low_n": bool(sel.sum() < LOW_N),
                                         **{k: _r(x) for k, x in ci.items()}}  # fmt: skip
        out["models"][tag] = res
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--labels", type=Path, default=AUDITED, help="reviewed label audit CSV (test)")
    ap.add_argument("--boot", type=int, default=10_000)
    a = ap.parse_args(argv)
    out = report(a.split, a.labels, a.boot)
    dest = ROOT / "results" / f"test_report_{a.split}.json"
    dest.write_text(json.dumps(out, indent=1))
    for tag, r in out["models"].items():
        for view, sets in r["views"].items():
            e = sets["original"]
            print(f"{tag:42s} {view:3s} n={e['n']:4d} acc {100 * e['ci']['acc'][0]:5.2f} "
                  f"[{100 * e['ci']['acc'][1]:.2f}, {100 * e['ci']['acc'][2]:.2f}]  "
                  f"P@tau {100 * e['at_tau']['precision'][0]:5.1f}  R@tau {100 * e['at_tau']['recall'][0]:5.1f}",
                  file=sys.stdout)  # fmt: skip
    print(f"-> {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
