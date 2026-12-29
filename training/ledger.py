"""Experiment ledger: every run, experiment, gate and fix as one JSON row, append-only.

    python -m training.ledger        # sync: turn result files + the backfilled experiments into rows

Writers (evaluate, benchmark, export, train) leave result files and call sync() at the end. sync()
builds one row per file and appends it only when that id's latest row differs, so history is kept and
a second sync adds nothing. latest() is the newest row per id: what the report tallies.
Metrics are {name: [value]} or {name: [value, ci_low, ci_high]}.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import statistics
import time
from pathlib import Path

from training.data import PRETRAINED_REC_SHA, ROOT

LEDGER = ROOT / "results" / "ledger.jsonl"
KINDS = {"eval", "train", "bench", "experiment", "gate", "fix"}
FIELDS = (
    "id", "kind", "stage", "model", "model_sha256", "trained", "data", "question", "method",
    "where", "metrics", "before", "after", "decision", "source", "candidate",
)  # fmt: skip
EXP = "results/experiments"


def rows(path: Path | None = None) -> list[dict]:
    path = path or LEDGER
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def latest(path: Path | None = None) -> dict[str, dict]:
    return {r["id"]: r for r in rows(path)}


def _body(r: dict) -> dict:
    return {k: r.get(k) for k in FIELDS}


def append(row: dict, path: Path | None = None, _last: dict | None = None) -> bool:
    """Append row unless the latest row with its id says the same. Returns True if written."""
    path = path or LEDGER
    bad = [k for k in ("id", "kind", "stage", "question", "source") if not row.get(k)]
    if bad or row["kind"] not in KINDS or set(row) - set(FIELDS):
        raise ValueError(
            f"bad ledger row {row.get('id')!r}: missing {bad}, extra {set(row) - set(FIELDS)}"
        )
    last = (latest(path) if _last is None else _last).get(row["id"])
    if last is not None and _body(last) == _body(row):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), **_body(row)}) + "\n")
    if _last is not None:
        _last[row["id"]] = row
    return True


# ---- rows built from result files ---------------------------------------------------------------


def from_eval(p: Path) -> list[dict]:
    d = json.loads(p.read_text())
    weights = d.get("weights", "docTR pretrained")  # files written before 24 Dec: all pretrained
    trained = None if weights == "unknown" else "pretrained" not in weights
    sha8 = d["sha256"][:8]
    name = p.stem.removesuffix(f"_{sha8}")
    out = []
    for view in [k for k in d if isinstance(d[k], dict) and "ci" in d[k]]:
        m = {
            f"{mode}_{k}": v if isinstance(v, list) else [v]
            for mode in ("ci", "cs")
            for k, v in d[view][mode].items()
        }
        out.append({
            "id": f"eval/{view}/{name}@{sha8}", "kind": "eval",
            "stage": "test" if d["split"] == "test" else {True: "S2", False: "S0", None: "?"}[trained],
            "model": d["model"], "model_sha256": d["sha256"], "trained": trained,
            "data": f"IIIT-5K {view} ({d[view]['n']} crops)",
            "question": "How well does this recognizer read IIIT-5K words?",
            "method": "greedy CTC decode; CharsetAdapter CI/CS; 10k bootstrap 95% CI",
            "where": "training/evaluate.py", "metrics": {**m, "seconds": [d["seconds"]]},
            "source": _rel(p),
        })  # fmt: skip
    return out


def from_bench(p: Path) -> list[dict]:
    out = []
    with p.open(encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            out.append({
                "id": f"bench/{p.stem}#{i}", "kind": "bench", "stage": "latency",
                # rows before the rec column timed the shipped mobilenet
                "model": f"{r['precision']} engine, {(r.get('rec') or 'crnn_mobilenet_v3_large').split()[0]}",
                "trained": False,
                "data": f"{r['page']} {r['hw']}, {r['words']} words",
                "question": "Is a page under 1.0 s p95 (with redaction) and 1 GB RSS on this CPU?",
                "method": f"{r['runs']} timed runs after warm-up, threads={r['threads']}, {r['cpu']}, VNNI {r['vnni']}"
                          + (f", window={r['window']}" if r.get("window") else "") + (f", models {r['rec']}" if r.get("rec") else ""),
                "where": "training/benchmark.py", "decision": "gate pass" if r["gate_pass"] == "True" else "gate fail",
                "metrics": {k: [float(r[k])] for k in ("p50_s", "p95_s", "mean_s", "peak_rss_mb", "load_s")},
                "source": _rel(p),
            })  # fmt: skip
    return out


RECIPE = ("freeze_bn", "restore_punct")  # train.py defaults since the 24 Dec ablations


def _recipe(args: dict) -> bool:
    """A run trained with the current S2 recipe (a ship-rule candidate), not an ablation."""
    return all(args.get(k) for k in RECIPE)


def _finished(args: dict, epochs: list[dict]) -> bool:
    """The run ended by itself: every epoch ran, or train.py's early-stop rule fired at its last
    epoch. A run still training, or one that crashed, is never a candidate."""
    if len(epochs) >= args["epochs"]:
        return True
    best, stale = float("inf"), 0
    for e in epochs:
        stale = 0 if e["val_loss"] < best else stale + 1
        best = min(best, e["val_loss"])
    return stale >= args["patience"]


def from_run(run: Path) -> list[dict]:
    meta = json.loads((run / "meta.json").read_text())
    log = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines() if x]
    epochs = [r for r in log if "epoch" in r and "cer" in r]
    if not epochs:
        return []
    best = [r for r in epochs if r.get("saved")][-1]
    base = next((r["baseline"] for r in log if "baseline" in r), {})
    ckpt = run / "best.pt"
    a = meta["args"]
    drop = {}
    if "punct_recall" in base and "punct_recall" in best:  # the forgetting gate
        drop = {"punct_drop_pt": [round(100 * (base["punct_recall"] - best["punct_recall"]), 2)]}
    return [{
        "id": f"train/{run.name}", "kind": "train", "stage": "S2", "model": a["arch"],
        "model_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest() if ckpt.exists() else None,
        "trained": True, "data": ", ".join(f"{k} {v}" for k, v in meta["rows"].items()),
        "question": "Does fine-tuning on synth + CORD only (no IIIT, licence-clean) pass rule D?"
                    if a.get("no_iiit") else "Does fine-tuning on IIIT-5K (+ replay) beat the pretrained model on val?",
        "method": f"lr {a['lr']}, batch {a['batch']}, seed {a['seed']}, {len(epochs)} epochs on {meta['device']}"
                  + ("" if _recipe(a) else " (ablation: " + ", ".join(k for k in RECIPE if not a.get(k)) + " off)"),
        "candidate": _recipe(a) and not a.get("no_iiit") and _finished(a, epochs),  # D: training/d_rule.py
        "where": "training/train.py",
        "metrics": {k: [best[k]] for k in ("cer", "acc_ci", "acc_cs", "val_loss", "punct_recall", "punct_precision") if k in best}
        | {"best_epoch": [best["epoch"]], "epochs_run": [len(epochs)]}
        | {f"baseline_{k}": [base[k]] for k in ("cer", "punct_recall") if k in base} | drop,
        "source": _rel(run),
    }]  # fmt: skip


SYNTH_KEYS = {
    "all",
    "exact_raw",
    "punct_recall",
    "unreadable_share",
    "model_sha256",
    "x_sha256",
    "pass",
}


def _stale(d: dict) -> bool:
    """A gate file that judged other packed files than the ones on disk now (re-run pytest training)."""
    judged = d.get("x_sha256") or {}
    return not judged or any(
        (_json(f"data/packed/{n}_meta.json") or {}).get("x_sha256") != h for n, h in judged.items()
    )


def _fonts_ok(d: dict) -> bool:
    """The synth gate's rule, from its numbers: no font's CER above 2x the median font's."""
    fonts = [d[k] for k in d if k not in SYNTH_KEYS]
    return bool(fonts) and all(v <= 2 * statistics.median(fonts) for v in fonts)


def _verdict(d: dict, ok: bool) -> str:
    return "stale: re-run pytest training" if _stale(d) else "pass" if ok else "fail"


def _rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()


def _json(rel: str) -> dict | None:
    p = ROOT / rel
    return json.loads(p.read_text()) if p.exists() else None


def recipe_rows(rows: dict) -> list[dict]:
    """The two 24 Dec experiments that fixed the S2 recipe (one variable each, seed 0)."""
    out, b, c = [], rows.get("train/s2_mbv3_s0_fbn"), rows.get("train/s2_mbv3_s0_fbn_rp")
    if d := _json(f"{EXP}/bn_drift.json"):
        out.append({
            "id": "exp/bn-drift", "kind": "experiment", "stage": "S2",
            "question": "Fine-tuning made IIIT val CER worse (3.17 -> 3.37%): are the weights worse, or the BatchNorm statistics?",
            "method": f"{d['run']}/best.pt scored as trained, and with the pretrained BN running stats put back (mean |drift| "
                      f"{d['bn_mean_abs_drift']:.2f} over {d['bn_tensors']} tensors); same 400 val crops",
            "where": "training/train.py::train_mode",
            "before": {"val_cer_pt": round(100 * d["finetuned_cer"], 2)},
            "after": {"val_cer_pt": round(100 * d["finetuned_pretrained_bn_cer"], 2)},
            "decision": "freeze BN statistics while fine-tuning (--freeze-bn, default); run s2_mbv3_s0_fbn",
            "source": f"{EXP}/bn_drift.json (results/experiments/scripts/bn_drift.py)",
        })  # fmt: skip
    if b and c:
        pr = lambda r: round(100 * _m1(r, "punct_recall"), 2)  # noqa: E731
        out.append({
            "id": "exp/punct-labels", "kind": "experiment", "stage": "S2",
            "question": "IIIT labels omit punctuation the image shows ('1025' for '$10.25'): does that teach the model to drop it?",
            "method": "same seed and frozen BN; IIIT train/val labels take the pretrained read when only punctuation differs "
                      "(154/1600 train, 37/400 val; checked by eye in results/eda/private/relabel_probe.png)",
            "where": "training/train.py::restore_punct",
            "before": {"cord_punct_recall_pct": pr(b), "val_cer_pt": round(100 * _m1(b, "cer"), 2)},
            "after": {"cord_punct_recall_pct": pr(c), "val_cer_pt": round(100 * _m1(c, "cer"), 2)},
            "decision": "restore visible punctuation in IIIT labels (--restore-punct, default): forgetting becomes a gain",
            "source": f"{b['source']} vs {c['source']}",
        })  # fmt: skip
    return out


def candidates(rows) -> dict[str, dict]:
    """Ship-rule candidates by run name: finished recipe runs whose checkpoint is still on disk."""
    return {
        r["id"].split("/", 1)[1]: r
        for r in rows
        if r["kind"] == "train" and r.get("candidate") and (ROOT / r["source"] / "best.pt").exists()
    }


WATCH_DIRS = ("src", "scripts", "tests", "training", "docs", "samples")
WATCH_FILES = ("pyproject.toml", "README.md", "requirements.txt", ".python-version", "Dockerfile",
               ".dockerignore", "textrecognizer")  # fmt: skip
NOT_WATCHED = {"__pycache__", ".pytest_cache", ".ruff_cache", "private", "textrecognizer.egg-info"}


def engine_fingerprint() -> str:
    """sha256 of what a page-level result depends on: the engine code, the shipped models and the
    default EngineConfig except tau (gate/tau checks tau itself). A tau or residual report written
    under another fingerprint is stale."""
    from dataclasses import asdict

    from ocr_engine import EngineConfig

    src = ROOT / "src" / "ocr_engine"
    h = hashlib.sha256()
    for p in [*sorted(src.glob("*.py")), src / "models" / "det.onnx", src / "models" / "rec.onnx"]:
        data = p.read_bytes()
        h.update(p.name.encode() + (without_tau(data) if p.name == "engine.py" else data))
    config = {k: v for k, v in asdict(EngineConfig()).items() if k != "tau"}
    h.update(json.dumps(config, sort_keys=True).encode())
    return h.hexdigest()


TAU_DEFAULT = re.compile(rb"(\btau: float = \(?\s*)[0-9.]+")


def without_tau(engine_py: bytes) -> bytes:
    """engine.py with the tau default blanked: tau.py tunes tau and then sets that default, which must
    not make its own report stale. Exactly one match, or the fingerprint is unsafe."""
    out, n = TAU_DEFAULT.subn(rb"\1", engine_py)
    if n != 1:
        raise RuntimeError(f"expected one 'tau: float = <value>' default in engine.py, found {n}")
    return out


def newest_change(skip: tuple[str, ...] = ()) -> float:
    """Newest mtime of anything the suites and the ZIP judge: code, models, golden files, samples,
    docs, packaging. Folders count too: a deleted or renamed file changes only its folder's mtime.
    `skip`: repo-relative files to leave out."""
    paths = [ROOT / f for f in WATCH_FILES]
    for d in WATCH_DIRS:
        for top, dirs, files in os.walk(ROOT / d):
            dirs[:] = [x for x in dirs if x not in NOT_WATCHED]
            paths += [Path(top), *(Path(top) / f for f in files)]
    left_out = {ROOT / s for s in skip}
    return max((p.stat().st_mtime for p in paths if p.exists() and p not in left_out), default=0.0)


def _m1(r: dict, k: str) -> float:
    return r["metrics"][k][0]


def file_rows() -> list[dict]:
    out = []
    for p in sorted((ROOT / "results" / "eval").glob("*.json")):
        out += from_eval(p)
    for p in [ROOT / "results" / "bench.csv", ROOT / EXP / "bench_dense_24dec.csv"]:
        out += from_bench(p) if p.exists() else []
    for run in sorted((ROOT / "runs").glob("*/")):
        out += from_run(run) if (run / "log.jsonl").exists() else []
    out += recipe_rows({r["id"]: r for r in out})
    if d := _json("results/selection.json"):
        m, r4 = d["models"], d.get("rule4") or {}
        now = {n: r["model_sha256"] for n, r in candidates(out).items()}
        if now != d.get("candidates"):  # a run retrained, added or deleted since the rule ran
            d["decision"] = "stale: re-run python -m training.ship_rule"
        out.append({
            "id": "gate/ship-rule", "kind": "gate", "stage": "S2", "model": d["ship_onnx"], "model_sha256": d["ship_sha256"],
            "trained": m[d["ship"]]["trained"], "data": d["data"],
            "question": "Does a fine-tuned recognizer beat its pretrained model, and which architecture ships?",
            "method": d["rule"] + ". Bias: " + d["bias"],
            "where": "training/ship_rule.py",
            "metrics": {f"{n}_val_cer": [r["val_cer"]] for n, r in m.items()}
                       | {f"{n}_minus_pretrained_cer": r["minus_pretrained_cer"] for n, r in m.items() if r["trained"]}
                       | {k: v if isinstance(v, list) else [v] for k, v in r4.items() if k != "vgg16_wins"},
            "decision": d["decision"], "source": "results/selection.json",
        })  # fmt: skip
    if d := _json("results/d_rule.json"):
        out.append({
            "id": "gate/d-rule", "kind": "gate", "stage": "S2", "model": "crnn_mobilenet_v3_large", "trained": True,
            "data": "trained on synth + cord_train only (no IIIT); scored on CORD dev crops and pages, IIIT val",
            "question": "Can a recognizer fine-tuned without IIIT-5K (licence-clean) replace the shipped one?",
            "method": d["rule"], "where": "training/d_rule.py",
            "metrics": {f"s{n}_minus_shipped_{k}": v if isinstance(v, list) else [v]
                        for n, r in d["seeds"].items() for k, v in r["minus_shipped"].items()},
            "decision": d["decision"], "source": "results/d_rule.json",
        })  # fmt: skip
    if d := _json(
        "results/tests.json"
    ):  # written by a status runner that is not shipped (ruff + both pytest suites)
        suites = d.get("suites") or {}  # an older format (no start time) proves nothing: stale
        ok = all(v["exit"] == 0 for v in suites.values())
        out.append({
            "id": "gate/tests", "kind": "gate", "stage": "engine",
            "question": "Do lint and every test suite pass on the code as it is now?",
            "method": " · ".join(f"{k}: {v['summary']}" for k, v in suites.items()), "where": "ruff check, ruff format --check, pytest tests, pytest training",
            "metrics": {f"{k} exit code": [v["exit"]] for k, v in suites.items()},
            "decision": "stale: files changed since the run started; re-run lint and both test suites"
                        if newest_change() > d.get("started", 0) else "pass" if ok else "fail",
            "source": "results/tests.json",
        })  # fmt: skip
    if d := _json("results/zip_report.json"):  # written by scripts/make_zip.py
        inst = d.get("install") or {}
        from scripts.make_zip import PRIVATE  # not in the ZIP, so their edits do not age it

        decision = (
            "stale: files changed since the ZIP was built; rebuild it" if newest_change(PRIVATE) > d["built"]
            else "fail: refused " + ", ".join(r for r, _ in d["refused"]) if d["refused"]
            else f"fail: install check {inst['error']}" if "error" in inst
            else "stale: install not tested; run python scripts/make_zip.py --install-test" if not inst
            else "pending: Docker not checked; start Docker, run make_zip.py --install-test --docker ("
                 + "; ".join(f"{k} {v}" for k, v in inst.items()) + ")" if "docker" not in inst
            else "pass: " + "; ".join(f"{k} {v}" for k, v in inst.items())
        )  # fmt: skip
        out.append({
            "id": "gate/zip", "kind": "gate", "stage": "export", "model": d.get("zip") or "—",
            "question": "Does the ZIP hold only shippable files, and does it install and run from scratch?",
            "method": f"{d['files']} allowlisted files re-checked (private paths, IIIT content hashes, label files, size); "
                      "unzip, fresh uv venv, pip install ., CLI on the sample",
            "where": "scripts/make_zip.py",
            "metrics": {"files": [d["files"]], "refused": [len(d["refused"])]} | ({"mb": [round(d["bytes"] / 2**20, 1)]} if "bytes" in d else {}),
            "decision": decision + (f" (SHA-256 {d['sha256'][:12]}…)" if "sha256" in d else ""),
            "source": "results/zip_report.json",
        })  # fmt: skip
    models = ROOT / "src" / "ocr_engine" / "models"
    now = {
        n: hashlib.sha256((models / f"{n}.onnx").read_bytes()).hexdigest() for n in ("det", "rec")
    }
    engine_now = engine_fingerprint()
    if d := _json("results/tau.json"):  # written by python -m training.tau
        from ocr_engine import EngineConfig

        at, at0 = d["at_tau"], d["at_0"]
        out.append({
            "id": "gate/tau", "kind": "gate", "stage": "detector", "model": "det.onnx + rec.onnx",
            "question": "Which recognition confidence keeps a word in the JSON (CORD dev end-to-end F1)?",
            "method": f"one engine pass per page at tau 0, then a {len(d['curve'])}-step grid; word F1 at IoU 0.5, exact text; "
                      "ties to the lower tau",
            "where": "training/tau.py",
            "metrics": {"tau": [d["tau"]], "f1": [at["f1"]], "precision": [at["precision"]], "recall": [at["recall"]],
                        "f1_at_0": [at0["f1"]], "pages": [d["pages"]]},
            "decision": "stale: engine code, models or config changed since tau was tuned; re-run python -m training.tau"
                        if d.get("engine") != engine_now else
                        f"fail: EngineConfig.tau is {EngineConfig().tau}, tau.json says {d['tau']}"
                        if EngineConfig().tau != d["tau"] else
                        f"pass: tau {d['tau']} frozen; CORD dev word F1 {100 * at['f1']:.1f} (tau 0: {100 * at0['f1']:.1f})",
            "source": "results/tau.json",
        })  # fmt: skip
    if d := _json("results/redaction_residual.json"):  # written by python -m training.residual
        c = d["cord_test"]
        golden = sum(len(v["left"]) for v in d["samples"].values())
        # a run where Tesseract read (almost) nothing would pass vacuously
        verdict = c["residual_pct"] <= 1 and golden == 0 and c["tesseract_read"] >= 100
        out.append({
            "id": "gate/redaction-residual", "kind": "gate", "stage": "redaction", "model": "det.onnx + rec.onnx",
            "question": "Can a different OCR (Tesseract) still read words on our redacted pages?",
            "method": f"{d['tesseract']}, --psm 11; GT words >= 3 chars read on the original, re-read on the redacted "
                      "page at similarity >= 0.8; plus every word >= 3 alphanumerics it reads on tests/pages/",
            "where": "training/residual.py",
            "metrics": {"residual_pct": [c["residual_pct"]], "left": [c["left"]], "tesseract_read": [c["tesseract_read"]],
                        "gt_words": [c["gt_words"]], "golden_left": [golden]},
            "decision": "stale: engine code, models or config changed since this run; re-run python -m training.residual"
                        if d.get("engine") != engine_now else ("pass: " if verdict else "fail: ")
                        + f"{c['left']} of {c['tesseract_read']} CORD test words re-read ({c['residual_pct']}%); "
                        f"{golden} on the test pages",
            "data": "CORD-v2 test (100 receipts) + tests/pages/*.png",
            "source": "results/redaction_residual.json",
        })  # fmt: skip
    for split in ("dev", "test"):  # written by python -m training.cord_eval
        if not (d := _json(f"results/cord_{split}.json")):
            continue
        r = d["rows"]
        out.append({
            "id": f"eval/cord-{split}", "kind": "eval", "stage": "detector", "model": "det.onnx + rec.onnx",
            "question": "How many receipt words does the whole engine find and read (spec P/R on documents)?",
            "method": f"one engine pass per photo; one-to-one at IoU {d['iou']}; JSON words at tau {d['tau']}; "
                      "95% CI over whole photos" + ("; run once per engine, after tau was frozen" if split == "test" else ""),
            "where": "training/cord_eval.py",
            "metrics": {f"{row}_{m}": r[row][m] for row in r for m in ("precision", "recall", "f1")},
            "decision": ("stale: engine code, models or config changed since this run" if d["engine"] != engine_now
                         else f"word F1 {100 * r['e2e_exact']['f1'][0]:.1f} exact, detection F1 "
                              f"{100 * r['detection_read']['f1'][0]:.1f}"),
            "data": f"CORD-v2 {'validation (cord_dev photos)' if split == 'dev' else 'test'}: {d['pages']} receipts, "
                    f"{d['gt_words']} words",
            "source": f"results/cord_{split}.json",
        })  # fmt: skip
    if d := _json("results/int8_report.json"):  # written by python -m training.quantize
        rec, page = d["rec"], d["pages"]
        f1 = page["e2e"]
        said = (
            f"rec reads agree {100 * rec['agree']:.2f}% of {rec['n']} crops; det boxes kept at IoU 0.9 "
            f"{100 * page['det_boxes_iou90']:.2f}%; CORD dev word F1 at tau {page.get('tau', 0.0)} {100 * f1['fp32']['f1']:.1f} -> "
            f"{100 * f1['int8']['f1']:.1f} ({page['f1_drop_pt']:+.2f} pt drop)"
        )
        out.append({
            "id": "gate/int8", "kind": "gate", "stage": "int8", "model": "det_int8.onnx + rec_int8.onnx",
            "question": "Do the INT8 models read and box like the FP32 ones (opt-in only)?",
            "method": "static QDQ S8S8, per-channel; calibrated on synth + CORD train; LSTM kept FP32; "
                      "FP32 vs INT8 on held-out synth + CORD dev crops and the CORD dev pages",
            "where": "training/quantize.py",
            "metrics": {"rec_agree": [rec["agree"]], "crops": [rec["n"]], "det_boxes_iou90": [page["det_boxes_iou90"]],
                        "f1_fp32": [f1["fp32"]["f1"]], "f1_int8": [f1["int8"]["f1"]], "f1_drop_pt": [page["f1_drop_pt"]],
                        **{f"{n}_int8_mb": [v] for n, v in d["int8_mb"].items()}},
            "decision": "stale: the FP32 models changed since they were quantized; re-run python -m training.quantize"
                        if now != d["fp32_sha256"] else ("pass: " if d["pass"] else "fail: ") + said,
            "source": "results/int8_report.json",
        })  # fmt: skip
    if d := _json("results/export_parity.json"):
        out.append({
            "id": "gate/export-parity", "kind": "gate", "stage": "export", "model": "det.onnx + rec.onnx",
            "question": "Do the ONNX files compute what the PyTorch models compute?",
            "method": "max |logit difference| on random inputs, torch vs onnxruntime",
            "where": "training/export.py", "metrics": {"det_max_abs": [d["det_max_abs"]], "rec_max_abs": [d["rec_max_abs"]]},
            "decision": "pass" if max(d["det_max_abs"], d["rec_max_abs"]) <= 1e-3 else "fail",
            "source": "results/export_parity.json",
        })  # fmt: skip
    if d := _json("results/loader_check.json"):
        out.append({
            "id": "gate/loader-sanity", "kind": "gate", "stage": "S2", "trained": True,
            "question": "Can the training loop learn at all, and does it feed what the engine sees?",
            "method": "train.py --sanity: batch range, equality with the engine input, CTC feasibility, overfit 64 crops",
            "where": "training/train.py::sanity",
            "metrics": {"overfit64_exact": [d["overfit64_exact"]], "infeasible": [d["infeasible_first_batch"]],
                        "equals_engine_input": [int(d["equals_engine_input"])], "val_twice_identical": [int(d["val_twice_identical"])]},
            "decision": "pass" if d["pass"] else "fail", "source": "results/loader_check.json",
        })  # fmt: skip
    if d := _json("data/packed/synth_zero_shot.json"):
        out.append({
            "id": "gate/synth-zero-shot", "kind": "gate", "stage": "data", "model": "pretrained crnn_mobilenet_v3_large",
            "data": f"{(_json('data/packed/synth_meta.json') or {}).get('n')} synthetic invoice words, "
                    f"{len([k for k in d if k not in SYNTH_KEYS])} OFL fonts",
            "question": "Is every font readable (no broken font or fallback glyphs) before it becomes training data?",
            "method": "zero-shot CER per font; gate: each font <= 2x the median",
            "where": "training/check_data.py::test_g_zero_shot_cer_per_font",
            "metrics": {k: [v] for k, v in d.items() if k not in ("model_sha256", "x_sha256", "pass")},
            "decision": _verdict(d, d["unreadable_share"] <= 0.02 and _fonts_ok(d)),
            "source": "data/packed/synth_zero_shot.json",
        })  # fmt: skip
    if (d := _json("data/packed/cord_zero_shot.json")) and (
        b := _json("data/packed/cord_build.json")
    ):
        out.append({
            "id": "gate/cord-crops", "kind": "gate", "stage": "data", "model": "pretrained crnn_mobilenet_v3_large",
            "data": f"CORD-v2 rev {b['revision'][:8]}: "
                    + ", ".join(f"{k} {v['kept']} of {v['words']} words" for k, v in b["sets"].items()),
            "question": "Are CORD crops cut and labelled right (no rotated or mis-scaled image) before they become replay data?",
            "method": "quad -> box -> the engine's crop; zero-shot CER per crop; gate: <= 5% unreadable, no image all unreadable",
            "where": "training/cord.py, training/check_data.py::test_h_zero_shot_flags_and_orientation",
            "metrics": {f"{k}_{m}": [d[k][m]] for k in b["sets"] for m in ("cer", "unreadable_share", "punct_recall")}
            | {f"{k}_oov_rate": [v["oov_rate"]] for k, v in b["sets"].items()}
            | {f"{k}_dropped_{tag}": [v["dropped"].get(r, 0)] for k, v in b["sets"].items()
               for tag, r in (("shared_photos", "photo also in a later split"), ("iiit_lookalikes", "looks like an IIIT test image"))},
            "decision": _verdict(d, all(d[k]["unreadable_share"] <= 0.05 and not d[k]["all_unreadable_images"] for k in b["sets"])),
            "source": "data/packed/cord_zero_shot.json",
        })  # fmt: skip
    if d := _json("results/replay_leak.json"):
        out.append({
            "id": "gate/replay-leak", "kind": "gate", "stage": "data",
            "data": ", ".join(f"{k} {v['n']}" for k, v in d["sets"].items()) + " replay crops vs IIIT test",
            "question": "Could a replay crop show the model an IIIT test image?",
            "method": "pHash of the packed content vs IIIT test: <= 6 bits, or <= 10 with the same word (plan §2b)",
            "where": "training/check_data.py::test_e_replay_never_looks_like_a_test_image",
            "metrics": {"hits": [d["hits"]], **{f"{k}_n": [v["n"]] for k, v in d["sets"].items()}},
            "decision": _verdict({"x_sha256": {k: v.get("x_sha256") for k, v in d["sets"].items()}}, d["hits"] == 0),
            "source": "results/replay_leak.json",
        })  # fmt: skip
    runs = [r for r in out if r.get("candidate") and "punct_drop_pt" in r["metrics"]]
    if runs:  # every candidate must keep its punctuation: the worst run decides (ablations don't)
        w = max(runs, key=lambda r: r["metrics"]["punct_drop_pt"][0])
        out.append({
            "id": "gate/cord-punct", "kind": "gate", "stage": "S2", "model": w["model"], "model_sha256": w["model_sha256"],
            "trained": True, "data": f"cord_dev crops; worst of {len(runs)} runs: {w['id']}",
            "question": "Did fine-tuning on IIIT (labels without punctuation) make the model forget punctuation?",
            "method": "punctuation char recall on cord_dev, pretrained baseline vs the saved checkpoint, same evaluation code",
            "where": "training/train.py::validate", "metrics": {"drop_pt": w["metrics"]["punct_drop_pt"]},
            "decision": "pass" if w["metrics"]["punct_drop_pt"][0] <= 2 else "fail", "source": w["source"],
        })  # fmt: skip
    return out


def derived_rows() -> list[dict]:
    """Experiments whose numbers are recomputed from saved files every sync."""
    out = []
    ev = ROOT / "results" / "eval"
    a = ev / f"val_onnx_rec_{PRETRAINED_REC_SHA[:8]}_preds.jsonl"  # same weights as docTR's
    b = next(
        iter(sorted(ev.glob("val_doctr_crnn_mobilenet_v3_large_*_preds.jsonl"))), ev / "missing"
    )
    if a.exists() and b.exists():
        pa, pb = (
            [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] for p in (a, b)
        )
        same = sum(x["pred"] == y["pred"] for x, y in zip(pa, pb, strict=True)) / len(pa)
        ca, cb = (
            json.loads(p.with_name(p.name.replace("_preds.jsonl", ".json")).read_text())["val"][
                "ci"
            ]["cer"][0]
            for p in (a, b)
        )
        out.append({
            "id": "exp/preprocess-parity", "kind": "experiment", "stage": "export",
            "question": "Does our OpenCV preprocessing read like docTR's torchvision preprocessing?",
            "method": "same 400 val crops, same weights: engine (cv2 resize, ONNX) vs docTR (torchvision, torch); gate agreement >= 98%, |dCER| <= 0.3 pt",
            "where": "src/ocr_engine/preprocess.py", "after": {"decode_agreement": round(same, 4), "delta_cer_pt": round(100 * (ca - cb), 2)},
            "decision": "pass: the engine can stand in for docTR in later measurements"
            if same >= 0.98 and abs(ca - cb) <= 0.003 else "fail",
            "source": f"{a.relative_to(ROOT).as_posix()} + {b.relative_to(ROOT).as_posix()}",
        })  # fmt: skip
    if d := _json(f"{EXP}/twopass_final.json"):
        out.append({
            "id": "exp/two-pass", "kind": "experiment", "stage": "detector",
            "question": "Tiny text in small images was lost once they stopped being enlarged: when should we read twice?",
            "method": "variants of the re-read rule (h<8..16 px, x2..x4) on 400 val crops + 6 small synthetic pages + 2 full pages",
            "where": "src/ocr_engine/detector.py::prob_map",
            "before": {"iiit_ci_exact": 0.853, "iiit_strict_exact": 0.743, "small_page_recall": 0.749},
            "after": {"iiit_ci_exact": d["iiit_val_ci_exact"], "iiit_strict_exact": d["iiit_val_strict_exact"], "small_page_recall": d["small_page_mean"]},
            "decision": "median box < 14 px (or none) -> re-read at up to 2x; x3/x4 cost ~1 pt on val; full pages unchanged",
            "source": f"{EXP}/twopass_final.json + twopass_variants_1.txt + twopass_variants_2.txt",
        })  # fmt: skip
    if d := _json(f"{EXP}/db_parity.json"):
        out.append({
            "id": "exp/db-parity", "kind": "experiment", "stage": "detector",
            "question": "Do our ~30 lines of DB post-processing give docTR's boxes?",
            "method": "same probability map through ours and docTR's DBPostProcessor, OCR and redaction thresholds, 2 pages",
            "where": "src/ocr_engine/detector.py::boxes",
            "before": {"matched_iou95": d["before_fix_matched_iou95"]}, "after": {"matched_iou95": d["min_matched_iou95"]},
            "decision": "binarise with >= and a 3x3 opening, as docTR does",
            "source": f"{EXP}/db_parity.json",
        })  # fmt: skip
    if d := _json(f"{EXP}/profile.json"):
        for page, v in d.items():
            out.append({
                "id": f"bench/profile/{page.split()[0]}", "kind": "bench", "stage": "latency", "model": "fp32 engine",
                "data": f"{page}, {v['hw'][0]}x{v['hw'][1]}",
                "question": "Where does a page's time go (read, redact, verify)?",
                "method": "engine.process() with each call wrapped in a timer, mean of 5 runs after 2 warm-up, default threads",
                "where": "results/experiments/scripts/profile_stages.py",
                "metrics": {"total_ms": [v["total_ms"]]} | {k: [ms] for k, ms in v["stages_ms"].items() if ms},
                "source": f"{EXP}/profile.json",
            })  # fmt: skip
    if d := _json("results/eda/summary.json"):
        out.append({
            "id": "gate/data-leaks", "kind": "gate", "stage": "data", "data": "IIIT-5K train 2000 / test 3000",
            "question": "Is the official benchmark leaky, and is our val split representative?",
            "method": "pHash train<->test, GT position in lexicons, chi2 split parity with reseeding",
            "where": "training/data.py, training/check_data.py",
            "metrics": {"test_imgs_with_train_lookalike_le6": [d["test_near_dup_le6"]], "gt_at_lexicon_index0_pct": [d["raw_idx0_pct"]],
                        "after_shuffle_index0_pct": [round(d["shuffled_idx0_small_pct"], 2)], "split_seed": [d["split_seed"]],
                        "test_oov_big_lexicon_pct": [round(d["test_oov_big_lexicon_pct"], 1)], "ctc_worst_L_plus_repeats": [d["ctc_worst_L_plus_repeats"]]}
                       | {f"view_{k}": [v] for k, v in d["views"].items()},
            "decision": "report test on nested views T0-T3; shuffle lexicons (seed 0); split seed 4 passes parity",
            "source": "results/eda/summary.json",
        })  # fmt: skip
    return out


# ---- backfill: measurements made on 23-24 Dec before the ledger existed --------------------------


def _x(id, stage, question, where, before, after, decision, source, method=""):  # noqa: A002
    return {"id": id, "kind": "experiment", "stage": stage, "question": question, "method": method,
            "where": where, "before": before, "after": after, "decision": decision, "source": source}  # fmt: skip


def _fix(n, where, problem, fix, test):
    return {"id": f"fix/{n}", "kind": "fix", "stage": n.split("-")[0], "question": problem, "where": where,
            "decision": fix, "source": test}  # fmt: skip


BACKFILL = [
    _x("exp/crop-mode", "detector", "Do single-word crops survive the 1024x1024 detector canvas?",
       "src/ocr_engine/detector.py::prob_map", {"cli_joined_eq_gt": 0.010}, {"cli_joined_eq_gt": 0.830},
       "never enlarge an image that fits; centre it on its border-median colour (black fill: 0.705, x2: 0.795)",
       f"{EXP}/cropmode_results.txt", "200 val crops through the full CLI: stretched vs native, fill median vs black"),
    _x("exp/merge-strings", "recognizer", "Wide crops are read in 6:1 pieces: does our merge equal docTR's?",
       "src/ocr_engine/recognizer.py::merge_strings", {"chains_differing_of_5000": 419, "correct_vs_truth": 0.59},
       {"chains_differing_of_5000": 0, "correct_vs_truth": 0.69},
       "exact port of docTR's opcode mid-cut and pruned search (no rapidfuzz); 0/20000 random pairs differ",
       f"{EXP}/merge_parity.txt (chains); correct_vs_truth: 24 Dec session measurement, not saved", "5000 noisy chains of overlapping reads; correct = merged string equals the word"),
    _x("exp/merge-speed", "recognizer", "Does the exact merge stay cheap on long tokens?",
       "src/ocr_engine/recognizer.py::merge_strings", {"ms_per_merge": 8.6}, {"ms_per_merge": 0.42},
       "docTR's pruned search order with an early break; parity unchanged", "audit 3 finding 5: 24 Dec session timing, not saved to a file"),
    _x("exp/wide-crop", "recognizer", "Read crops wider than 8:1 whole, or split them like docTR?",
       "src/ocr_engine/recognizer.py::split_wide", {"preproc_parity_delta_cer_pt": 0.41}, {"preproc_parity_delta_cer_pt": 0.0},
       "split into 6:1 pieces with 0.5 overlap and merge (whole: 'www.TopStockResearch.com' -> 'wmmopsiodinesendh.con')",
       "plan §4 Recognizer row (23 Dec measurement)"),
    _fix("audit2-1", "src/ocr_engine/image_io.py", "OpenCV ignored OPENCV_IO_MAX_IMAGE_PIXELS (set after import): BMP/TIFF/WebP had no size check",
         "decode accepts PNG and JPEG only, both size-checked from their headers", "tests/test_engine.py::test_formats_without_a_size_precheck_are_refused"),
    _fix("audit2-2", "src/ocr_engine/detector.py", "not enlarging small images lost tiny text (14x420 banner recall 0.88 -> 0.25)",
         "two passes: re-read at up to 2x when the median box is < 14 px", "tests/test_engine.py::test_tiny_text_in_a_small_image_is_read_at_twice_the_size"),
    _fix("audit2-3", "src/ocr_engine/detector.py", "binarisation differed from docTR: 0.71 of boxes matched at IoU 0.95",
         ">= threshold and a 3x3 opening", "training/test_doctr_parity.py::test_db_postprocessing_matches_doctr"),
    _fix("audit2-4", "src/ocr_engine/recognizer.py", "merge_strings duplicated or dropped characters when overlaps differ (419/5000 chains)",
         "docTR's opcode-based mid-cut", "tests/test_engine.py::test_merge_strings_cuts_mid_alignment_when_overlaps_differ"),
    _fix("audit2-5", "src/ocr_engine/engine.py", "residual check compared every word with every word (slow on dense pages)",
         "lower-case once, exact-match first, skip lengths that cannot reach 0.8", "tests/test_engine.py::test_residual_rule"),
    _fix("audit2-6", "tests/", "no test of the verify rule, the canvas fill colour, or padded golden inputs",
         "added the three tests and padded cases in tests/golden/parity.npz", "tests/test_engine.py::test_padded_inputs_match_doctr_reference_outputs"),
    _fix("audit2-7", "src/textrecognizer/cli.py", "nits: bool threads, zero-size crops, an input overwritten by another input's outputs",
         "each refused or guarded", "tests/test_cli.py::test_cli_refuses_to_overwrite_an_input_or_collide_by_case"),
    _fix("audit3-1", "src/ocr_engine/detector.py", "second pass was not truly 2x when the canvas could not hold it",
         "gain = min(2, canvas/size), skipped below 1.2", "tests/test_engine.py::test_second_pass_uses_the_gain_the_canvas_allows"),
    _fix("audit3-2", "src/ocr_engine/engine.py", "the verify pass re-ran the two-pass rule (up to 2 extra detector runs)",
         "verify reads at the detection's scale in one run", "tests/test_engine.py::test_verify_reads_again_at_the_detection_scale"),
    _fix("audit3-3", "tests/", "regressions in >=, the empty-crop guard, threads/env validation had no test",
         "tests added", "tests/test_engine.py::test_binarisation_keeps_pixels_equal_to_the_threshold"),
    _fix("audit3-4", "plan §9.3", "plan text still said 10 px / x2-3", "updated to 14 px, up to 2x", "plan §4, §9.3"),
    _fix("audit3-5", "src/ocr_engine/recognizer.py", "exact merge cost 8.6 ms per call",
         "pruned search order with early break (0.42 ms)", "training/test_doctr_parity.py::test_merge_strings_equals_doctr"),
    _fix("audit3-6", "src/ocr_engine/image_io.py", "a 36 MP 16-bit RGBA PNG passes the pixel cap but decodes to 288 MB",
         "cap decoded bytes (pixels x channels x bit depth) at 200 MB", "tests/test_engine.py::test_png_decoded_size_counts_bit_depth_and_channels"),
    _fix("audit3-7", "src/textrecognizer/cli.py", "the same file given twice (relative + absolute) was processed twice",
         "dedupe inputs by resolved path", "tests/test_cli.py::test_cli_one_file_named_twice_is_processed_once"),
    _fix("audit4-1", "training/train.py::Mix", "seeds shared 29 of 30 epoch orders (seed+epoch): the seed range used by the §4 rule came out too narrow",
         "rng seeded with [seed, epoch]", "training/check_data.py::test_k_seeds_do_not_share_epoch_orders"),
    _fix("audit4-2", "training/synth.py::allowed", "391 synth rows equal an IIIT test word once punctuation is stripped ('@18%' -> '18')",
         "ban the CharsetAdapter form too, in the corpus and the gate", "training/check_data.py::test_g_ban_survives_punctuation_stripping"),
    _fix("audit4-3", "training/synth.py::main", "renders wider than 8:1 were dropped: 75-88% of 14-15 char tokens (phones, GSTIN, invoice IDs)",
         "split such texts in half and render both (1348 splits), like the engine's 6:1 pieces", "data/packed/synth_render.json"),
    _fix("audit4-4", "training/check_data.py::test_i", "the packing gate passed with every content size set to 32x128",
         "assert sizes equal fit_pad's (mutation now fails: (32,128) != (32,48))", "training/check_data.py::test_i_packed_rows_equal_engine_preprocessing"),
    _fix("audit4-5", "training/check_data.py::test_g_zero_shot", "zero-shot font gate would read the fine-tuned rec.onnx later (trained on synth)",
         "pinned pretrained copy data/models/rec_pretrained.onnx by sha256; gate writes synth_zero_shot.json", "training/check_data.py::test_g_zero_shot_cer_per_font"),
    _fix("audit4-6", "training/pack.py", "a crash mid-pack could leave new images beside old labels",
         "write temporary files, os.replace at the end", "training/pack.py::pack"),
    _fix("audit4-7", "training/train.py", "mean/std typed in; sanity normalised both sides with the same constants",
         "train side from model.cfg, engine side from rec.onnx metadata", "results/loader_check.json"),
    _fix("audit4-8", "training/train.py::sanity", "the 1:1 check was 0.5 by construction",
         "share measured from the real loader's draws through the dataset index", "results/loader_check.json"),
    _fix("audit4-9", "training/synth.py::_amount", "'Rs.' and 'INR' were chosen but never applied", "prefix 'Rs.' (240 rows); INR is its own word", "data/packed/synth_y.npy"),
    _fix("audit4-11", "training/train.py", "no per-epoch confusions; img/s missed loader waits; lr logged one step late",
         "top-20 substitutions per epoch, timing includes the wait, lr before the scheduler step", "runs/<name>/log.jsonl"),
    _fix("audit4-12", "src/ocr_engine/NOTICE", "NOTICE did not list training/train.py (forked from docTR)", "line added", "src/ocr_engine/NOTICE"),
    _fix("audit4-13", "training/synth.py::render", "SourceCodePro rendered at ExtraLight (200); nothing bold",
         "own copy of docTR's renderer (pixel-identical on static fonts) sets weight 400/700: 2573 bold rows", "data/packed/synth_render.json"),
    _x("exp/ort-spinning", "latency", "Why is the verify pass's detector run 2-3x slower than the first one?",
       "src/ocr_engine/engine.py::_session_options", {"invoice_ms": 870.3, "dense_ms": 2154.8, "verify_detector_ms": 480.7},
       {"invoice_ms": 404.3, "dense_ms": 1555.4, "verify_detector_ms": 168.2},
       "allow_spinning=0: two ORT sessions run back to back, and a spinning idle pool stole the cores",
       f"{EXP}/profile_spinning_on.json -> {EXP}/profile.json", "same profile script, spinning on vs off, mean of 5 runs"),
    _x("exp/inpaint-ns", "redaction", "Why does a redacted banner keep a faint ghost of its text?",
       "src/ocr_engine/redact.py::inpaint_regions",
       {"banner_ghost_p95": 9.75, "typical_ghost_p95": 107.1, "typical_inpaint_ms": 268, "dense_inpaint_ms": 1131},
       {"banner_ghost_p95": 0.0, "typical_ghost_p95": 0.0, "typical_inpaint_ms": 218, "dense_inpaint_ms": 726},
       "Navier-Stokes instead of TELEA (TELEA carries the masked text's own colour into its fill), and every box masked "
       "before any is filled (one at a time, a word borrowed ink from its unmasked neighbour)",
       f"{EXP}/inpaint_ns.json", "3 pages; worst word's glyph-pixel p95 |dBGR| to its local background; contended machine"),
    _x("exp/threads", "latency", "Is ORT faster with an explicit thread count on this 8P+8E CPU?",
       "src/ocr_engine/engine.py::_session_options",
       {"p95_s_default": 0.892, "p50_s_default": 0.827},
       {"p95_s_16": 1.058, "p95_s_8": 1.156, "p95_s_4": 1.078},
       "no: the runtime default is fastest (p95 0.89 s vs 1.06-1.16 s); setting intra_op_num_threads drops ORT's "
       "own thread pinning. Default kept; OCR_THREADS stays for API workers that share a machine",
       f"{EXP}/threads_typical_24dec.csv", "typical_invoice.png, 12 timed runs after 3 warm-up per setting; contended machine"),
    _x("exp/preproc-ablation", "preprocess", "Do the spec's grayscale / sharpen steps help or hurt?",
       "src/ocr_engine/engine.py::EngineConfig",
       {"val_cer_pct": 2.66, "cord_dev_f1": 0.846},
       {"val_cer_pct_gray_sharpen": 2.56, "cord_dev_f1_gray_sharpen": 0.8544, "cord_dev_f1_sharpen": 0.849},
       "neither hurts, neither clearly helps: on word crops all variants are within noise (CER -0.10 [-0.84, +0.57] pt "
       "for both); on CORD dev pages grayscale+sharpen +0.83 [-0.11, +1.74] pt word F1 at tau 0.9 (it was +1.54 "
       "[0.38, 2.71] with the old step-min confidence). Same pages tau was tuned on, best of 3: kept off by default",
       f"{EXP}/preproc_ablation.json", "shipped models; 400 IIIT val crops (paired bootstrap) and 98 CORD dev pages end "
       "to end at the shipped tau (page bootstrap); re-run after the confidence change (exp/confidence-def)"),
    _x("exp/confidence-def", "recognizer", "Which word confidence should the JSON cut tau use?",
       "src/ocr_engine/recognizer.py::ctc_greedy",
       {"cord_dev_f1": 0.8257, "iiit_val_p_at_tau": 0.9884, "iiit_val_r_at_tau": 0.8525},
       {"cord_dev_f1": 0.846, "iiit_val_p_at_tau": 0.9973, "iiit_val_r_at_tau": 0.91},
       "docTR 1.2's: the weakest character, each the best step of its run. Ours took the weakest of all 32 steps, so "
       "a hesitant blank step marked sure reads unsure (and our docstring wrongly called it docTR's). F1 +2.04 "
       "[+1.25, +2.86] pt on CORD dev, each at its own rule-picked tau (0.8 -> 0.9); on IIIT val, where tau was not "
       "tuned, recall at the cut 85.3 -> 91.0% at higher precision. Adopted; tau re-swept by the same rule",
       f"{EXP}/confidence.json", "one engine pass per CORD dev page keeps both scores; page-clustered paired bootstrap; "
       "IIIT val photo-clustered; found by the word P/R-at-tau report (test_report.py)"),
    _x("exp/cord-crop-cer", "S2", "Did the IIIT fine-tunes read receipt crops better, though they did not ship?",
       "training/ship_rule.py",
       {"shipped_cer": 0.0094},
       {"s2_mbv3_s0_cer": 0.0069, "s2_mbv3_s1_cer": 0.0068, "s2_mbv3_s2_cer": 0.0069, "s2_vgg16_cer": 0.0039},
       "yes: mobilenet seeds -0.25 to -0.26 pt CER on cord_dev crops, every CI below 0 (photo-clustered, paired); fine-tuned vgg16 "
       "-0.56 [-0.81, -0.32]. Reported only: cord_dev also monitored punctuation during the recipe ablations",
       f"{EXP}/cord_crop_cer.json", "2,088 cord_dev crops through each ONNX export, case-insensitive alphanumerics; "
       "script results/experiments/scripts/cord_crop_cer.py"),
    _x("exp/int8-variants", "int8", "INT8 missed its gates: is one part of the graph to blame?",
       "training/quantize.py",
       {"det_boxes_iou90": 0.5119, "rec_agree": 0.9576},
       {"det_boxes_iou90": 0.5087, "rec_agree": 0.9602},
       "no: keeping the DBNet head in FP32 changes nothing and Conv-only is worse (39.4%); the loss is spread through "
       "the MobileNetV3 backbone. INT8 fails its gates, so only FP32 ships",
       f"{EXP}/int8_variants.json", "one variable at a time; 30 CORD dev pages, 3,088 crops; same calibration as quantize.py"),
    _x("exp/large-page-small-text", "redaction", "A4 at 300 dpi is read at 0.29x: does small print survive text removal?",
       "src/ocr_engine/detector.py::prob_map",
       {"a4_normal_8px_kept": 0.0018, "a4_dense_8px_kept": 0.9881, "a4_dense_12px_kept": 0.2340, "a4_dense_16px_kept": 0.0},
       {"halves_dense_8px_kept": 0.0609, "halves_dense_12px_kept": 0.0},
       "a known limit, documented and not fixed: capitals from 16 px (~1/220 of the long side) leave nothing, smaller "
       "dense print can stay. Tiling every page read below 0.35x would fix it but would change 15 of the 100 CORD test pages, scored once",
       f"{EXP}/large_page_limit.json", "synthetic Hershey pages, ordinary and dense 1 px-stroke layouts, caps 8-24 px; "
       "kept = >50% of a word's ink pixels still dark after OCREngine.process; script results/experiments/scripts/large_page_limit.py"),
    _x("exp/tilt-slice", "test", "How does the shipped model read tilted and curved words?",
       "src/ocr_engine/recognizer.py (reads each crop as a straight 32 px strip)",
       {"straight_under_5deg": 0.8574, "all_T0": 0.8237},
       {"tilt_15_30deg": 0.4923, "tilt_30deg_plus": 0.0286, "curved": 0.1351, "T0_if_these_read_right": 0.8673},
       "a known limit, documented and not fixed: the 174 words tilted 15 degrees or more or curved hold 131 of the 529 "
       "test errors; turning the crop first may help, but its angle cannot be chosen by confidence alone",
       f"{EXP}/tilt_slice.json", "tilt and bend from IIIT-5K's letter boxes; reads from the one test run of the shipped "
       "model (no new run); script results/experiments/scripts/tilt_slice.py"),
    _fix("audit5-B1", "training/evaluate.py", "every exported recognizer is rec.onnx: the second test run would overwrite the first's predictions",
         "eval files named <split>_<tag>_<sha8>; preprocess parity pinned to the pretrained sha", "training/test_ledger.py::test_two_models_with_one_file_name_stay_two_rows"),
    _fix("audit5-B2", "src/ocr_engine/image_io.py", "gray+alpha (and RGB+tRNS) PNGs decode to 4 channels but were counted as 2 (3)",
         "count channels as OpenCV returns them", "tests/test_engine.py::test_png_decoded_size_counts_bit_depth_and_channels"),
    _fix("audit5-B3", "training/check_data.py", "synth font gate could never show fail (verdict hard-coded in the ledger)",
         "the gate writes its verdict; ledger and report read it", "private dashboard tests: test_report_gates_follow_their_verdicts"),
    _fix("audit5-B4", "training/report.py", "latency gate showed whichever typical-page bench row came last",
         "newest row of the shipped config (fp32, default threads)", "private dashboard tests: test_report_gates_follow_their_verdicts"),
    _fix("audit5-R2", "src/ocr_engine/engine.py", "ORT thread spinning: the verify detector run took 443 ms instead of 167",
         "allow_spinning=0 (invoice 870 -> 404 ms)", "results/experiments/profile.json"),
    _fix("audit5-R3", "src/ocr_engine/image_io.py", "a 16-bit RGB A4 scan at 600 dpi (35 MP, 209 MB) was refused with an unclear message",
         "cap 300 MB, 16-bit shifted in place, message says how to fix the file", "tests/test_engine.py::test_png_decoded_size_counts_bit_depth_and_channels"),
    _fix("audit5-R4", "training/test_ledger.py", "the report test synced into the real ledger",
         "ledger path read at call time; test uses tmp_path", "private dashboard tests: test_report_shows_every_ledger_id"),
    _fix("audit5-R5", "training/pack.py", "a half-finished file swap could pair new images with old labels",
         "meta (replaced last) holds the x/y sha256; Packed and the gates refuse a mismatch", "training/pack.py::check_packed"),
]  # fmt: skip


def sync(path: Path | None = None) -> int:
    path = path or LEDGER
    last = latest(path)
    return sum(append(r, path, last) for r in [*BACKFILL, *derived_rows(), *file_rows()])


if __name__ == "__main__":
    print(f"ledger: {sync()} new rows, {len(latest())} ids, {LEDGER.relative_to(ROOT)}")
