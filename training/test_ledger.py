"""Ledger: append-only history, idempotent sync, rows equal to their source files."""

import json
import os

import pytest

from training import ledger
from training.data import ROOT


def _row(i, v):
    return {
        "id": f"x/{i}",
        "kind": "experiment",
        "stage": "S0",
        "question": "q",
        "source": "s",
        "after": {"v": v},
    }


def test_append_keeps_history_and_latest_is_the_last_row_per_id(tmp_path):
    p = tmp_path / "l.jsonl"
    assert ledger.append(_row(1, 1), p) and ledger.append(_row(2, 5), p)
    assert not ledger.append(_row(1, 1), p)  # same content: nothing written
    assert ledger.append(_row(1, 2), p)
    assert len(ledger.rows(p)) == 3
    assert {k: r["after"]["v"] for k, r in ledger.latest(p).items()} == {"x/1": 2, "x/2": 5}


@pytest.mark.parametrize("bad", [{"kind": "nope"}, {"question": ""}, {"extra": 1}])
def test_append_refuses_malformed_rows(tmp_path, bad):
    with pytest.raises(ValueError):
        ledger.append(_row(1, 1) | bad, tmp_path / "l.jsonl")


def test_sync_twice_adds_nothing(tmp_path):
    p = tmp_path / "l.jsonl"
    assert ledger.sync(p) > 0
    before = ledger.latest(p)
    assert ledger.sync(p) == 0 and ledger.latest(p) == before


def test_eval_rows_equal_their_source_files():
    rows = [
        r
        for r in ledger.file_rows()
        if r["kind"] == "eval" and r["source"].startswith("results/eval/")
    ]
    assert rows, "no eval results to check"
    for r in ledger.file_rows():  # CORD rows: page-level metrics straight from their file
        if r["id"].startswith("eval/cord-"):
            src = json.loads((ROOT / r["source"]).read_text())["rows"]
            assert all(
                r["metrics"][f"{row}_{m}"] == v[m]
                for row, v in src.items()
                for m in ("precision", "recall", "f1")
            )
    for r in rows:
        src = json.loads((ROOT / r["source"]).read_text())
        view = r["id"].split("/")[1]
        for mode in ("ci", "cs"):
            for k, v in src[view][mode].items():
                assert r["metrics"][f"{mode}_{k}"] == (v if isinstance(v, list) else [v]), (
                    r["id"],
                    k,
                )
        assert r["model_sha256"] == src["sha256"]
        assert r["trained"] == ("pretrained" not in src.get("weights", "docTR pretrained"))


def test_two_models_with_one_file_name_stay_two_rows(tmp_path):
    """Every export is rec.onnx: eval files carry the model hash so neither overwrites the other."""
    base = {"model": "onnx:src/ocr_engine/models/rec.onnx", "split": "val", "seconds": 1.0}
    view = {"n": 4, "ci": {"acc": [0.5, 0.4, 0.6]}, "cs": {"acc": [0.5, 0.4, 0.6]}}
    ids = set()
    for sha, w in (("a" * 64, "docTR pretrained"), ("b" * 64, "runs/x/best.pt")):
        f = tmp_path / f"val_onnx_rec_{sha[:8]}.json"
        f.write_text(json.dumps(base | {"sha256": sha, "weights": w, "val": view}))
        (r,) = ledger.from_eval(f)
        ids.add(r["id"])
        assert r["trained"] == (w != "docTR pretrained") and r["stage"] == (
            "S2" if r["trained"] else "S0"
        )
    assert ids == {"eval/val/val_onnx_rec@aaaaaaaa", "eval/val/val_onnx_rec@bbbbbbbb"}


def test_bench_rows_carry_their_recognizer_and_window(tmp_path):
    """Rows from before the rec column timed the shipped mobilenet; add_row keeps every old column."""
    from training.benchmark import add_row

    f = tmp_path / "bench.csv"
    base = {"cpu": "x", "vnni": "none", "page": "p_typical.png", "hw": "1x1", "words": "5", "precision": "fp32",
            "threads": "default", "runs": "3", "load_s": "0.1", "p50_s": "1", "p95_s": "1", "mean_s": "1",
            "peak_rss_mb": "500", "gate_pass": "False"}  # fmt: skip
    add_row(f, base | {"retired": "kept"})
    add_row(f, base | {"rec": "crnn_vgg16_bn d564ac30 det 3b948744", "window": "quiet"})
    rows = ledger.from_bench(f)
    assert [r["model"] for r in rows] == [
        "fp32 engine, crnn_mobilenet_v3_large",
        "fp32 engine, crnn_vgg16_bn",
    ]
    assert "window=quiet" in rows[1]["method"] and "window" not in rows[0]["method"]
    assert "retired" in f.read_text() and not f.with_suffix(".tmp").exists()


def test_tests_gate_goes_stale_when_files_change_after_the_run_started(monkeypatch):
    fake = {"started": 100.0, "suites": {"ruff check": {"exit": 0, "summary": "ok"}}}
    real = ledger._json
    monkeypatch.setattr(
        ledger, "_json", lambda rel: fake if rel == "results/tests.json" else real(rel)
    )
    gate = lambda: next(r for r in ledger.file_rows() if r["id"] == "gate/tests")["decision"]  # noqa: E731
    monkeypatch.setattr(ledger, "newest_change", lambda skip=(): 99.0)
    assert gate() == "pass"
    fake["suites"]["ruff check"]["exit"] = 1
    assert gate() == "fail"
    monkeypatch.setattr(ledger, "newest_change", lambda skip=(): 101.0)
    assert gate().startswith("stale")


def test_zip_gate_needs_every_check_and_goes_stale_when_shipped_files_change(monkeypatch):
    fake = {"built": 100.0, "files": 9, "refused": [], "zip": "z.zip", "bytes": 2**20, "sha256": "ab" * 32,
            "install": {"venv": "ok", "tests": "ok"}}  # fmt: skip
    real = ledger._json
    monkeypatch.setattr(
        ledger, "_json", lambda rel: fake if rel == "results/zip_report.json" else real(rel)
    )
    gate = lambda: next(r for r in ledger.file_rows() if r["id"] == "gate/zip")["decision"]  # noqa: E731
    monkeypatch.setattr(ledger, "newest_change", lambda skip=(): 99.0)
    assert gate().startswith("pending: Docker")  # the lean venv alone is not the ZIP gate
    fake["install"]["docker"] = "ok"
    assert gate().startswith("pass")
    fake["install"] = {"error": "x"}
    assert gate().startswith("fail: install")
    fake["install"], fake["refused"] = (
        {"venv": "ok", "docker": "ok"},
        [["docs/private/a", "private"]],
    )
    assert gate().startswith("fail: refused")
    fake["refused"] = []
    monkeypatch.setattr(ledger, "newest_change", lambda skip=(): 101.0)
    assert gate().startswith("stale")


def test_newest_change_sees_deletes_and_can_leave_files_out(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    (tmp_path / "training").mkdir()
    keep, private = tmp_path / "training" / "a.py", tmp_path / "training" / "report.py"
    for f in (keep, private):
        f.write_text("x")
        os.utime(f, (100, 100))
    os.utime(private, (300, 300))
    os.utime(tmp_path / "training", (100, 100))
    assert ledger.newest_change() == 300
    assert ledger.newest_change(("training/report.py",)) == 100
    keep.unlink()  # a delete changes only the folder's mtime
    assert ledger.newest_change(("training/report.py",)) > 300


@pytest.mark.skipif(not (ROOT / "data").exists(), reason="no data/ folder (the ZIP ships none)")
def test_gate_file_that_judged_other_packed_files_is_stale():
    synth = json.loads((ROOT / "data" / "packed" / "synth_meta.json").read_text())["x_sha256"]
    assert ledger._verdict({"x_sha256": {"synth": synth}}, True) == "pass"
    assert ledger._verdict({"x_sha256": {"synth": synth}}, False) == "fail"
    assert ledger._verdict({"x_sha256": {"synth": "0" * 64}}, True).startswith("stale")
    assert ledger._verdict({}, True).startswith("stale")  # a file that names nothing proves nothing


def test_run_row_measures_punctuation_drop_from_its_own_baseline(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    (run / "meta.json").write_text(
        json.dumps(
            {"args": {"arch": "a", "lr": 1, "batch": 1, "seed": 0}, "rows": {}, "device": "cpu"}
        )
    )
    log = [
        {"baseline": {"cer": 0.03, "punct_recall": 0.93}},
        {"epoch": 0, "cer": 0.02, "punct_recall": 0.92, "saved": True},
        {"epoch": 1, "cer": 0.025, "punct_recall": 0.80, "saved": False},
    ]
    (run / "log.jsonl").write_text("\n".join(map(json.dumps, log)))
    m = ledger.from_run(run)[0]["metrics"]
    assert m["punct_drop_pt"] == [1.0] and m["baseline_cer"] == [
        0.03
    ]  # the saved epoch, not the last
    assert m["epochs_run"] == [2]  # the baseline line is not an epoch


def test_only_recipe_runs_are_candidates():
    """Ablation runs (a recipe flag off, or logged before the flags existed) never decide a gate."""
    assert ledger._recipe({"freeze_bn": True, "restore_punct": True})
    assert not ledger._recipe({"freeze_bn": True, "restore_punct": False})
    assert not ledger._recipe({})


def test_only_finished_runs_can_be_candidates():
    """A run still training (or crashed) never counts: all epochs ran, or early stop fired."""
    a = {"epochs": 30, "patience": 2}
    loss = lambda *v: [{"val_loss": x} for x in v]  # noqa: E731
    assert ledger._finished(a, loss(*range(30, 0, -1)))  # every epoch ran
    assert ledger._finished(a, loss(3, 2, 2.5, 2.4))  # 2 epochs without a new best
    assert not ledger._finished(a, loss(3, 2, 2.5))  # still training


def test_ship_rule_row_goes_stale_when_its_candidates_change(monkeypatch):
    """A run retrained, added or deleted after ship_rule ran marks gate/ship-rule stale."""
    gone = {
        "id": "train/gone",
        "kind": "train",
        "candidate": True,
        "source": "runs/__deleted_for_test__",
    }
    assert ledger.candidates([gone]) == {}  # no checkpoint on disk -> not a candidate
    sel = {"models": {"p": {"trained": False, "val_cer": 0.03}}, "rule4": None, "ship": "p", "ship_onnx": "m",
           "ship_sha256": "s", "data": "d", "rule": "r", "bias": "b"}  # fmt: skip
    real = ledger._json
    monkeypatch.setattr(
        ledger, "_json", lambda rel: dict(sel) if rel == "results/selection.json" else real(rel)
    )
    now = {n: r["model_sha256"] for n, r in ledger.candidates(ledger.file_rows()).items()}
    for cands, stale in [(now, False), (now | {"extra_run": "0" * 64}, True)]:
        sel |= {"decision": "fail: x", "candidates": cands}
        row = next(r for r in ledger.file_rows() if r["id"] == "gate/ship-rule")
        assert row["decision"].startswith("stale") == stale


def test_residual_gate_needs_reads_samples_and_the_same_engine(monkeypatch):
    """Audit 11 #2 and #5: the board follows the ledger verdict; a run where Tesseract read almost
    nothing cannot pass; a report written under another engine fingerprint is stale."""
    check = pytest.importorskip("training.check", reason="private terminal board, not shipped")

    fake = {"tesseract": "tesseract v5", "engine": "e1", "samples": {"a.png": {"left": []}},
            "cord_test": {"gt_words": 900, "tesseract_read": 500, "left": 0, "residual_pct": 0.0}}  # fmt: skip
    real = ledger._json
    monkeypatch.setattr(
        ledger, "_json", lambda rel: fake if rel == "results/redaction_residual.json" else real(rel)
    )
    monkeypatch.setattr(ledger, "engine_fingerprint", lambda: "e1")

    def verdict():
        L = {r["id"]: r for r in ledger.file_rows()}
        return L["gate/redaction-residual"]["decision"], next(
            s for s, name, *_ in check.board(L) if name == "Redaction residual"
        )

    decision, board = verdict()
    assert decision.startswith("pass") and board == "pass"
    fake["samples"]["a.png"]["left"] = ["TOTAL"]
    assert verdict()[1] == "fail"  # 0.0% on CORD, but a word survived on a sample page
    fake["samples"]["a.png"]["left"] = []
    fake["cord_test"]["tesseract_read"] = 0
    assert verdict()[1] == "fail"  # nothing read, nothing proven
    fake["cord_test"]["tesseract_read"] = 500
    monkeypatch.setattr(ledger, "engine_fingerprint", lambda: "e2")
    assert verdict()[1] == "stale"


def test_engine_fingerprint_follows_config_but_not_tau(monkeypatch):
    from dataclasses import replace

    import ocr_engine

    real, base = ocr_engine.EngineConfig, ledger.engine_fingerprint()
    monkeypatch.setattr(ocr_engine, "EngineConfig", lambda: replace(real(), tau=0.123))
    assert ledger.engine_fingerprint() == base  # tau is checked by gate/tau itself
    monkeypatch.setattr(ocr_engine, "EngineConfig", lambda: replace(real(), crop_pad=0.5))
    assert ledger.engine_fingerprint() != base


def test_rule_d_runs_are_never_ship_rule_candidates(tmp_path):
    """A --no-iiit run has the recipe flags on but is judged by training/d_rule.py, not the ship rule."""
    run = tmp_path / "d"
    run.mkdir()
    a = {"arch": "a", "lr": 1, "batch": 1, "seed": 0, "epochs": 1, "patience": 5}
    a |= {"freeze_bn": True, "restore_punct": True}
    log = [{"epoch": 0, "cer": 0.02, "val_loss": 1.0, "saved": True}]
    (run / "log.jsonl").write_text("\n".join(map(json.dumps, log)))
    for no_iiit, candidate in ((False, True), (True, False)):
        meta = {"args": a | {"no_iiit": no_iiit}, "rows": {}, "device": "cpu"}
        (run / "meta.json").write_text(json.dumps(meta))
        assert ledger.from_run(run)[0]["candidate"] is candidate


def test_d_rule_row_carries_every_seed_difference(monkeypatch):
    d = {
        "rule": "r",
        "decision": "fail: keep",
        "seeds": {
            "0": {"minus_shipped": {"cord_e2e_f1": [0.03, 0.02, 0.04], "punct_recall_pt": 2.5}}
        },
    }
    real = ledger._json
    monkeypatch.setattr(
        ledger, "_json", lambda rel: d if rel == "results/d_rule.json" else real(rel)
    )
    row = next(r for r in ledger.file_rows() if r["id"] == "gate/d-rule")
    assert row["decision"] == "fail: keep"
    assert row["metrics"] == {
        "s0_minus_shipped_cord_e2e_f1": [0.03, 0.02, 0.04],
        "s0_minus_shipped_punct_recall_pt": [2.5],
    }
