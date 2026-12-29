"""scripts/make_zip.py: the allowlist, the second check on every collected file, and the +x bit."""

import hashlib
import zipfile
from pathlib import Path

import pytest

from scripts import make_zip


def _tree(root, files: dict[str, bytes]):
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def test_only_allowlisted_files_are_collected(tmp_path):
    _tree(tmp_path, {
        "src/ocr_engine/a.py": b"x", "src/ocr_engine/__pycache__/a.pyc": b"x", "README.md": b"x",
        "NOTES.md": b"x", "docs/EDA.md": b"x", "docs/private/STATUS.md": b"x", "data/manifest.csv": b"x",
        "results/eval/val_x.json": b"{}", "results/eval/val_x_preds.jsonl": b"x", "p13_input.png": b"x",
        "training/ledger.py": b"x", "training/report.py": b"x", "training/check.py": b"x",
        "training/notes.ipynb": b"x", "training/runs/best.pt": b"x", "src/textrecognizer.egg-info/PKG-INFO": b"x",
        "samples/a.png": b"x", "samples/a_redacted.png": b"x", "samples/a_text.json": b"x", "tests/golden/g.json": b"x",
        "samples/outputs/a_text.json": b"x", "samples/outputs/a_redacted.png": b"x", "samples/outputs/notes.txt": b"x",
        "samples/answers.csv": b"x", "samples/notes.csv": b"x", "tests/pages/p.png": b"x",
        "samples/outputs/a_answer.png": b"x", "samples/README.md": b"x", "docs/pipeline.png": b"x",
        "scripts/make_doc_figures.py": b"x",
    })  # fmt: skip
    got = {p.relative_to(tmp_path).as_posix() for p in make_zip.collect(tmp_path)}
    assert got == {
        "src/ocr_engine/a.py", "README.md", "docs/EDA.md", "results/eval/val_x.json", "training/ledger.py",
        "samples/a.png", "tests/golden/g.json", "samples/outputs/a_text.json", "samples/outputs/a_redacted.png",
        "samples/answers.csv", "tests/pages/p.png", "samples/outputs/a_answer.png", "samples/README.md",
        "docs/pipeline.png", "scripts/make_doc_figures.py",
    }  # fmt: skip


def test_private_paths_iiit_pixels_and_label_files_are_refused(tmp_path):
    iiit_bytes, train_bytes = b"\x89PNG pretend IIIT crop", b"\x89PNG pretend IIIT train crop"
    _tree(tmp_path, {
        "tests/pages/innocent_name.png": iiit_bytes, "samples/ok.png": b"\x89PNG synthetic",
        "samples/1002_1.png": iiit_bytes, "samples/answers.csv": b"image,label\n1002_1.png,PRIVATE\n",
        "samples/9_9.png": train_bytes,
        "docs/private/status.html": b"x", "results/eval/v_preds.jsonl": b"x", "training/check.py": b"x",
        "results/eval/v.json": f'{{"model": "{Path.home()}/x.onnx"}}'.encode(),
        "docs/A.md": str(make_zip.ROOT / "x").replace("\\", "\\\\").upper().encode(),
    })  # fmt: skip
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    iiit = {  # the manifest's hashes and names, as the build reads them
        hashlib.sha256(iiit_bytes).hexdigest(): "test/1002_1.png",
        hashlib.sha256(train_bytes).hexdigest(): "train/9_9.png",
    }
    refused = dict(make_zip.refusals(tmp_path, files, iiit))
    assert set(refused) == {
        "tests/pages/innocent_name.png",
        "samples/9_9.png",
        "docs/private/status.html",
        "results/eval/v_preds.jsonl",
        "training/check.py",
        "results/eval/v.json",
        "docs/A.md",
    }
    assert (
        "IIIT" in refused["tests/pages/innocent_name.png"]
    )  # caught by content, whatever its name
    # only a test image listed in samples/answers.csv may ship, and only in samples/ (scripts/make_examples.py)
    assert "samples/1002_1.png" not in refused


def test_samples_must_ship_complete(tmp_path):
    _tree(tmp_path, {"samples/a.png": b"x", "samples/b.png": b"x", "samples/outputs/a_text.json": b"[]",
                     "samples/a_redacted.png": b"x",  # a reviewer's Quickstart run: never ships, never blocks
                     "samples/outputs/zz_redacted.png": b"x",
                     "samples/answers.csv": b"image,label\na.png,A\nc.png,C\n"})  # fmt: skip
    assert dict(make_zip.samples_incomplete(tmp_path)) == {
        "samples/b.png": "no row in samples/answers.csv",
        "samples/c.png": "listed in samples/answers.csv but missing",
        "samples/outputs/a_redacted.png": "missing output of a shipped example",
        "samples/outputs/a_answer.png": "missing output of a shipped example",
        "samples/outputs/zz_redacted.png": "output of an image not in samples/answers.csv",
        "samples/README.md": "missing: the gallery of the examples",
    }
    (tmp_path / "samples/b.png").unlink()
    (tmp_path / "samples/outputs/zz_redacted.png").unlink()
    (tmp_path / "samples/answers.csv").write_text("image,label\na.png,A\n")
    for rel in (
        "samples/outputs/a_redacted.png",
        "samples/outputs/a_answer.png",
        "samples/README.md",
    ):
        (tmp_path / rel).write_bytes(b"x")
    assert make_zip.samples_incomplete(tmp_path) == []


def test_launcher_keeps_its_executable_bit(tmp_path):
    _tree(tmp_path, {"textrecognizer": b"#!/usr/bin/env python3\n", "README.md": b"x"})
    out = tmp_path / "dist" / "t.zip"
    make_zip.write_zip(tmp_path, make_zip.collect(tmp_path), out)
    infos = zipfile.ZipFile(out).infolist()
    assert {(i.create_system, i.date_time) for i in infos} == {(3, make_zip.FIXED_TIME)}
    modes = {i.filename: i.external_attr >> 16 for i in infos}
    assert modes == {
        "textrecognizer/textrecognizer": 0o100755,
        "textrecognizer/README.md": 0o100644,
    }


RAW = make_zip.ROOT.parent / "data" / "IIIT5K-Word_V3.0" / "IIIT5K" / "train" / "1009_2.png"


@pytest.mark.skipif(not RAW.exists(), reason="needs the raw IIIT-5K data (not shipped)")
def test_the_real_manifest_names_every_iiit_image_by_its_bytes():
    hashes = make_zip.iiit_hashes(make_zip.ROOT)
    assert len(hashes) == 5000 and hashlib.sha256(RAW.read_bytes()).hexdigest() in hashes
