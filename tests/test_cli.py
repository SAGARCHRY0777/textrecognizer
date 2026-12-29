import json
import shutil

import cv2
import pytest

from textrecognizer.cli import main

from .conftest import SAMPLES


def test_cli_writes_both_files_next_to_input(tmp_path):
    src = tmp_path / "page.png"
    shutil.copy(SAMPLES / "synthetic_invoice.png", src)
    assert main([str(src)]) == 0
    words = json.loads((tmp_path / "page_text.json").read_text(encoding="utf-8"))
    assert words and all(
        set(w) == {"word", "bounding_box"} and len(w["bounding_box"]) == 4 for w in words
    )
    red = cv2.imread(str(tmp_path / "page_redacted.png"), cv2.IMREAD_UNCHANGED)
    assert red.shape == cv2.imread(str(src)).shape  # same size, 3 channels


def test_cli_bad_input_exits_nonzero(tmp_path, capsys):
    bad = tmp_path / "bad.png"
    bad.write_text("definitely not a png")
    assert main([str(bad), str(tmp_path / "missing.png")]) == 1
    err = capsys.readouterr().err
    assert "bad.png" in err and "missing.png" in err
    assert not (tmp_path / "bad_text.json").exists()


def test_cli_usage_error_exits_2():
    with pytest.raises(SystemExit) as e:
        main([])
    assert e.value.code == 2


def test_cli_refuses_two_inputs_with_the_same_outputs(tmp_path, capsys):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        shutil.copy(SAMPLES / "synthetic_invoice.png", tmp_path / d / "page.png")
    out = tmp_path / "out"
    assert (
        main([str(tmp_path / "a/page.png"), str(tmp_path / "b/page.png"), "--out-dir", str(out)])
        == 2
    )
    assert "same outputs" in capsys.readouterr().err and not out.exists()


def test_cli_refuses_to_overwrite_an_input_or_collide_by_case(tmp_path, capsys):
    shutil.copy(SAMPLES / "synthetic_invoice.png", tmp_path / "scan.png")
    shutil.copy(SAMPLES / "synthetic_invoice.png", tmp_path / "scan_redacted.png")
    before = (tmp_path / "scan_redacted.png").read_bytes()
    assert main([str(tmp_path / "scan.png"), str(tmp_path / "scan_redacted.png")]) == 2
    assert "overwritten" in capsys.readouterr().err
    assert (tmp_path / "scan_redacted.png").read_bytes() == before

    for d, name in (("a", "Page.png"), ("b", "page.png")):
        (tmp_path / d).mkdir()
        shutil.copy(SAMPLES / "synthetic_invoice.png", tmp_path / d / name)
    out = tmp_path / "out"
    args = [str(tmp_path / "a/Page.png"), str(tmp_path / "b/page.png"), "--out-dir", str(out)]
    assert main(args) == 2
    assert "same outputs" in capsys.readouterr().err and not out.exists()


def test_cli_one_bad_image_does_not_stop_the_batch(tmp_path, capsys):
    import struct

    bomb = tmp_path / "bomb.png"  # BMP header claiming 30000 x 30000, with a .png name
    bmp = b"BM" + struct.pack("<IHHI", 0, 0, 0, 54)
    bmp += struct.pack("<IiiHHIIiiII", 40, 30000, 30000, 1, 24, 0, 0, 0, 0, 0, 0)
    bomb.write_bytes(bmp + b"\x00" * 1024)
    good = tmp_path / "good.png"
    shutil.copy(SAMPLES / "synthetic_invoice.png", good)
    assert main([str(bomb), str(good)]) == 1
    err = capsys.readouterr().err
    assert "bomb.png" in err and "not a PNG" in err  # warned by magic bytes, then failed cleanly
    assert (tmp_path / "good_text.json").exists() and (tmp_path / "good_redacted.png").exists()


def test_cli_bad_config_exits_2(capsys):
    assert main([str(SAMPLES / "synthetic_invoice.png"), "--max-side", "10"]) == 2
    assert "max_side" in capsys.readouterr().err


def test_cli_unicode_name_on_a_non_utf8_console(tmp_path):
    import os
    import subprocess
    import sys

    src = tmp_path / "請求書.png"
    shutil.copy(SAMPLES / "synthetic_invoice.png", src)
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    r = subprocess.run(
        [sys.executable, "-m", "textrecognizer", str(src)], env=env, capture_output=True
    )
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    assert (tmp_path / "請求書_text.json").exists() and (tmp_path / "請求書_redacted.png").exists()


def test_cli_one_file_named_twice_is_processed_once(tmp_path, monkeypatch, capsys):
    shutil.copy(SAMPLES / "synthetic_invoice.png", tmp_path / "page.png")
    monkeypatch.chdir(tmp_path)
    assert main(["page.png", str(tmp_path / "page.png")]) == 0
    assert capsys.readouterr().out.count("page.png:") == 1
    assert (tmp_path / "page_text.json").exists()


def test_cli_leaves_no_new_json_when_the_image_cannot_be_written(tmp_path, capsys):
    """Bug hunt 24 Dec: the JSON was written before the PNG, so a failed PNG write left a fresh
    JSON beside an old (or no) redacted image."""
    shutil.copy(SAMPLES / "synthetic_invoice.png", tmp_path / "q.png")
    (tmp_path / "q_redacted.png").mkdir()  # the image write fails: a folder is in the way
    assert main([str(tmp_path / "q.png")]) == 1
    assert "q_redacted.png" in capsys.readouterr().err
    assert not (tmp_path / "q_text.json").exists()


def test_cli_precision_flag_is_case_insensitive(tmp_path):
    shutil.copy(SAMPLES / "synthetic_invoice.png", tmp_path / "p.png")
    assert main([str(tmp_path / "p.png"), "--precision", "FP32"]) == 0
