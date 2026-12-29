import ast
import math
import shutil
import struct
import subprocess
import sys
import zlib

import cv2
import numpy as np
import pytest

from ocr_engine import decode, encode_png
from ocr_engine.detector import Detector, ProbMap
from ocr_engine.preprocess import Fit, fit_pad, resize_pad
from ocr_engine.recognizer import ctc_greedy

from .conftest import ROOT

FORBIDDEN = {
    "torch",
    "torchvision",
    "doctr",
    "fastapi",
    "starlette",
    "uvicorn",
    "argparse",
    "textrecognizer",
    "pydantic",
    "training",
}


# ---------- architecture boundary ----------
def test_engine_never_imports_interfaces_or_torch():
    for py in (ROOT / "src" / "ocr_engine").glob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        names = {
            a.name.split(".")[0]
            for n in ast.walk(tree)
            if isinstance(n, ast.Import)
            for a in n.names
        }
        names |= {
            n.module.split(".")[0]
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom) and n.module and n.level == 0
        }
        assert not names & FORBIDDEN, f"{py.name} imports {names & FORBIDDEN}"


def test_engine_import_pulls_no_heavy_modules_transitively():
    code = "import sys, ocr_engine; bad = {'torch', 'fastapi', 'doctr'} & set(sys.modules); assert not bad, bad"
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------- preprocessing (docTR Resize rules) ----------
def test_fit_pad_recognizer_pads_right_bottom_with_zero():
    img = np.full((20, 40, 3), 200, np.uint8)  # 1:2 -> fits 32x64 inside 32x128
    out = resize_pad(img)
    assert out.shape == (32, 128, 3)
    assert out[:, :64].min() == 200 and out[:, 64:].max() == 0


def test_fit_pad_detector_centres_with_ceil_on_top_left():
    canvas, fit = fit_pad(np.full((300, 601, 3), 9, np.uint8), (1024, 1024), symmetric=True)
    nh = int(1024 * 300 / 601)
    assert (fit.content_h, fit.content_w) == (nh, 1024)
    assert fit.top == math.ceil((1024 - nh) / 2) and fit.left == 0
    assert canvas[fit.top, 0, 0] == 9 and canvas[fit.top - 1, 0, 0] == 0


def test_box_remap_undoes_centred_letterbox():
    det = Detector.__new__(Detector)
    det.unclip_ratio = 1.5
    fit = Fit(
        scale_y=0.5, scale_x=0.5, top=100, left=0, content_h=300, content_w=1024
    )  # 600x2048 image
    prob = np.zeros((1024, 1024), np.float32)
    prob[150:170, 200:300] = 1.0  # canvas rect -> image y (150-100)/0.5 = 100, x 400
    ((x0, y0, x1, y1, s),) = det.boxes(ProbMap(prob, fit, (600, 2048)))
    # docTR semantics: score over the inclusive window (21 x 101), unclip d = 12.5 on integer coords
    # (rounded), boundingRect adds 1 -> canvas x 188..314, y 138..184
    assert s == pytest.approx(2000 / (21 * 101))
    assert (x0, y0, x1, y1) == pytest.approx(
        (188 / 0.5, (138 - 100) / 0.5, 314 / 0.5, (184 - 100) / 0.5)
    )


# ---------- CTC decoding ----------
def test_ctc_greedy_collapses_repeats_and_drops_last_index_blank():
    vocab = "abc"
    seq = [0, 0, 3, 1, 1, 3, 0, 2]  # a a _ b b _ a c -> "abac"
    logits = np.full((1, len(seq), 4), -10.0, np.float32)
    logits[0, np.arange(len(seq)), seq] = 10.0
    ((text, conf),) = ctc_greedy(logits, vocab)
    assert text == "abac" and conf > 0.99


def test_ctc_confidence_is_the_weakest_character_not_the_weakest_step():
    vocab = "ab"
    p = np.array([[0.9, 0.05, 0.05], [0.6, 0.2, 0.2], [0.1, 0.1, 0.8], [0.2, 0.7, 0.1],
                  [0.45, 0.1, 0.45]])  # a(0.9) a(0.6) _ b(0.7) a/blank tie -> a(0.45)  # fmt: skip
    ((text, conf),) = ctc_greedy(np.log(p)[None], vocab)
    assert text == "aba" and conf == pytest.approx(0.45)  # a run counts its best step: 0.9, not 0.6
    p[4] = [0.1, 0.1, 0.8]  # last char gone; a blank step at 0.4 no longer lowers it
    p[2] = [0.3, 0.3, 0.4]
    ((text, conf),) = ctc_greedy(np.log(p)[None], vocab)
    assert text == "ab" and conf == pytest.approx(0.7)
    ((text, conf),) = ctc_greedy(np.log(np.full((1, 3, 3), [0.1, 0.1, 0.8])), vocab)
    assert (text, conf) == ("", 0.0)


# ---------- image I/O at the trust boundary ----------
def _png_header(w: int, h: int) -> bytes:
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    chunk = struct.pack(">I", 13) + b"IHDR" + ihdr + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr))
    return b"\x89PNG\r\n\x1a\n" + chunk


def test_oversized_png_rejected_before_decode():
    with pytest.raises(ValueError, match="MP"):
        decode(_png_header(10_000, 6_000))


def test_alpha_text_is_composited_not_dropped():
    rgba = np.zeros((40, 80, 4), np.uint8)  # black, fully transparent
    rgba[10:30, 20:60, 3] = 255  # opaque black "text" block
    ok, buf = cv2.imencode(".png", rgba)
    rgb = decode(buf.tobytes())
    assert rgb.shape == (40, 80, 3)
    assert rgb[0, 0].tolist() == [255, 255, 255] and rgb[20, 40].tolist() == [0, 0, 0]


def test_16bit_and_gray_become_uint8_rgb():
    ok, buf = cv2.imencode(".png", np.full((8, 8), 65535, np.uint16))
    rgb = decode(buf.tobytes())
    assert rgb.dtype == np.uint8 and rgb.shape == (8, 8, 3) and rgb.min() == 255


def test_garbage_and_empty_rejected():
    for data in (b"", b"not an image at all"):
        with pytest.raises(ValueError):
            decode(data)


def test_png_roundtrip_is_three_channel():
    rgb = np.random.default_rng(0).integers(0, 255, (16, 16, 3), dtype=np.uint8)
    assert np.array_equal(decode(encode_png(rgb)), rgb)


# ---------- engine contract on the golden synthetic invoice ----------
def test_bbox_contract(engine, invoice):
    words = engine.run(invoice)
    h, w = invoice.shape[:2]
    assert len(words) >= 20
    for wd in words:
        top, left, bottom, right = wd.bounding_box
        assert all(isinstance(v, int) for v in wd.bounding_box)
        assert 0 <= top < bottom <= h and 0 <= left < right <= w, wd
        assert set(wd.to_json()) == {"word", "bounding_box"}


def test_reads_key_invoice_tokens(engine, invoice):
    text = {wd.word for wd in engine.run(invoice)}
    assert {"INVOICE", "2026-0457", "23/12/2026", "2500.00"} <= text


def test_redaction_leaves_no_readable_word(engine, reader, invoice):
    words, red = engine.process(invoice)
    assert red.shape == invoice.shape and red.dtype == np.uint8
    leftover = [wd.word for wd in reader.run(red) if sum(c.isalnum() for c in wd.word) >= 3]
    assert leftover == []


def test_redaction_only_changes_pixels_near_text(engine, invoice):
    red = engine.redact(invoice)
    changed = np.any(red != invoice, axis=2)
    assert changed.mean() < 0.25  # a page of text, not the whole page repainted
    assert not changed[:30].any() and not changed[-80:].any()  # blank margins untouched


def test_preprocessing_flags_run(invoice):
    from ocr_engine import EngineConfig, OCREngine

    eng = OCREngine.load(config=EngineConfig(grayscale=True, sharpen=True, max_side=800))
    words = eng.run(invoice)
    assert words and all(0 <= wd.bounding_box[2] <= invoice.shape[0] for wd in words)


# ---------- added after the engine audit (23 Dec) ----------
def _text_crop(text: str, h: int = 64, fg=(0, 0, 0), bg=(255, 255, 255), scale: float = 1.6):
    """Tight synthetic word crop, RGB."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)
    img = np.full((max(h, th + base + 8), tw + 16, 3), bg, np.uint8)
    cv2.putText(img, text, (8, th + 4), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 3, cv2.LINE_AA)
    return img


def test_decode_returns_rgb_channel_order():
    bgr = np.zeros((4, 4, 3), np.uint8)
    bgr[..., 2] = 255  # red in OpenCV's BGR order
    for ext in (".png", ".jpg"):
        rgb = decode(cv2.imencode(ext, bgr)[1].tobytes())
        assert rgb[1, 1, 0] > 200 and rgb[1, 1, 2] < 50, ext


def test_half_transparent_alpha_blends_in_integers():
    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[..., 3] = 128  # black at ~50% over white -> 127
    assert decode(cv2.imencode(".png", rgba)[1].tobytes())[0, 0].tolist() == [127, 127, 127]


def test_oversized_jpeg_rejected_before_decode():
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 17, 8, 6000, 10000, 3) + b"\x01\x11\x00" * 3
    with pytest.raises(ValueError, match="MP"):
        decode(b"\xff\xd8" + sof + b"\x00" * 32)


def test_formats_without_a_size_precheck_are_refused():
    # complete, valid files: refused for their format, not because they fail to decode
    img = np.zeros((8, 8, 3), np.uint8)
    for ext in (".bmp", ".tiff", ".webp"):
        ok, buf = cv2.imencode(ext, img)
        assert ok and cv2.imdecode(buf, cv2.IMREAD_COLOR) is not None, ext
        with pytest.raises(ValueError, match="only PNG and JPEG"):
            decode(buf.tobytes())


def test_png_signature_with_broken_header_is_refused():
    with pytest.raises(ValueError, match="malformed"):
        decode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 40)


def test_normalize_scales_to_unit_range():
    from ocr_engine.preprocess import normalize

    x = normalize(np.full((1, 32, 128, 3), 128, np.uint8), [0.694] * 3, [0.299] * 3)
    assert x.shape == (1, 3, 32, 128) and x.dtype == np.float32
    assert -1 < float(x.mean()) < 1  # a missing /255 would give ~400


def test_to_original_floors_and_ceils_per_axis():
    from ocr_engine.engine import OCREngine

    boxes = np.array([[10.4, 20.6, 30.2, 40.1, 1.0]], np.float32)
    out = OCREngine._to_original(boxes, (0.5, 0.25), (1000, 1000))  # (fy, fx)
    assert out.tolist() == [[41, 41, 121, 81]]  # x/0.25, y/0.5: floor 41.6, 41.2; ceil 120.8, 80.2
    clipped = OCREngine._to_original(boxes, (0.5, 0.25), (60, 100))
    assert clipped.tolist() == [[41, 41, 100, 60]]


def test_view_uses_true_per_axis_factors(engine):
    img, (fy, fx) = engine._view(np.zeros((2049, 4097, 3), np.uint8))  # 4097 > max_side 4096
    assert img.shape[:2] == (2048, 4096) and (fy, fx) == (2048 / 2049, 4096 / 4097)  # each rounded
    # a page longer than 2:1 is read in tiles, so max_side caps twice its width, not its length
    img, f = engine._view(np.zeros((100, 20000, 3), np.uint8))
    assert img.shape[:2] == (100, 20000) and f == (1.0, 1.0)


def test_reading_order_lines_then_left_to_right():
    from ocr_engine.engine import _reading_order

    boxes = np.array(
        [[300, 52, 400, 70], [10, 100, 90, 120], [10, 50, 100, 70], [150, 48, 250, 72]], float
    )
    assert _reading_order(boxes).tolist() == [2, 3, 0, 1]


def test_invoice_words_come_in_reading_order(engine, invoice):
    words = [w.word for w in engine.run(invoice)]
    for a, b in [("INVOICE", "No."), ("No.", "2026-0457"), ("Bill", "to:"), ("Item", "Qty")]:
        assert words.index(a) < words.index(b), (a, b)
    assert words.index("Date:") < words.index("Item") < words.index("Toner")


def test_blank_page_gives_no_words_and_untouched_pixels(engine):
    page = np.full((600, 800, 3), 255, np.uint8)
    words, red = engine.process(page)
    assert words == [] and np.array_equal(red, page)


def test_fill_regions_paints_ring_median():
    from ocr_engine.redact import fill_regions

    img = np.full((100, 100, 3), (50, 100, 150), np.uint8)
    img[40:60, 30:70] = 0  # "text"
    out = fill_regions(img, [(30, 40, 70, 60)])
    assert (out[35:65, 25:75] == (50, 100, 150)).all()


def test_inpaint_full_box_removes_block_and_leaves_far_pixels():
    from ocr_engine.redact import inpaint_regions

    img = np.full((120, 200, 3), 255, np.uint8)
    img[50:70, 60:140] = 0
    out = inpaint_regions(img, [(60, 50, 140, 70)], full_box=True)
    assert out[50:70, 60:140].mean() > 200
    assert np.array_equal(out[:30], img[:30]) and np.array_equal(out[:, :30], img[:, :30])


def test_verify_loop_falls_back_to_fill(engine, invoice, monkeypatch):
    calls = []

    def stubborn(rgb, originals, *_):
        calls.append(len(originals))
        return np.array([[100, 100, 200, 140]])

    monkeypatch.setattr(engine, "_residual", stubborn)
    _, red = engine.process(invoice)
    assert len(calls) == engine.config.verify_passes + 1 and calls[0] > 0
    patch = red[100:140, 100:200]
    assert (patch == patch[0, 0]).all()  # filled with one colour


def test_merge_strings_matches_doctr_examples():
    from ocr_engine.recognizer import merge_strings

    assert merge_strings("abcdX", "Xdefgh", 0.5) == "abcdefgh"
    assert merge_strings("abcdi", "cdefgh", 0.5) == "abcdefgh"
    assert merge_strings("www.TopStock", "opStockReseare", 0.5) == "www.TopStockReseare"


def test_merge_strings_cuts_mid_alignment_when_overlaps_differ():
    from ocr_engine.recognizer import merge_strings

    # one read has an extra or a missing char in the overlap (i != j); a cut at the same offset in
    # both reads duplicated a char here ("AABCDE", "12344567890", "StockkResearc")
    assert merge_strings("GSTIN29ABC", "TIN9ABCDE", 0.5) == "GSTIN29ABCDE"
    assert merge_strings("Account:12345x67", ":1234567890", 0.5) == "Account:1234567890"
    assert merge_strings("www.TopStockRxes", "StockResearc", 0.5) == "www.TopStockResearc"


def test_split_wide_covers_the_crop_with_overlap():
    from ocr_engine.recognizer import split_wide

    pieces, ratios = split_wide(np.zeros((10, 100, 3), np.uint8))  # aspect 10 > 8
    # starts 0, 30, then the last piece is pinned to the right edge (40), as docTR does
    assert [p.shape[1] for p in pieces] == [60, 60, 60]
    assert ratios == [pytest.approx(0.5), pytest.approx(50 / 60)]
    assert split_wide(np.zeros((10, 80, 3), np.uint8))[1] == []  # aspect 8: not split


def test_wide_crop_is_read_in_pieces(engine):
    crop = _text_crop("www.TopStockResearch.com", h=40, scale=1.2)
    assert crop.shape[1] / crop.shape[0] > 8
    ((text, _),) = engine.rec.recognize([crop])
    assert text.lower().replace(" ", "") == "www.topstockresearch.com"


def test_config_and_env_validation(monkeypatch):
    from ocr_engine import EngineConfig, OCREngine

    with pytest.raises(ValueError):
        EngineConfig(max_side=10)
    for bad in (0, True, 2.5):  # a bool is an int in Python; it must not mean "1 thread"
        with pytest.raises(ValueError):
            EngineConfig(threads=bad)
    for bad in ("abc", "1.5", "-2", "\u00b2"):  # "²" passes str.isdigit but is not a number
        monkeypatch.setenv("OCR_THREADS", bad)
        with pytest.raises(ValueError, match="OCR_THREADS"):
            OCREngine.load()
    monkeypatch.setenv("OCR_THREADS", " ")
    OCREngine.load()  # blank means default
    # bug hunt 24 Dec: 99999 threads exhausted memory before any image was read
    import os

    with pytest.raises(ValueError, match="logical CPUs"):
        OCREngine.load(config=EngineConfig(threads=(os.cpu_count() or 1) + 1))
    monkeypatch.setenv("OCR_THREADS", "99999")
    with pytest.raises(ValueError, match="logical CPUs"):
        OCREngine.load()
    monkeypatch.delenv("OCR_THREADS")
    monkeypatch.setenv("OCR_PRECISION", " FP32 ")  # stripped and lower-cased, like OCR_THREADS
    OCREngine.load()
    monkeypatch.setenv("OCR_PRECISION", " ")  # blank means default, like OCR_THREADS
    OCREngine.load()
    monkeypatch.setenv("OCR_PRECISION", "fp16")
    with pytest.raises(ValueError, match="fp16"):
        OCREngine.load()


def test_swapped_model_files_name_the_file(tmp_path):
    from ocr_engine import OCREngine
    from ocr_engine.engine import MODEL_DIR

    shutil.copy(MODEL_DIR / "rec.onnx", tmp_path / "det.onnx")
    shutil.copy(MODEL_DIR / "det.onnx", tmp_path / "rec.onnx")
    with pytest.raises(ValueError, match=r"det\.onnx is a recognizer"):
        OCREngine.load(tmp_path)
    # was one-sided: a recognizer at det.onnx loaded silently (det canvas 32x128, 0 words)
    shutil.copy(MODEL_DIR / "rec.onnx", tmp_path / "rec.onnx")
    with pytest.raises(ValueError, match=r"det\.onnx is a recognizer"):
        OCREngine.load(tmp_path)
    shutil.copy(MODEL_DIR / "det.onnx", tmp_path / "det.onnx")
    shutil.copy(MODEL_DIR / "det.onnx", tmp_path / "rec.onnx")
    with pytest.raises(ValueError, match=r"rec\.onnx has no 'vocab'"):
        OCREngine.load(tmp_path)


def test_single_word_crop_is_read_and_redacted(engine):
    crop = _text_crop("HELLO", h=64)
    words, red = engine.process(crop)
    assert "".join(w.word for w in words).upper() == "HELLO"
    ((after, _),) = engine.rec.recognize([red])
    assert "HELLO" not in after.upper()


def test_detector_canvas_never_enlarges_small_images():
    img = np.full((20, 40, 3), (10, 200, 30), np.uint8)
    canvas, fit = fit_pad(img, (1024, 1024), symmetric=True, max_scale=1.0, fill=(1, 2, 3))
    assert (fit.content_h, fit.content_w, fit.scale_y) == (20, 40, 1.0)
    assert (fit.top, fit.left) == (502, 492)  # centred, ceil on top/left
    assert canvas[0, 0].tolist() == [1, 2, 3] and canvas[510, 510].tolist() == [10, 200, 30]


def test_models_match_doctr_reference_outputs(engine):
    """Engine preprocessing + ONNX vs docTR PreProcessor + torch (tests/golden, written by
    training/export.py). Catches channel swaps, wrong mean/std, missing /255, wrong pad side."""
    g = np.load(ROOT / "tests" / "golden" / "parity.npz")
    logits = engine.rec.logits(list(g["rec_x"]))
    assert np.abs(logits - g["rec_logits"]).max() < 2e-3
    prob = engine.det.prob_map(g["det_x"]).prob[::4, ::4]
    assert np.abs(prob - g["det_prob"].astype(np.float32)).max() < 2e-3


def test_padded_inputs_match_doctr_reference_outputs(engine):
    """Same as above with padding in play: a 32x64 crop (right pad) and a 600x1024 page (centred,
    212 rows above and below; its black frame makes the engine's border fill equal docTR's 0)."""
    g = np.load(ROOT / "tests" / "golden" / "parity.npz")
    logits = engine.rec.logits([g["rec_pad_x"]])
    assert np.abs(logits - g["rec_pad_logits"]).max() < 2e-3
    pm = engine.det.prob_map(g["det_pad_x"])
    assert (pm.fit.top, pm.fit.scale_y) == (212, 1.0)
    assert np.abs(pm.prob[::4, ::4] - g["det_pad_prob"].astype(np.float32)).max() < 2e-3


def test_small_image_canvas_is_filled_with_its_border_colour(engine, monkeypatch):
    import ocr_engine.detector as D

    canvases, real = [], D.normalize
    monkeypatch.setattr(D, "normalize", lambda x, m, s: canvases.append(x[0]) or real(x, m, s))
    img = np.full((40, 120, 3), (250, 240, 200), np.uint8)
    cv2.putText(img, "HELLO", (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    engine.det.prob_map(img)
    assert canvases and all(c[0, 0].tolist() == [250, 240, 200] for c in canvases)


def test_tiny_text_in_a_small_image_is_read_at_twice_the_size(engine, reader):
    text = "Invoice Total Amount Date Bank 2026 Payment Customer"
    img = np.full((14, 420, 3), 255, np.uint8)
    (_, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.3, 1)
    cv2.putText(img, text, (10, (14 + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
    assert engine.det.prob_map(img).fit.scale_y == 2.0
    read = {w.word.lower() for w in reader.run(img)}  # reading, not the JSON cut
    assert len(read & {w.lower() for w in text.split()}) >= 6  # was 3 of 8 at native size


def test_tau_is_the_frozen_cord_dev_value():
    import json

    from ocr_engine import EngineConfig

    assert EngineConfig().tau == json.loads((ROOT / "results" / "tau.json").read_text())["tau"]


def test_residual_rule(engine, monkeypatch):
    reads = [("ab", 0.9), ("x", 0.99), ("Invoica", 0.1), ("zzzz", 0.1), ("", 0.9), ("12", 0.4)]
    boxes = np.array([[0, 8 * k, 20, 8 * k + 6, 0.9] for k in range(len(reads))], np.float32)
    monkeypatch.setattr(engine.det, "boxes", lambda pm, *a: boxes)
    monkeypatch.setattr(engine, "_read", lambda img, b: reads)
    res = engine._residual(np.full((60, 60, 3), 255, np.uint8), {"invoice"})
    # kept: a confident 2-alnum read, and an unsure read close to a word read before redaction;
    # dropped: 1 alnum, unsure garbage, empty, unsure digits unlike any original
    assert res[:, 1].tolist() == [0, 16]


def test_unredacted_page_is_all_residual(engine, invoice):
    words = engine.run(invoice)
    res = engine._residual(invoice, {w.word.lower() for w in words})
    assert len(res) >= 0.9 * len(words)


def test_binarisation_keeps_pixels_equal_to_the_threshold():
    """docTR binarises with >=: a block exactly at the threshold is text, not background."""
    from ocr_engine.detector import Detector

    t = np.float32(0.3)
    prob = np.zeros((100, 100), np.float32)
    prob[30:50, 20:60] = t
    pm = ProbMap(prob, Fit(1, 1, 0, 0, 100, 100), (100, 100))
    assert len(Detector.boxes(_FakeDet(), pm, bin_thresh=float(t), box_thresh=0.1)) == 1


class _FakeDet:
    unclip_ratio = 1.5


def test_empty_crop_reads_as_empty(engine):
    crop = np.full((32, 96, 3), 255, np.uint8)
    cv2.putText(crop, "TOTAL", (4, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    out = engine.rec.recognize([np.zeros((0, 7, 3), np.uint8), crop, np.zeros((5, 0, 3), np.uint8)])
    assert out[0] == ("", 0.0) and out[2] == ("", 0.0) and out[1][0] == "TOTAL"


def test_png_with_a_zero_dimension_is_refused():
    with pytest.raises(ValueError, match="malformed"):
        decode(_png_header(0, 100))


def _png_head(w: int, h: int, depth: int, ctype: int, extra: bytes = b"") -> bytes:
    ihdr = struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 0)
    crc = struct.pack(">I", zlib.crc32(b"IHDR" + ihdr))
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + crc + extra


def test_png_decoded_size_counts_bit_depth_and_channels():
    """Counted as OpenCV decodes: 2 bytes per 16-bit sample; gray+alpha and RGB+tRNS come back
    with 4 channels (gray+alpha was once counted as 2)."""
    trns = (
        struct.pack(">I", 6)
        + b"tRNS"
        + bytes(6)
        + struct.pack(">I", zlib.crc32(b"tRNS" + bytes(6)))
    )
    for ctype, extra in [(6, b""), (4, b""), (2, trns)]:  # RGBA, gray+alpha, RGB + tRNS
        with pytest.raises(ValueError, match="decode to 392 MB"):
            decode(_png_head(7000, 7000, 16, ctype, extra))
    # a 16-bit RGB page scan (A4 at 600 dpi, 35 MP, 209 MB) is a legitimate input: admitted
    with pytest.raises(ValueError, match="not a decodable image"):
        decode(_png_head(4961, 7016, 16, 2))


def test_gray_alpha_png_is_composited_on_white():
    la = np.zeros((20, 30, 2), np.uint8)
    la[..., 1] = 0  # fully transparent black text -> white
    la[5:15, 5:25] = (0, 255)  # opaque black block
    # PNG colour type 4 (gray + alpha) written by hand: OpenCV cannot write it, PIL is not shipped
    raw = b"".join(b"\x00" + row.tobytes() for row in la)  # filter byte 0 per scanline

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    png = _png_head(30, 20, 8, 4) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    rgb = decode(png)
    assert (
        rgb.shape == (20, 30, 3)
        and rgb[0, 0].tolist() == [255, 255, 255]
        and rgb[10, 10].tolist() == [0, 0, 0]
    )


def test_merge_strings_clamps_the_overlap_ratio():
    from ocr_engine.recognizer import merge_strings

    a, b = "www.TopStockRxes", "StockResearc"
    assert merge_strings(a, b, 1.7) == merge_strings(a, b, 1.0)
    assert merge_strings(a, b, -0.3) == merge_strings(a, b, 0.0)


def _count_runs(engine, monkeypatch):
    calls, real = [], engine.det._prob
    monkeypatch.setattr(
        engine.det, "_prob", lambda rgb, s, fill: calls.append(s) or real(rgb, s, fill)
    )
    return calls


def test_second_pass_uses_the_gain_the_canvas_allows(engine, monkeypatch):
    calls = _count_runs(engine, monkeypatch)
    engine.det.prob_map(np.full((768, 1024, 3), 255, np.uint8))  # no room to enlarge: one run
    assert calls == [1.0]
    calls.clear()
    engine.det.prob_map(np.full((600, 800, 3), 255, np.uint8))  # blank: retried at 1024/800
    assert calls == [1.0, 1.28]


def test_verify_reads_again_at_the_detection_scale(engine, monkeypatch):
    calls = _count_runs(engine, monkeypatch)
    engine.process(np.full((300, 400, 3), 255, np.uint8))  # blank: native, 2x, then one verify
    assert calls == [1.0, 2.0, 2.0]


# ---------- golden invoice output ----------
def test_invoice_matches_the_golden_json_within_2_px(engine, invoice):
    """The engine's words on tests/pages/synthetic_invoice.png, frozen in tests/golden/invoice.json.
    Same words in the same order; every box edge within 2 px (ORT upgrades move edges by a pixel).
    After an intended change: UPDATE_GOLDEN=1 python -m pytest tests -k golden_json, then review the diff."""
    import json
    import os

    golden = ROOT / "tests" / "golden" / "invoice.json"
    words = [w.to_json() for w in engine.run(invoice)]
    if os.environ.get("UPDATE_GOLDEN"):
        golden.write_text(json.dumps(words, indent=2) + "\n", encoding="utf-8")
    expected = json.loads(golden.read_text(encoding="utf-8"))
    assert [w["word"] for w in words] == [g["word"] for g in expected]
    for w, g in zip(words, expected, strict=True):
        assert (
            max(abs(a - b) for a, b in zip(w["bounding_box"], g["bounding_box"], strict=True)) <= 2
        ), w


def _ghost_p95(orig: np.ndarray, red: np.ndarray, words) -> float:
    """Worst word: max over words of the 95th percentile, over that word's original glyph pixels, of
    sum |dBGR| between the redacted page and the word's local background (median of a ring)."""
    from ocr_engine.redact import grow

    h, w = orig.shape[:2]
    d = []
    for wd in words:
        t, x0, b, x1 = wd.bounding_box
        X0, Y0, X1, Y1 = grow((x0, t, x1, b), h, w, 0.6)
        ring = np.ones((Y1 - Y0, X1 - X0), bool)
        gx0, gy0, gx1, gy1 = grow((x0, t, x1, b), h, w, 0.3)
        ring[gy0 - Y0 : gy1 - Y0, gx0 - X0 : gx1 - X0] = False
        bg = np.median(orig[Y0:Y1, X0:X1][ring], axis=0).astype(int)
        glyph = np.abs(orig[t:b, x0:x1].astype(int) - bg).sum(2) > 30
        if glyph.sum() >= 5:
            d.append(np.percentile(np.abs(red[t:b, x0:x1].astype(int) - bg).sum(2)[glyph], 95))
    return float(max(d))


@pytest.mark.parametrize("name", ["synthetic_invoice.png", "typical_invoice.png"])
def test_redaction_leaves_no_ghost_of_any_word(engine, name):
    # 24 Dec: TELEA carried the masked text's own colour into its fill (white text on a red banner
    # came back as a light ghost, p95 9-10), and boxes filled one at a time borrowed ink from the
    # next, unmasked word (typical page max 105). Gate: p95 <= 6.
    from ocr_engine import decode

    page = decode((ROOT / "tests" / "pages" / name).read_bytes())
    words, red = engine.process(page)
    assert _ghost_p95(page, red, words) <= 6


GOLDEN_WORDS = [
    "Invoice",
    "Total",
    "Amount",
    "Payment",
    "Customer",
    "Account",
    "Balance",
    "Delivery",
    "Address",
    "Reference",
    "Quantity",
    "Discount",
]


def _golden_page(kind: str) -> np.ndarray:
    """Light text on a dark page, small text, and a page turned 90 degrees."""
    small = kind == "small"
    bg, fg = ((25, 35, 70), (245, 245, 245)) if kind == "light_on_dark" else ((255,) * 3, (0,) * 3)
    scale, thick, step = (0.42, 1, 22) if small else (0.9, 2, 84)
    img = np.full((120, 420, 3) if small else (300, 900, 3), bg, np.uint8)
    for k in range(0, len(GOLDEN_WORDS), 4):
        line = " ".join(GOLDEN_WORDS[k : k + 4])
        cv2.putText(img, line, (12, 30 + step * (k // 4)), cv2.FONT_HERSHEY_SIMPLEX, scale, fg,
                    thick, cv2.LINE_AA)  # fmt: skip
    return np.ascontiguousarray(np.rot90(img)) if kind == "rotated" else img


@pytest.mark.parametrize(
    "kind", ["light_on_dark", "small", "rotated", "synthetic_invoice.png", "typical_invoice.png"]
)
def test_redacted_golden_pages_read_nothing_and_change_only_masked_pixels(engine, reader, kind):
    """Nothing of >= 3 alphanumerics reads again, read upright (the recognizer cannot read sideways
    text, so a turned page is turned back first), and no pixel outside the grown redaction boxes
    changes."""
    from ocr_engine.redact import grow

    named = kind.endswith(".png")
    page = decode((ROOT / "tests" / "pages" / kind).read_bytes()) if named else _golden_page(kind)
    _, red = engine.process(page)
    up = (lambda a: np.ascontiguousarray(np.rot90(a, -1))) if kind == "rotated" else (lambda a: a)
    if not named:  # the page is readable to begin with, so the check below is not vacuous
        assert len({w.word for w in reader.run(up(page))} & set(GOLDEN_WORDS)) >= 6
    assert [w.word for w in reader.run(up(red)) if sum(c.isalnum() for c in w.word) >= 3] == []
    img, f = engine._view(page)
    cfg, hw = engine.config, page.shape[:2]
    pm = engine.det.prob_map(img)
    boxes = engine._to_original(
        engine.det.boxes(pm, cfg.redact_bin_thresh, cfg.redact_box_thresh), f, hw
    )
    allowed = np.zeros(hw, bool)
    for b in boxes:
        x0, y0, x1, y1 = grow(b, *hw)
        allowed[y0:y1, x0:x1] = True
    assert not (np.any(red != page, axis=2) & ~allowed).any()


def test_redaction_verify_remembers_words_below_the_json_cut(engine, invoice, monkeypatch):
    """Audit 11 #1: tau trims the JSON only. The verify pass must still know every word read before
    redaction, or a faint low-confidence word could survive as residue unnoticed."""
    from dataclasses import replace

    from ocr_engine import OCREngine

    strict = OCREngine(engine.det, engine.rec, replace(engine.config, tau=1.01))  # cuts every word
    seen = []
    real = strict._residual
    monkeypatch.setattr(strict, "_residual", lambda *a, **k: seen.append(a[1]) or real(*a, **k))
    words, _ = strict.process(invoice)
    assert words == []
    assert seen and "invoice" in seen[0]


def _read_in_tiles(reader, img: np.ndarray, t: int = 800) -> list[str]:
    """Words of >= 3 alphanumerics read in t x t tiles: each tile fits the detector canvas at native
    size, so this check does not share the whole-page detector's blind spots."""
    words = []
    for y in range(0, img.shape[0], t):
        for x in range(0, img.shape[1], t):
            words += [w.word for w in reader.run(img[y : y + t, x : x + t])]
    return [w for w in words if sum(c.isalnum() for c in w) >= 3]


@pytest.mark.parametrize("hw", [(14000, 576), (200, 12000)])
def test_long_pages_are_read_and_redacted_in_tiles(reader, hw):
    """Found in review: a long receipt squeezed whole into the 1024 canvas had text a few pixels
    tall: 0 words, the "redacted" output identical to the input, exit 0. Long pages are tiled, and
    the max_side cap no longer shrinks them first (at 0.29x, 53 words stayed readable).
    Both cases leak without tiling, the tall one also without the max_side exemption."""
    h, w = hw
    page = np.full((h, w, 3), 255, np.uint8)
    tall = h > w
    starts = range(30, (h if tall else w) - 300, 28 if tall else 1100)
    for i, a in enumerate(starts):
        xy, scale, thick = ((10, a), 0.5, 1) if tall else ((a, h // 2 + 10), 1.0, 2)
        cv2.putText(
            page, f"SKU{i:03d} MILK 4.99", xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,) * 3, thick
        )
    head = page[:1600] if tall else page[:, :1600]  # readable to begin with: not a vacuous check
    assert len(_read_in_tiles(reader, head)) >= 6
    words, red = reader.process(page)
    assert sum("SKU" in x.word for x in words) >= 0.9 * len(starts)
    assert _read_in_tiles(reader, red) == []


def test_tiling_is_bounded_and_maps_back_to_page_coordinates(engine, monkeypatch):
    """A page of any length costs at most MAX_TILES detector runs, and the stitched map is in page
    coordinates: a blob drawn into it comes back as a box at the same place."""
    from ocr_engine.detector import MAX_TILES

    det, side = engine.det, min(engine.det.size)
    calls = []
    monkeypatch.setattr(
        det, "_run", lambda c: calls.append(c.shape) or np.zeros((side, side), np.float32)
    )
    pm = det.prob_map(np.zeros((40_000, 64, 3), np.uint8))
    assert 1 < len(calls) <= MAX_TILES and pm.prob.shape[1] <= side
    ph, pw = pm.prob.shape  # each axis maps by its own rounded size (x and y not swapped)
    assert (pm.fit.scale_y, pm.fit.scale_x) == (ph / 40_000, pw / 64) and pm.image_hw == (
        40_000,
        64,
    )
    pm.prob[1000:1020, 5:40] = 1.0  # a word-sized blob on the stitched map
    ((x0, y0, x1, y1, _),) = det.boxes(pm)
    fy, fx = pm.fit.scale_y, pm.fit.scale_x
    assert abs(y0 * fy - 1000) <= 12 and abs(y1 * fy - 1020) <= 12 and x0 * fx <= 5 <= x1 * fx


def test_white_text_on_transparency_is_composited_on_black(reader):
    """Bug hunt 24 Dec: white text on a fully transparent background, composited onto white,
    vanished (0 words). Mostly light visible pixels now get a black backdrop."""
    alpha = np.zeros((60, 460), np.uint8)
    for word, x in (("INVOICE", 10), ("TOTAL", 280)):
        cv2.putText(alpha, word, (x, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 3, cv2.LINE_AA)
    rgba = np.dstack([np.full((60, 460, 3), 255, np.uint8), alpha])  # white ink, as exporters write
    rgb = decode(cv2.imencode(".png", rgba)[1].tobytes())
    assert rgb[0, 0].tolist() == [0, 0, 0] and rgb.max() == 255
    assert {"INVOICE", "TOTAL"} <= {w.word.upper() for w in reader.run(rgb)}


def _caption(ink_rgb, ink_alpha, card=None):
    rgba = np.zeros((200, 600, 4), np.uint8)  # fully transparent
    if card is not None:
        rgba[20:180, 20:300] = card  # an opaque card or banner beside the caption
    m = np.zeros((200, 600), np.uint8)
    cv2.putText(m, "CAPTION TEXT", (320, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 2, cv2.LINE_AA)
    rgba[m > 0, :3] = ink_rgb
    rgba[m > 0, 3] = m[m > 0].astype(int) * ink_alpha // 255
    return rgba


@pytest.mark.parametrize(
    "rgba, want",
    [
        (_caption(255, 255), 0),  # white text on transparency: black backdrop
        (_caption(255, 100), 0),  # faded white ink still counts
        (_caption(0, 255), 255),  # dark text: white, as before
        (_caption(0, 255, card=(255, 255, 255, 255)), 255),  # a white card does not outvote it
        (_caption(255, 255, card=(40, 30, 20, 255)), 0),  # nor does a dark banner
        (np.zeros((50, 50, 4), np.uint8), 255),  # nothing visible
    ],
)
def test_backdrop_follows_the_text_sized_ink(rgba, want):
    from ocr_engine.image_io import _backdrop

    assert _backdrop(rgba) == want
