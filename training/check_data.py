"""Data gates for stages a-d, f and the IIIT part of e.

Run: pytest training/check_data.py   (needs the raw data; not part of the default `pytest` run)
Reads the artifacts written by `python -m training.data`; fails (never skips) if they are missing or stale.
The one exception is a tree with no `data/` folder at all (the submission ZIP ships none): its
data gates are skipped; the unit checks still run.
Every gate recomputes its property from the artifacts instead of trusting a stored flag.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from training.data import (
    AUDIT,
    OUT,
    PHASH_MATCH,
    PRETRAINED_REC_SHA,
    SAME_WORD_MATCH,
    hamming_matrix,
    ingest,
    input_fingerprint,
    lookalike,
    pretrained_reads,
    scene_of,
)


def _need_data():
    """Skip, not fail, only when there is no data/ folder at all (the ZIP ships none)."""
    if not OUT.exists():
        pytest.skip("no data/ folder: build it with `python -m training.data` (needs raw IIIT-5K)")


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def art():
    _need_data()
    missing = [
        p
        for p in (
            OUT / "manifest.csv",
            OUT / "labels.jsonl",
            OUT / "splits.json",
            OUT / "test_views.json",
            OUT / "lexicons.json",
            OUT / "meta.json",
            AUDIT / "quality.csv",
            AUDIT / "leak_report.json",
        )
        if not p.exists()
    ]
    assert not missing, f"run `python -m training.data` first; missing {missing}"
    with open(OUT / "labels.jsonl", encoding="utf-8") as f:
        labels = [json.loads(line) for line in f]
    q = _rows(AUDIT / "quality.csv")
    return {
        "manifest": _rows(OUT / "manifest.csv"),
        "labels": labels,
        "lab": {x["name"]: x for x in labels},
        "quality": q,
        "ph": {r["name"]: int(r["phash"], 16) for r in q},
        "split": json.loads((OUT / "splits.json").read_text()),
        "views": json.loads((OUT / "test_views.json").read_text()),
        "lex": json.loads((OUT / "lexicons.json").read_text()),
        "meta": json.loads((OUT / "meta.json").read_text()),
    }


def _pairs(art, a: list[str], b: list[str]) -> np.ndarray:
    """Look-alike matrix between two name lists, recomputed from hashes and labels."""
    ha = np.array([art["ph"][n] for n in a], dtype=np.uint64)
    hb = np.array([art["ph"][n] for n in b], dtype=np.uint64)
    wa = np.array([art["lab"][n]["chars"].lower() for n in a])
    wb = np.array([art["lab"][n]["chars"].lower() for n in b])
    return lookalike(hamming_matrix(ha, hb), wa[:, None] == wb[None, :])


# ---------- a: ingest ----------
def test_a_counts_and_integrity(art):
    m = art["manifest"]
    assert sum(r["split"] == "train" for r in m) == 2000
    assert sum(r["split"] == "test" for r in m) == 3000
    assert all(r["iend_ok"] == "True" for r in m), "truncated PNG (no IEND)"
    expected = "True" if art["meta"]["zip_checked"] else "skipped"
    assert all(r["zip_crc_ok"] == expected for r in m), "folder differs from data.zip"


def test_a_no_exact_duplicates_within_or_across_splits(art):
    shas = [r["sha256"] for r in art["manifest"]]
    assert len(shas) == len(set(shas))


def test_a_artifacts_not_stale(art):
    raw = Path(art["meta"]["raw"])
    fp = input_fingerprint(raw, ingest(raw, check_zip=False))
    assert art["meta"]["input_sha256"] == fp, "raw data changed: rerun python -m training.data"
    assert art["split"]["input_sha256"] == fp
    assert (art["meta"]["phash_match"], art["meta"]["same_word_match"]) == (
        PHASH_MATCH,
        SAME_WORD_MATCH,
    )


# ---------- b: schema ----------
def test_b_schema(art):
    names = [x["name"] for x in art["labels"]]
    assert len(names) == len(set(names)) == 5000
    assert set(names) == {r["name"] for r in art["manifest"]} == {r["name"] for r in art["quality"]}
    for x in art["labels"]:
        assert len(x["charbb"]) == len(x["chars"]), x["name"]
        assert x["chars"].upper() == x["gt"], x["name"]


# ---------- c: labels ----------
def test_c_hard_label_checks(art):
    q = art["quality"]
    for col in (
        "charset_ok",
        "bb_count_ok",
        "bb_positive",
        "bb_in_bounds",
        "gt_in_small",
        "gt_in_medium",
    ):
        bad = [r["name"] for r in q if r[col] != "True"]
        assert not bad, f"{col}: {bad[:5]}"
    assert all(1 <= int(r["len"]) <= 22 for r in q)


def test_c_soft_flags_at_most_2pct(art):
    q = art["quality"]
    z = np.array([float(r["ppc_z"]) for r in q])
    assert np.isfinite(z).all(), "char-aspect z-score has NaN/inf"
    flagged = [r for r, zz in zip(q, z, strict=True) if r["monotonic"] == "False" or abs(zz) > 3.5]
    assert len(flagged) / len(q) <= 0.02, len(flagged)


# ---------- d: quality ----------
def test_d_quality(art):
    q = art["quality"]
    lod = np.mean([r["light_on_dark"] == "True" for r in q])
    assert 0.45 <= lod <= 0.60, lod
    tr = [r for r in q if r["split"] == "train"]
    blur_cut = np.percentile([float(r["blur"]) for r in tr], 1)
    flags = [
        r
        for r in tr
        if float(r["blur"]) < blur_cut
        or float(r["contrast"]) < 0.15
        or float(r["std"]) < 5
        or int(r["h"]) < 10
        or int(r["w"]) < 8
        or not 0.5 <= float(r["aspect"]) <= 16
    ]
    assert len(flags) / len(tr) <= 0.03, len(flags)


# ---------- e (IIIT part): leakage + nested test views, recomputed ----------
def test_e_views_match_their_definitions(art):
    v = art["views"]
    test = sorted(n for n in art["lab"] if n.startswith("test/"))
    train = sorted(n for n in art["lab"] if n.startswith("train/"))
    ht = np.array([art["ph"][n] for n in test], dtype=np.uint64)
    hr = np.array([art["ph"][n] for n in train], dtype=np.uint64)
    near_copy = (hamming_matrix(ht, hr) <= PHASH_MATCH).any(1)
    look = _pairs(art, test, train).any(1)
    train_scenes = {scene_of(n) for n in train}
    train_words = {art["lab"][n]["chars"].lower() for n in train}
    t1 = [n for n, nc in zip(test, near_copy, strict=True) if not nc]
    t2 = [
        n
        for n, nc, lk in zip(test, near_copy, look, strict=True)
        if not nc and not lk and scene_of(n) not in train_scenes
    ]
    t3 = [n for n in t2 if art["lab"][n]["chars"].lower() not in train_words]
    assert sorted(v["T0"]) == test and len(test) == 3000
    assert (sorted(v["T1"]), sorted(v["T2"]), sorted(v["T3"])) == (t1, t2, t3)
    assert set(v["T3"]) <= set(v["T2"]) <= set(v["T1"]) <= set(v["T0"])


def test_e_lexicons_shuffled_and_complete(art):
    lab = art["lab"]
    for key in ("small", "medium"):
        idx0 = np.mean([art["lex"][n][key][0] == lab[n]["gt"] for n in lab])
        assert idx0 < 0.10, f"GT still at index 0 in {idx0:.0%} of {key} lexicons"
    for n, lx in art["lex"].items():
        assert lab[n]["gt"] in lx["small"] and lab[n]["gt"] in lx["medium"]
        assert len(lx["small"]) == len(set(lx["small"])) and len(lx["medium"]) == len(
            set(lx["medium"])
        )


# ---------- f: split ----------
def test_f_split_sizes_and_coverage(art):
    s = art["split"]
    assert 350 <= len(s["val"]) <= 450, len(s["val"])
    train_names = {r["name"] for r in art["manifest"] if r["split"] == "train"}
    assert set(s["val"]) | set(s["train"]) == train_names
    assert not set(s["val"]) & set(s["train"])


def test_f_no_group_scene_or_lookalike_leak(art):
    s = art["split"]
    assert not {s["group_of"][n] for n in s["val"]} & {s["group_of"][n] for n in s["train"]}
    assert not {scene_of(n) for n in s["val"]} & {scene_of(n) for n in s["train"]}
    assert int(_pairs(art, s["val"], s["train"]).sum()) == 0


def test_f_parity_recomputed(art):
    """Recompute the chosen split's parity from the stored p-values and gaps (never trust `ok`)."""
    att = art["split"]["attempts"]
    chosen = next(a for a in att if a["seed"] == art["split"]["seed"])
    passes = min(chosen["p"].values()) >= 0.01 and max(chosen["max_gap_pt"].values()) <= 5.0
    assert passes or len(att) == 10, "parity failed without exhausting the 10 reseeds"
    assert all(
        a["ok"] == (min(a["p"].values()) >= 0.01 and max(a["max_gap_pt"].values()) <= 5.0)
        for a in att
    )


# ---------- i: packing (training.pack) ----------
@pytest.mark.parametrize("part", ["train", "val"])
def test_i_packed_rows_equal_engine_preprocessing(art, part):
    """64 random rows: slice + resize_pad == engine on the source file, bit for bit; label and
    source hash match; every label is CTC-feasible at T=32 (stages i, k)."""
    import hashlib

    from ocr_engine import decode
    from ocr_engine.preprocess import fit_pad, resize_pad
    from training.data import DEFAULT_RAW, IMG_SUBDIR
    from training.pack import PACKED, SIZE, T, check_packed, ctc_steps

    stem = PACKED / f"iiit_{part}"
    assert (PACKED / f"iiit_{part}_x.npy").exists(), "run `python -m training.pack iiit` first"
    x = np.load(f"{stem}_x.npy", mmap_mode="r")
    y = np.load(f"{stem}_y.npy")
    meta = check_packed(f"iiit_{part}")
    assert meta["source"] == art["split"][part] and len(x) == len(y) == meta["n"]
    for i in np.random.default_rng(0).choice(len(x), 64, replace=False):
        src = meta["source"][i]
        data = (DEFAULT_RAW / IMG_SUBDIR / src).read_bytes()
        assert hashlib.sha256(data).hexdigest() == meta["source_sha256"][i]
        h, w = meta["content_h"][i], meta["content_w"][i]
        # the loader augments only [:h, :w]: a wrong size would augment the zero pad too
        fit = fit_pad(decode(data), SIZE, symmetric=False)[1]
        assert (h, w) == (fit.content_h, fit.content_w)
        # outside the content is the zero pad, so pasting the content back (what the loader does
        # after augmenting; re-fitting would resize: 105 px wide -> 104) restores the row exactly
        assert not x[i, h:].any() and not x[i, :, w:].any()
        assert np.array_equal(x[i], resize_pad(decode(data)))
        assert y[i] == art["lab"][src]["chars"]
    assert max(ctc_steps(s) for s in y) <= T


# ---------- g: synthetic words (training.synth) ----------
@pytest.fixture(scope="module")
def synth():
    _need_data()
    from training.pack import PACKED, check_packed

    assert (PACKED / "synth_x.npy").exists(), "run `python -m training.synth` first"
    meta = check_packed("synth")
    return {
        "x": np.load(PACKED / "synth_x.npy", mmap_mode="r"),
        "y": np.load(PACKED / "synth_y.npy"),
        "font": [s.split("/")[-1] for s in meta["source"]],
        "render": json.loads((PACKED / "synth_render.json").read_text()),
        "x_sha256": meta["x_sha256"],
    }


def test_g_fonts_are_locked_ofl_files():
    import hashlib

    from training.synth import FONTS, LOCK, font_files

    lock = json.loads(LOCK.read_text())
    assert set(lock) == set(font_files()) and len(lock) >= 4
    for fam, entry in lock.items():
        assert (
            (FONTS / entry["license_file"])
            .read_text(encoding="utf-8")
            .count("SIL Open Font License")
        )
        assert (
            hashlib.sha256((FONTS / entry["file"]).read_bytes()).hexdigest() == entry["sha256"]
        ), fam


def test_g_fonts_draw_their_own_glyphs_not_a_fallback():
    from PIL import Image, ImageDraw, ImageFont

    from training.synth import font_files

    def draw(font):
        img = Image.new("L", (400, 60), 0)
        ImageDraw.Draw(img).text((5, 5), "Invoice 2026 qjxz", font=font, fill=255)
        return np.asarray(img)

    refs = [draw(ImageFont.load_default(size=36))]
    if Path("C:/Windows/Fonts/arial.ttf").exists():
        refs.append(draw(ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 36)))
    for fam, path in font_files().items():
        mine = draw(ImageFont.truetype(str(path), 36))
        assert mine.any() and all(not np.array_equal(mine, r) for r in refs), fam


def test_g_labels_covered_by_their_font_and_never_a_test_word(art, synth):
    from training.metrics import adapt
    from training.synth import covered, font_files

    fonts = font_files()
    cover = {f: covered(p, "".join(set("".join(synth["y"])))) for f, p in fonts.items()}
    assert all(set(t) <= cover[f] for t, f in zip(synth["y"], synth["font"], strict=True))
    test_words = {
        w.casefold() for r in art["labels"] if r["split"] == "test" for w in (r["chars"], r["gt"])
    }
    # also once the metric strips case and punctuation: "@18%" is scored as "18"
    assert (
        not {f(t) for t in synth["y"] for f in (str.casefold, lambda t: adapt(t, cs=False))}
        & test_words
    )


def test_g_polarity_and_aspect(synth):
    inv = np.mean([r["inverted"] for r in synth["render"]])
    assert 0.40 <= inv <= 0.60
    assert max(r["aspect"] for r in synth["render"]) <= 8


def test_g_zero_shot_cer_per_font(synth):
    """Rendering check with the pinned pretrained recognizer: no font reads much worse than the others
    (<= 2x the median font CER); <= 2% of samples unreadable (CER > 0.5)."""
    from training.metrics import METRICS, per_sample, punct_recall
    from training.pack import PACKED

    preds = pretrained_reads(synth["x"])
    ps = per_sample(preds, list(synth["y"]))
    cer = ps["dist"] / np.maximum(ps["n_gt"], 1)
    fonts = np.array(synth["font"])
    by_font = {
        f: float(METRICS["cer"]({k: v[fonts == f] for k, v in ps.items()})) for f in set(fonts)
    }
    med = float(np.median(list(by_font.values())))
    report = {f: round(c, 4) for f, c in sorted(by_font.items())}
    report |= {
        "all": round(float(METRICS["cer"](ps)), 4),
        "exact_raw": round(
            float(np.mean([p == t for p, t in zip(preds, synth["y"], strict=True)])), 4
        ),
    }
    report |= {
        "punct_recall": round(punct_recall(preds, list(synth["y"])), 4),
        "model_sha256": PRETRAINED_REC_SHA,
        "x_sha256": {"synth": synth["x_sha256"]},  # the file judged: a rebuilt set makes it stale
    }
    fonts_ok = all(c <= 2 * med for c in by_font.values())
    unreadable = float((cer > 0.5).mean())
    report |= {"unreadable_share": round(unreadable, 4), "pass": fonts_ok and unreadable <= 0.02}
    (PACKED / "synth_zero_shot.json").write_text(json.dumps(report, indent=1))  # verdict included
    assert fonts_ok, by_font
    assert unreadable <= 0.02, unreadable


def test_g_ban_survives_punctuation_stripping():
    from doctr.datasets import VOCABS

    from training.synth import allowed

    banned = {"18", "customers"}
    assert not allowed("@18%", banned, VOCABS["french"])
    assert not allowed("Customer's", banned, VOCABS["french"])
    assert allowed("Rs.1,250.00", banned, VOCABS["french"])


# ---------- h: CORD-v2 word crops (training.cord) ----------
CORD_SETS = {
    "cord_train": "train/",
    "cord_dev": "validation/",
}  # the CORD test split is never packed


@pytest.fixture(scope="module")
def cord():
    _need_data()
    from training.pack import PACKED, check_packed

    out = {}
    for name in CORD_SETS:
        assert (PACKED / f"{name}_x.npy").exists(), "run `python -m training.cord` first"
        meta = check_packed(name)
        out[name] = {
            "x": np.load(PACKED / f"{name}_x.npy", mmap_mode="r"),
            "y": np.load(PACKED / f"{name}_y.npy"),
            "source": meta["source"],
            "x_sha256": meta["x_sha256"],
        }
    return out


def test_h_crops_come_from_their_own_split_with_clean_labels(cord):
    import unicodedata

    for name, prefix in CORD_SETS.items():
        assert all(s.startswith(prefix) for s in cord[name]["source"]), name
        assert all(
            unicodedata.is_normalized("NFC", t) and not any(c.isspace() for c in t)
            for t in cord[name]["y"]
        ), name


def test_h_zero_shot_flags_and_orientation(cord):
    """<= 5% of crops unreadable (CER > 0.5) by the pinned pretrained recognizer, and no image whose
    every crop is unreadable (that means a rotated or mis-scaled image, not hard text). cord_dev's
    punctuation recall here is the baseline the training forgetting gate compares against."""
    from training.metrics import METRICS, per_sample, punct_recall
    from training.pack import PACKED

    report = {
        "model_sha256": PRETRAINED_REC_SHA,
        "x_sha256": {n: d["x_sha256"] for n, d in cord.items()},
    }
    for name, d in cord.items():
        preds, gts = pretrained_reads(d["x"]), list(d["y"])
        ps = per_sample(preds, gts)
        bad = ps["dist"] / np.maximum(ps["n_gt"], 1) > 0.5
        img = np.array([s.rsplit("/", 1)[0] for s in d["source"]])
        all_bad = sorted(i for i in set(img) if bad[img == i].all())
        report[name] = {
            "n": len(gts),
            "cer": round(float(METRICS["cer"](ps)), 4),
            "exact_raw": round(
                float(np.mean([p == t for p, t in zip(preds, gts, strict=True)])), 4
            ),
            "punct_recall": round(punct_recall(preds, gts), 4),
            "unreadable_share": round(float(bad.mean()), 4),
            "all_unreadable_images": all_bad,
            "pass": bool(bad.mean() <= 0.05 and not all_bad),
        }
    (PACKED / "cord_zero_shot.json").write_text(json.dumps(report, indent=1))  # verdict included
    assert all(report[n]["pass"] for n in cord), report


def test_h_rows_recut_from_the_parquet_files(cord):
    """64 random rows per set, cut again from the downloaded files: same pixels, same label, and the
    photo's own annotation says it belongs to that split (guards against rows misaligned with labels)."""
    from ocr_engine import decode
    from ocr_engine.preprocess import crop, fit_pad
    from training.cord import PAD, boxes, rows
    from training.pack import SIZE

    meta_split = {"train": "train", "validation": "valid"}
    rng = np.random.default_rng(0)
    for name, d in cord.items():
        split = CORD_SETS[name].rstrip("/")
        pick = {d["source"][i]: int(i) for i in rng.choice(len(d["source"]), 64, replace=False)}
        want = {src.rsplit("/", 1)[0] for src in pick}
        checked = 0
        for gt, data in rows(split):
            img_id = f"{split}/{gt['meta']['image_id']}"
            if img_id not in want:
                continue
            assert gt["meta"]["split"] == meta_split[split], img_id
            rgb = decode(data)
            for k, (box, text) in enumerate(boxes(gt, rgb.shape[:2])):
                i = pick.get(f"{img_id}/{k}")
                if i is not None:
                    fitted, _ = fit_pad(crop(rgb, *box, PAD), SIZE, symmetric=False)
                    assert np.array_equal(d["x"][i], fitted) and d["y"][i] == text, (name, i)
                    checked += 1
        assert checked == 64, (name, checked)


def test_h_no_cord_photo_in_two_splits(cord):
    """CORD stores some photos in two splits (re-encoded). No packed train photo may be a validation
    or test photo, and no packed dev photo a test photo, recomputed from the downloaded files."""
    from training.cord import HELD_OUT, image_index, same_photo

    index = {s: image_index(s) for s in ("train", "validation", "test")}
    for name, d in cord.items():
        split = CORD_SETS[name].rstrip("/")
        ids, ph, seqs = index[split]
        used = np.isin(ids, [src.rsplit("/", 1)[0] for src in d["source"]])
        later = [index[s] for s in HELD_OUT[split]]
        dup = same_photo(
            ph, seqs, np.concatenate([i[1] for i in later]), [q for i in later for q in i[2]]
        )
        assert not (used & dup).any(), (name, np.asarray(ids)[used & dup][:5])
        assert dup.any(), name  # the rule still finds the known copies (27 train, 1 dev, 24 Dec)


def test_h_boxes_crops_and_reasons():
    from doctr.datasets import VOCABS

    from ocr_engine.preprocess import crop
    from training.cord import boxes, reason

    quad = {"x1": 10, "y1": 20, "x2": 410, "y2": 20, "x3": 410, "y3": 60, "x4": 10, "y4": 60}
    off = {"x1": 380, "y1": 180, "x2": 500, "y2": 180, "x3": 500, "y3": 260, "x4": 380, "y4": 260}
    gt = {
        "meta": {"image_size": {"width": 400, "height": 200}},
        "valid_line": [
            {"words": [{"quad": quad, "text": " Cafe\u0301 "}, {"quad": off, "text": "x"}]}
        ],
    }
    (b0, t0), (b1, _) = boxes(gt, (100, 200))  # decoded at half size
    assert b0 == (5.0, 10.0, 200, 30.0) and t0 == "Caf\u00e9"  # scaled, clipped, stripped, NFC
    assert b1 == (190.0, 90.0, 200, 100)  # clipped to the image
    with pytest.raises(ValueError, match="annotated as 400x200"):
        boxes(gt, (200, 200))  # reshaped, not scaled
    img = np.zeros((100, 200, 3), np.uint8)
    assert crop(img, *b1, 0.1).shape == (100 - 89, 200 - 189, 3)  # floor/ceil, then clipped
    v = VOCABS["french"]
    assert reason((0, 0, 50, 7.5), "ok", v).startswith("box under")
    assert reason((0, 0, 50, 20), "SUB TOTAL", v) == "empty text or inner space"
    assert reason((0, 0, 50, 20), "\u20a9100", v) == "character outside the vocab"
    assert reason((0, 0, 50, 20), "a" * 33, v).startswith("needs more than")
    assert reason((0, 0, 50, 20), "Rp9,736", v) is None


# ---------- e: replay sets vs IIIT test ----------
REPLAY = ("synth", "cord_train")


def test_e_replay_never_looks_like_a_test_image():
    """Every replay set against IIIT test by the one look-alike rule (DATA_CARD), hashed from the packed
    content the model trains on, against IIIT test hashed the same way. Both builders skip look-alikes,
    so this checks the packed files on disk, as they are now. Writes results/replay_leak.json."""
    _need_data()
    from training.data import ROOT, iiit_test_index, looks_like_test, rgb_phash
    from training.pack import PACKED, check_packed

    test = iiit_test_index()
    report = {}
    for name in REPLAY:
        assert (PACKED / f"{name}_x.npy").exists(), f"replay set {name} is not packed"
        meta = check_packed(name)
        x = np.load(PACKED / f"{name}_x.npy", mmap_mode="r")
        y = list(np.load(PACKED / f"{name}_y.npy"))
        hw = zip(meta["content_h"], meta["content_w"], strict=True)
        ph = np.array([rgb_phash(x[i, :h, :w]) for i, (h, w) in enumerate(hw)], np.uint64)
        report[name] = {
            "n": len(y),
            "hits": int(looks_like_test(ph, y, *test).sum()),
            "x_sha256": meta["x_sha256"],
        }
    report = {"hits": sum(r["hits"] for r in report.values()), "sets": report}
    (ROOT / "results" / "replay_leak.json").write_text(json.dumps(report, indent=1))
    assert report["hits"] == 0, report


def test_e_lookalike_rule_on_replay_rows():
    """looks_like_test: a near-copy hits whatever its word; 7-10 bits only with the same word."""
    from training.data import looks_like_test

    test = (np.array([0b11111111111], np.uint64), ["sale"])
    ph = np.array([0b11111, 0b1111, 0b111, 0b111, 0b1, 0], np.uint64)  # 6, 7, 8, 8, 10, 11 bits
    words = ["x", "x", "SALE", "x", "Sale", "sale"]
    assert looks_like_test(ph, words, *test).tolist() == [True, False, True, False, True, False]


def test_k_freeze_bn_keeps_running_stats():
    """train_mode(freeze_bn=True): a training forward pass leaves BN statistics untouched, while
    the plain train mode still updates them (so the test would catch a no-op)."""
    import torch

    from training.train import train_mode

    def stats_after_forward(freeze):
        m = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
        train_mode(m, freeze)
        m(torch.randn(8, 3, 8, 8) * 5 + 3)
        return m[1].running_mean.clone(), m[0].training

    frozen, conv_training = stats_after_forward(True)
    assert torch.equal(frozen, torch.zeros(4)) and conv_training
    assert not torch.equal(stats_after_forward(False)[0], torch.zeros(4))


def test_k_with_punct_only_adds_punctuation():
    """A read replaces the IIIT label only if it adds non-alphanumerics; case and letters must match."""
    from training.train import with_punct

    assert with_punct("$10.25", "1025") == "$10.25"
    assert with_punct("You've", "Youve") == "You've"
    assert with_punct("you've", "Youve") == "Youve"  # case differs: keep the label
    assert with_punct("Guerlédan", "Guerledan") == "Guerledan"  # accent replaces a letter
    assert with_punct("lif.", "life") == "life"
    assert with_punct("life", "life") == "life"
    assert with_punct("Café", "Caf") == "Caf"  # an accented letter is a letter, not punctuation


def test_k_restored_labels_only_add_punctuation():
    """The pinned pretrained model relabels IIIT val: only non-alphanumerics are added, and the
    count is fixed by the model's hash (37 of 400; 154 of 1600 on train)."""
    _need_data()
    from training.pack import PACKED
    from training.train import restored_labels

    old, new = np.load(PACKED / "iiit_val_y.npy"), restored_labels("iiit_val")
    assert all("".join(c for c in n if c.isalnum()) == o for o, n in zip(old, new, strict=True))
    assert int((old != new).sum()) == 37


def test_k_seeds_do_not_share_epoch_orders():
    """Mix seeded with seed + epoch made seed 1's epoch 0 equal seed 0's epoch 1 (a bug found in review)."""
    from training.train import Mix

    s0, s1 = Mix(100, 300, 0), Mix(100, 300, 1)
    s0_epochs = [list(s0) for _ in range(3)]
    assert all(list(s1) != e for e in s0_epochs)
    assert sum(i >= 100 for i in s0_epochs[0]) == 100  # still 1:1


def test_k_no_iiit_epoch_is_replay_only_and_iiit_sized():
    """--no-iiit: an epoch draws 2 x n_iiit distinct replay rows (no IIIT index can appear)."""
    from training.train import Mix

    e = list(Mix(0, 500, 0, draws=200))
    assert len(e) == len(Mix(0, 500, 0, draws=200)) == 200 and len(set(e)) == 200
    assert all(0 <= i < 500 for i in e)
