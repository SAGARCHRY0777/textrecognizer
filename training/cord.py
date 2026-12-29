"""Stage h: CORD-v2 word crops, for replay (train split) and the punctuation gate (validation).

CORD-v2 (naver-clova-ix/cord-v2 on Hugging Face, CC BY 4.0): receipt photos whose `valid_line` words
each carry a quad and their text. Each quad becomes an axis-aligned box, cut by the engine's own
`crop` (box + 10% of its height), so a replay crop looks like what the engine feeds the recognizer.
`repeating_symbol` and `dontcare` regions are never used.

CORD stores some photos in two splits, re-encoded (13 dev and 14 test photos are also in
train). So a train photo that is also in validation or test is dropped, and a validation photo that
is also in test: the test split is read only to hash its photos, never packed, and stays fully held
out for the 28 Dec redaction and tau checks.

Dropped, with the count per reason in data/packed/cord_build.json: photos also in a later split,
empty or out-of-image boxes, boxes under 8 px high, empty text or text with inner spaces, characters
outside the vocab, labels too long for CTC (T = 32), crops wider than 8:1 (the engine reads those in
6:1 pieces, never whole), and, in train only, crops that look like an IIIT test image (the DATA_CARD look-alike rule).
Text is NFC. An image that does not decode, or whose size disagrees with its annotation, stops the build.

Run: python -m training.cord     (reads data/cord_raw/data/*.parquet, written by the download)
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from collections.abc import Iterator

import numpy as np
import pyarrow.parquet as pq

from ocr_engine import decode
from ocr_engine.engine import EngineConfig
from ocr_engine.image_io import encode_png
from ocr_engine.preprocess import crop, fit_pad
from ocr_engine.recognizer import CRITICAL_AR
from training.data import (
    OUT,
    PHASH_MATCH,
    hamming_matrix,
    iiit_test_index,
    looks_like_test,
    rgb_phash,
)
from training.pack import PACKED, SIZE, T, ctc_steps, pack

RAW = OUT / "cord_raw" / "data"
SETS = {"train": "cord_train", "validation": "cord_dev"}  # test: hashed, never packed
HELD_OUT = {"train": ("validation", "test"), "validation": ("test",)}
MIN_H = 8
PAD = EngineConfig().crop_pad
OOV, TOO_LONG = "character outside the vocab", f"needs more than {T} CTC steps"


def rows(split: str) -> Iterator[tuple[dict, bytes]]:
    """(ground truth, image bytes) of every image of one split, in file order."""
    files = sorted(RAW.glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {split}-*.parquet under {RAW}: download CORD-v2 first")
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=16):
            for row in batch.to_pylist():
                yield json.loads(row["ground_truth"]), row["image"]["bytes"]


def word_seq(gt: dict) -> tuple[str, ...]:
    return tuple(w["text"] for line in gt["valid_line"] for w in line["words"])


def image_index(split: str) -> tuple[list[str], np.ndarray, list[tuple[str, ...]]]:
    """Image ids, whole-photo pHashes and word sequences of one split."""
    ids, ph, seqs = [], [], []
    for gt, data in rows(split):
        ids.append(f"{split}/{gt['meta']['image_id']}")
        ph.append(rgb_phash(decode(data)))
        seqs.append(word_seq(gt))
    return ids, np.array(ph, np.uint64), seqs


def same_photo(ph: np.ndarray, seqs: list, held_ph: np.ndarray, held_seqs: list) -> np.ndarray:
    """Per photo: is it also in the held-out set? Copies sit 0-2 bits apart with mostly the same
    words; different receipts are >= 7 bits apart (24 Dec), so <= 6 bits or the same word list."""
    near = (hamming_matrix(ph, held_ph) <= PHASH_MATCH).any(1)
    held = set(held_seqs)
    return near | np.array([bool(s) and s in held for s in seqs], bool)


def boxes(gt: dict, hw: tuple[int, int]) -> list[tuple[tuple[float, float, float, float], str]]:
    """(x0, y0, x1, y1) in decoded-image pixels and NFC text, for every valid_line word.
    Quads refer to meta.image_size; a uniformly scaled image is mapped back, a reshaped one refused."""
    h, w = hw
    size = gt["meta"]["image_size"]
    sx, sy = w / size["width"], h / size["height"]
    if abs(sx - sy) > 0.01 * max(sx, sy):
        raise ValueError(f"image is {w}x{h} but annotated as {size['width']}x{size['height']}")
    out = []
    for line in gt["valid_line"]:
        for word in line["words"]:
            q = word["quad"]
            xs = [q[f"x{i}"] * sx for i in range(1, 5)]
            ys = [q[f"y{i}"] * sy for i in range(1, 5)]
            box = (max(0.0, min(xs)), max(0.0, min(ys)), min(w, max(xs)), min(h, max(ys)))
            out.append((box, unicodedata.normalize("NFC", word["text"].strip())))
    return out


def reason(box: tuple[float, float, float, float], text: str, vocab: str) -> str | None:
    """Why a word is not used, or None."""
    x0, y0, x1, y1 = box
    if not (x0 < x1 and y0 < y1):
        return "empty or out-of-image box"
    if y1 - y0 < MIN_H:
        return f"box under {MIN_H} px high"
    if not text or any(c.isspace() for c in text):
        return "empty text or inner space"
    if set(text) - set(vocab):
        return OOV
    if ctc_steps(text) > T:
        return TOO_LONG
    return None


def build(split: str, vocab: str, iiit_test, held) -> tuple[list[tuple[str, bytes, str]], dict]:
    """Crops of one split as pack() items, plus what was dropped and why.
    held: (pHashes, word sequences) of the photos in the later splits."""
    items, phs, why, oov = [], [], Counter(), Counter()
    images = words = vocab_checked = 0
    seen: set[str] = set()
    for gt, data in rows(split):
        images += 1
        img_id = f"{split}/{gt['meta']['image_id']}"
        if img_id in seen:
            raise ValueError(f"two images share the id {img_id}")
        seen.add(img_id)
        try:
            rgb = decode(data)
            found = boxes(gt, rgb.shape[:2])
        except ValueError as e:
            raise ValueError(f"{img_id}: {e}") from e
        ph = np.array([rgb_phash(rgb)], np.uint64)
        if same_photo(ph, [word_seq(gt)], *held)[0]:
            why["photo also in a later split"] += 1
            continue
        for k, (box, text) in enumerate(found):
            words += 1
            r = reason(box, text, vocab)
            vocab_checked += r in (None, OOV, TOO_LONG)
            if r == OOV:
                oov.update(set(text) - set(vocab))
            c = crop(rgb, *box, PAD) if r is None else None
            if c is not None and c.shape[1] > CRITICAL_AR * c.shape[0]:
                r = f"crop wider than {CRITICAL_AR}:1"
            if r:
                why[r] += 1
                continue
            fitted, fit = fit_pad(c, SIZE, symmetric=False)
            items.append((f"{img_id}/{k}", encode_png(c), text))
            phs.append(rgb_phash(fitted[: fit.content_h, : fit.content_w]))
    hit = np.zeros(len(items), bool)
    if split == "train":  # replay only: dev is never trained on
        hit = looks_like_test(np.array(phs, np.uint64), [t for *_, t in items], *iiit_test)
        why["looks like an IIIT test image"] = int(hit.sum())
    report = {
        "images": images,
        "words": words,
        "dropped": dict(why.most_common()),
        "oov_rate": round(why[OOV] / max(vocab_checked, 1), 4),
        "oov_chars": dict(oov.most_common(20)),
        # mostly a lone "1" matching IIIT test "1"s by the same-word rule: chance, but one rule everywhere
        "lookalike_words": dict(
            Counter(t for (*_, t), h in zip(items, hit, strict=True) if h).most_common(10)
        ),
    }
    items = [it for it, h in zip(items, hit, strict=True) if not h]
    report["kept"] = len(items)
    report["images_used"] = len({src.rsplit("/", 1)[0] for src, *_ in items})
    return items, report


def dev_pages() -> Iterator[
    tuple[str, np.ndarray, list[tuple[tuple[float, float, float, float], str]]]
]:
    """(image id, RGB, ground-truth words) of the CORD validation photos packed into cord_dev, i.e.
    without the ones that are also in test. For page-level checks: INT8 gate, tau."""
    used = {
        s.rsplit("/", 1)[0]
        for s in json.loads((PACKED / "cord_dev_meta.json").read_text())["source"]
    }
    for gt, data in rows("validation"):
        img_id = f"validation/{gt['meta']['image_id']}"
        if img_id in used:
            rgb = decode(data)
            yield img_id, rgb, [(b, t) for b, t in boxes(gt, rgb.shape[:2]) if t]


def main() -> None:
    from doctr.datasets import VOCABS

    vocab = VOCABS["french"]
    iiit_test = iiit_test_index()
    index = {s: image_index(s) for s in ("validation", "test")}
    out = {"revision": (OUT / "cord_raw.revision").read_text().strip(), "sets": {}}
    for split, name in SETS.items():
        later = [index[s] for s in HELD_OUT[split]]
        held = (np.concatenate([i[1] for i in later]), [q for i in later for q in i[2]])
        items, report = build(split, vocab, iiit_test, held)
        pack(name, items, vocab)
        out["sets"][name] = report
        print(name, json.dumps(report))
    (PACKED / "cord_build.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
