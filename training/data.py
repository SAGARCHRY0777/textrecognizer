"""IIIT-5K data pipeline, stages a-d and f, plus test views T0-T3 (DATA_CARD).

Run: python -m training.data [--raw ../data] [--seed 0]
Reads the raw folder read-only; writes derived artifacts to data/ and audit/ (both git-ignored).
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import random
import re
import struct
import zipfile
import zlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT.parent / "data"
OUT = ROOT / "data"
# docTR pretrained crnn_mobilenet_v3_large as ONNX: zero-shot gates, preprocess parity, and the
# ship-rule fallback. training/export.py copies it here when it exports the pretrained weights.
PRETRAINED_REC = OUT / "models" / "rec_pretrained.onnx"
PRETRAINED_REC_SHA = "2cf89289c9d41e3fdba49295529299d72006438a014eb90b33e61ce1c9d09c63"
AUDIT = ROOT / "audit"
IMG_SUBDIR = Path("IIIT5K-Word_V3.0/IIIT5K")
SPLITS = ("train", "test")
PNG_SIG = b"\x89PNG\r\n\x1a\n"
IEND = b"\x00\x00\x00\x00IEND\xaeB`\x82"
PHASH_MATCH = 6  # Hamming <= 6 bits = near-copy (one threshold everywhere)
SAME_WORD_MATCH = 10  # same word AND <= 10 bits = look-alike (re-crop of one photo, or same sign)
LEN_BUCKETS = ((1, 2), (3, 4), (5, 6), (7, 9), (10, 99))
ASPECT_EDGES = (1, 2, 3, 4, 6, 8)


# ---------- small helpers ----------
def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def onnx_reads(x, path: Path) -> list[str]:
    """Greedy reads of packed rows (N, 32, 128, 3) by an exported recognizer: the rows already are
    the engine's 32x128 input, so they go straight to the session."""
    import onnxruntime as ort

    from ocr_engine.preprocess import normalize
    from ocr_engine.recognizer import Recognizer, ctc_greedy

    rec = Recognizer(str(path), ort.SessionOptions())
    preds = []
    for i in range(0, len(x), 256):
        batch = normalize(np.asarray(x[i : i + 256]), rec.mean, rec.std)
        preds += [t for t, _ in ctc_greedy(rec.session.run(None, {"input": batch})[0], rec.vocab)]
    return preds


def pinned_rec() -> Path:
    """data/models/rec_pretrained.onnx after checking its pin (raises, not assert: survives python -O)."""
    if hashlib.sha256(PRETRAINED_REC.read_bytes()).hexdigest() != PRETRAINED_REC_SHA:
        raise RuntimeError(
            "data/models/rec_pretrained.onnx must be docTR's pretrained mobilenet export (python -m training.export)"
        )
    return PRETRAINED_REC


def pretrained_reads(x) -> list[str]:
    """onnx_reads by the PRETRAINED recognizer, pinned by hash: zero-shot data gates and the IIIT
    punctuation relabelling must not depend on a trained model."""
    return onnx_reads(x, pinned_rec())


def png_ihdr(b: bytes) -> tuple[int, int, int, int]:
    """(width, height, bitdepth, colortype) from the PNG header, without decoding."""
    if b[:8] != PNG_SIG or b[12:16] != b"IHDR":
        raise ValueError("not a PNG")
    w, h, depth, ctype = struct.unpack(">IIBB", b[16:26])
    return w, h, depth, ctype


def decode_rgb(b: bytes) -> np.ndarray:
    """Decode to uint8 RGB (gray -> 3ch, alpha composited as the engine does, 16-bit >> 8)."""
    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("decode failed")
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        a = img[..., 3:4].astype(np.float32) / 255.0
        img = (img[..., :3] * a + 255.0 * (1.0 - a)).round().astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def phash(gray: np.ndarray) -> int:
    """64-bit DCT perceptual hash: imagehash.phash's definition (32x32 -> DCT -> 8x8 > median incl. DC),
    but resized with cv2 INTER_AREA instead of PIL LANCZOS, so values differ from imagehash by ~2 bits."""
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8]
    bits = (low > np.median(low)).flatten()
    return int("".join("1" if x else "0" for x in bits), 2)


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.bitwise_count(a[:, None] ^ b[None, :]).astype(np.int16)


def len_bucket(n: int) -> int:
    return next(i for i, (lo, hi) in enumerate(LEN_BUCKETS) if lo <= n <= hi)


def aspect_bucket(ar: float) -> int:
    return int(np.searchsorted(ASPECT_EDGES, ar, side="right"))


def case_type(s: str) -> str:
    if s.isdigit():
        return "digits"
    if s.isalpha():
        if s.isupper():
            return "upper"
        if s.islower():
            return "lower"
        if s[0].isupper() and s[1:].islower():
            return "title"
    return "mixed"


def parse_charbb(s: str) -> np.ndarray:
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?", s)]
    if len(nums) % 4:
        raise ValueError(f"charBB has {len(nums)} numbers, not a multiple of 4")
    return np.asarray(nums, dtype=np.float32).reshape(-1, 4)  # x, y, w, h


# ---------- stage a: ingest ----------
def ingest(raw: Path, check_zip: bool = True) -> list[dict]:
    zip_path = raw.parent / "data.zip"
    zcrc = {}
    if check_zip:
        if not zip_path.exists():
            raise FileNotFoundError(
                f"{zip_path} missing; pass --no-zip to skip the CRC cross-check"
            )
        with zipfile.ZipFile(zip_path) as z:
            zcrc = {i.filename: i.CRC for i in z.infolist()}
    rows = []
    for split in SPLITS:
        for p in sorted((raw / IMG_SUBDIR / split).glob("*.png")):
            b = p.read_bytes()
            w, h, depth, ctype = png_ihdr(b)
            scene, idx = p.stem.split("_")
            zkey = f"{IMG_SUBDIR.as_posix()}/{split}/{p.name}"
            rows.append(
                {
                    "name": f"{split}/{p.name}",
                    "split": split,
                    "scene": int(scene),
                    "idx": int(idx),
                    "sha256": sha256(b),
                    "bytes": len(b),
                    "w": w,
                    "h": h,
                    "bitdepth": depth,
                    "colortype": ctype,
                    "iend_ok": b.endswith(IEND),
                    "zip_crc_ok": (zcrc.get(zkey) == zlib.crc32(b)) if check_zip else "skipped",
                }
            )
    return rows


# ---------- stage b: schema ----------
def _read_unique(path: Path, header: list[str]) -> dict[str, dict]:
    """CSV rows keyed by ImgName; raises (not assert: survives python -O) on bad header or duplicates."""
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        if r.fieldnames != header:
            raise ValueError(f"{path.name}: header {r.fieldnames}, expected {header}")
        rows = list(r)
    out = {row["ImgName"]: row for row in rows}
    if len(out) != len(rows):
        raise ValueError(f"{path.name}: {len(rows) - len(out)} duplicate ImgName rows")
    return out


def read_labels(raw: Path) -> list[dict]:
    out = []
    for split in SPLITS:
        data = _read_unique(
            raw / f"{split}data.csv", ["ImgName", "GroundTruth", "smallLexi", "mediumLexi"]
        )
        cb = _read_unique(raw / f"{split}CharBound.csv", ["ImgName", "chars", "charBB"])
        if set(data) != set(cb):
            raise ValueError(
                f"{split}: data/CharBound name sets differ by {len(set(data) ^ set(cb))}"
            )
        for name in sorted(data):
            d, c = data[name], cb[name]
            if not c["chars"]:
                raise ValueError(f"{name}: empty label")
            out.append(
                {
                    "name": name,
                    "split": split,
                    "gt": d["GroundTruth"],
                    "chars": c["chars"],
                    "charbb": parse_charbb(c["charBB"]).tolist(),
                    "small_lexi": ast.literal_eval(d["smallLexi"]),
                    "medium_lexi": ast.literal_eval(d["mediumLexi"]),
                }
            )
    return out


# ---------- stages c + d: label flags and image quality ----------
def analyse(raw: Path, manifest: list[dict], labels: list[dict]) -> list[dict]:
    lab = {x["name"]: x for x in labels}
    rows = []
    for m in manifest:
        lb = lab[m["name"]]
        rgb = decode_rgb((raw / IMG_SUBDIR / m["name"]).read_bytes())
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        bb = np.asarray(lb["charbb"], dtype=np.float32).reshape(-1, 4)
        x = bb[:, 0]
        thr, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark, bright = gray[gray <= thr], gray[gray > thr]
        ring = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]]).astype(np.float32)
        border = float(np.median(ring))
        mu_d = float(dark.mean()) if dark.size else 0.0
        mu_b = float(bright.mean()) if bright.size else 255.0
        light_on_dark = abs(border - mu_d) < abs(border - mu_b)  # background is the dark class
        # blur measured at the model's height, resampled the way the model sees it (LINEAR when upscaling)
        s32 = cv2.resize(
            gray,
            (max(1, round(w * 32 / h)), 32),
            interpolation=cv2.INTER_AREA if h > 32 else cv2.INTER_LINEAR,
        )
        r, g, b_ = (rgb[..., i].astype(np.float32) for i in range(3))
        rg, yb = r - g, 0.5 * (r + g) - b_
        colorful = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
        mask = np.zeros((h, w), bool)
        for bx, by, bw, bh in bb.astype(int):
            mask[max(by, 0) : max(by + bh, 0), max(bx, 0) : max(bx + bw, 0)] = True
        rows.append(
            {
                "name": m["name"],
                "split": m["split"],
                "w": w,
                "h": h,
                "aspect": w / h,
                "len": len(lb["chars"]),
                "case": case_type(lb["chars"]),
                "gt_eq_upper": lb["chars"].upper() == lb["gt"],
                "charset_ok": bool(re.fullmatch(r"[0-9A-Za-z]+", lb["chars"])),
                "bb_count_ok": len(bb) == len(lb["chars"]),
                "bb_positive": bool((bb[:, 2] > 0).all() and (bb[:, 3] > 0).all()),
                "bb_in_bounds": bool(
                    (bb[:, 0] >= -2).all()
                    and (bb[:, 1] >= -2).all()
                    and (bb[:, 0] + bb[:, 2] <= w + 2).all()
                    and (bb[:, 1] + bb[:, 3] <= h + 2).all()
                ),
                "monotonic": bool((np.diff(x) >= -2).all()),
                "px_per_char": w / max(len(lb["chars"]), 1),
                "char_h": float(np.median(bb[:, 3])),
                "fill": float(
                    mask.mean()
                ),  # ink-box union / crop (gaps between letters count as empty)
                "tight": float(  # word box (all chars) / crop: how much margin the crop has
                    (min((bb[:, 0] + bb[:, 2]).max(), w) - max(bb[:, 0].min(), 0))
                    * (min((bb[:, 1] + bb[:, 3]).max(), h) - max(bb[:, 1].min(), 0))
                    / (w * h)
                ),
                "gt_in_small": lb["gt"] in lb["small_lexi"],
                "gt_in_medium": lb["gt"] in lb["medium_lexi"],
                "gt_small_idx": lb["small_lexi"].index(lb["gt"])
                if lb["gt"] in lb["small_lexi"]
                else -1,
                "gt_medium_idx": lb["medium_lexi"].index(lb["gt"])
                if lb["gt"] in lb["medium_lexi"]
                else -1,
                "blur": float(cv2.Laplacian(s32, cv2.CV_64F).var()),
                "contrast": float((np.percentile(gray, 95) - np.percentile(gray, 5)) / 255.0),
                "std": float(gray.std()),
                "light_on_dark": bool(light_on_dark),
                "colorful": colorful,
                "phash": phash(gray),
            }
        )
    # Scale-free label/length sanity: log(width / (height * len)) = log mean char aspect.
    # Raw px/char just tracks image size; this flags crops whose label length does not fit the image.
    ca = np.log([r["w"] / (r["h"] * r["len"]) for r in rows])
    med = np.median(ca)
    mad = np.median(np.abs(ca - med)) or 1.0
    for r, z in zip(rows, 0.6745 * (ca - med) / mad, strict=True):
        r["ppc_z"] = float(z)
    return rows


# ---------- stage e (IIIT part) + test views ----------
def union_find_groups(n: int, pairs: np.ndarray) -> np.ndarray:
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(n)])


def scene_of(name: str) -> int:
    return int(name.split("/")[1].split("_")[0])


def lookalike(d: np.ndarray, same_label: np.ndarray) -> np.ndarray:
    """Pairs treated as the same sample: near-copy (<= PHASH_MATCH bits) OR same word within
    SAME_WORD_MATCH bits. The second rule catches re-crops of one photo whose hashes drift 7-10 bits;
    pixel correlation could not separate them from the same sign in another photo (both are leakage)."""
    return (d <= PHASH_MATCH) | ((d <= SAME_WORD_MATCH) & same_label)


def rgb_phash(rgb: np.ndarray) -> int:
    """pHash of an RGB image, on the same gray conversion as the IIIT audit (audit/quality.csv)."""
    return phash(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY))


def iiit_test_index(raw: Path = DEFAULT_RAW) -> tuple[np.ndarray, list[str]]:
    """pHashes and lower-case words of the IIIT test images, hashed the way a replay crop is: on the
    content `fit_pad` fits into 32x128. The audit's pHashes are of the original images and drift from
    these by 1.9 bits on average, 14 at p99, so mixing the two would miss copies."""
    from ocr_engine import decode
    from ocr_engine.preprocess import fit_pad
    from training.pack import SIZE

    with open(OUT / "labels.jsonl", encoding="utf-8") as f:
        test = [r for r in map(json.loads, f) if r["split"] == "test"]
    ph = []
    for r in test:
        fitted, fit = fit_pad(
            decode((raw / IMG_SUBDIR / r["name"]).read_bytes()), SIZE, symmetric=False
        )
        ph.append(rgb_phash(fitted[: fit.content_h, : fit.content_w]))
    return np.array(ph, np.uint64), [r["chars"].lower() for r in test]


def looks_like_test(
    ph: np.ndarray, words: list[str], test_ph: np.ndarray, test_words: list[str]
) -> np.ndarray:
    """Per row: does it look like any IIIT test image (the one look-alike rule, words lower-cased)?"""
    code: dict[str, int] = {}
    a = np.array([code.setdefault(w.lower(), len(code)) for w in words], np.int64)
    b = np.array([code.setdefault(w, len(code)) for w in test_words], np.int64)
    out = np.zeros(len(ph), bool)
    for i in range(0, len(ph), 4096):  # 4096 x 3000 int16 distances at a time
        d = hamming_matrix(ph[i : i + 4096], test_ph)
        out[i : i + 4096] = lookalike(d, a[i : i + 4096, None] == b[None, :]).any(1)
    return out


def leakage_and_views(rows: list[dict], labels: list[dict]) -> tuple[dict, dict, list[dict]]:
    lab = {x["name"]: x for x in labels}
    tr = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    htr = np.array([r["phash"] for r in tr], dtype=np.uint64)
    hte = np.array([r["phash"] for r in te], dtype=np.uint64)
    d = hamming_matrix(hte, htr)
    wtr = np.array([lab[r["name"]]["chars"].lower() for r in tr])
    wte = np.array([lab[r["name"]]["chars"].lower() for r in te])
    same = wte[:, None] == wtr[None, :]
    pairs = [
        {
            "test": te[i]["name"],
            "train": tr[j]["name"],
            "hamming": int(d[i, j]),
            "same_label": bool(same[i, j]),
        }
        for i, j in zip(*np.nonzero(d <= 10), strict=True)
    ]
    train_scenes = {scene_of(r["name"]) for r in tr}
    train_words = set(wtr.tolist())
    near_copy = (d <= PHASH_MATCH).any(1)
    look = lookalike(d, same).any(1)
    t1 = [r["name"] for r, nc in zip(te, near_copy, strict=True) if not nc]
    t2 = [
        r["name"]
        for r, nc, lk in zip(te, near_copy, look, strict=True)
        if not nc and not lk and scene_of(r["name"]) not in train_scenes
    ]
    t3 = [n for n in t2 if lab[n]["chars"].lower() not in train_words]
    views = {"T0": [r["name"] for r in te], "T1": t1, "T2": t2, "T3": t3}
    test_scenes = {scene_of(r["name"]) for r in te}
    report = {
        "train_test_pairs_by_threshold": {str(k): int((d <= k).sum()) for k in (0, 2, 4, 6, 8, 10)},
        "train_test_pairs_same_label_le6": int(((d <= PHASH_MATCH) & same).sum()),
        "test_images_near_copy_le6": int(near_copy.sum()),
        "test_images_same_word_le10": int(((d <= SAME_WORD_MATCH) & same).any(1).sum()),
        "shared_scene_ids": len(train_scenes & test_scenes),
        "view_sizes": {k: len(v) for k, v in views.items()},
    }
    return report, views, pairs


# ---------- stage f: split ----------
def parity_pvalues(y_tr: list, y_va: list) -> float:
    """Chi-square p-value on a 2xK table after merging bins with expected count < 5."""
    from scipy.stats import chi2_contingency

    cats = sorted(set(y_tr) | set(y_va))
    tab = np.array([[y_tr.count(c) for c in cats], [y_va.count(c) for c in cats]], dtype=float)
    while tab.shape[1] > 1:
        exp = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum()
        k = int(exp.min(0).argmin())
        if exp[:, k].min() >= 5:
            break
        j = k - 1 if k == tab.shape[1] - 1 else k + 1  # merge into a neighbour
        tab[:, j] += tab[:, k]
        tab = np.delete(tab, k, axis=1)
    return 1.0 if tab.shape[1] < 2 else float(chi2_contingency(tab)[1])


def make_split(rows: list[dict], labels: list[dict], seed: int, max_tries: int = 10) -> dict:
    from scipy.stats import ks_2samp
    from sklearn.model_selection import StratifiedGroupKFold

    lab = {x["name"]: x["chars"] for x in labels}
    tr = [r for r in rows if r["split"] == "train"]
    h = np.array([r["phash"] for r in tr], dtype=np.uint64)
    d = hamming_matrix(h, h)
    words = np.array([lab[r["name"]].lower() for r in tr])
    pairs = np.argwhere(np.triu(lookalike(d, words[:, None] == words[None, :]), k=1))
    scenes = np.array([scene_of(r["name"]) for r in tr])
    # group = connected component over "same scene" OR "look-alike"
    by_scene: dict[int, list[int]] = {}
    for i, s in enumerate(scenes):
        by_scene.setdefault(int(s), []).append(i)
    scene_pairs = [(v[k], v[k + 1]) for v in by_scene.values() for k in range(len(v) - 1)]
    groups = union_find_groups(len(tr), np.array(pairs.tolist() + scene_pairs).reshape(-1, 2))
    y = np.array([len_bucket(r["len"]) for r in tr])
    feats = {
        "len": [len_bucket(r["len"]) for r in tr],
        "case": [r["case"] for r in tr],
        "polarity": [r["light_on_dark"] for r in tr],
        "aspect": [aspect_bucket(r["aspect"]) for r in tr],
    }
    attempts = []
    for k in range(max_tries):
        s = seed + k
        _, va_idx = next(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(tr, y, groups))
        va = set(va_idx.tolist())
        tr_idx = [i for i in range(len(tr)) if i not in va]
        pv, gap = {}, {}
        for f, vals in feats.items():
            a, b = [vals[i] for i in tr_idx], [vals[i] for i in va_idx]
            pv[f] = parity_pvalues(a, b)
            cats = set(vals)
            gap[f] = max(abs(a.count(c) / len(a) - b.count(c) / len(b)) for c in cats) * 100
        ok = min(pv.values()) >= 0.01 and max(gap.values()) <= 5.0
        ks = ks_2samp(
            np.log([tr[i]["aspect"] for i in tr_idx]), np.log([tr[i]["aspect"] for i in va_idx])
        )
        attempts.append(
            {
                "seed": s,
                "n_val": len(va_idx),
                "p": pv,
                "max_gap_pt": gap,
                "ks_log_aspect_p": float(ks.pvalue),
                "ok": ok,
            }
        )
        if ok:
            break
    best = next((a for a in attempts if a["ok"]), None)
    if (
        best is None
    ):  # no seed passed: smallest worst gap among those whose p-values pass, else best p
        passing_p = [a for a in attempts if min(a["p"].values()) >= 0.01]
        best = (
            min(passing_p, key=lambda a: max(a["max_gap_pt"].values()))
            if passing_p
            else max(attempts, key=lambda a: min(a["p"].values()))
        )
        print(
            f"WARNING: no seed passed split parity in {max_tries} tries; using seed {best['seed']}"
        )
    _, va_idx = next(
        StratifiedGroupKFold(5, shuffle=True, random_state=best["seed"]).split(tr, y, groups)
    )
    val = sorted(tr[i]["name"] for i in va_idx)
    vocab = set("".join(lab[r["name"]] for r in tr))
    val_chars = set("".join(lab[n] for n in val))
    return {
        "seed": best["seed"],
        "attempts": attempts,
        "val": val,
        "train": sorted(r["name"] for r in tr if r["name"] not in set(val)),
        "val_missing_chars": "".join(sorted(vocab - val_chars)),
        "group_of": {tr[i]["name"]: int(groups[i]) for i in range(len(tr))},
    }


def shuffled_lexicons(labels: list[dict], seed: int) -> dict:
    """GT sits at index 0 in every raw lexicon (verified); dedupe, then shuffle with a fixed seed."""
    rng = random.Random(seed)
    out = {}
    for lb in labels:
        small = list(dict.fromkeys(lb["small_lexi"]))
        medium = list(dict.fromkeys(lb["medium_lexi"]))
        rng.shuffle(small)
        rng.shuffle(medium)
        out[lb["name"]] = {"small": small, "medium": medium}
    return out


# ---------- driver ----------
def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def input_fingerprint(raw: Path, manifest: list[dict]) -> str:
    h = hashlib.sha256()
    for m in manifest:
        h.update(m["sha256"].encode())
    for split in SPLITS:
        for f in (f"{split}data.csv", f"{split}CharBound.csv"):
            h.update(sha256((raw / f).read_bytes()).encode())
    return h.hexdigest()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--no-zip", action="store_true", help="skip the data.zip CRC cross-check (recorded)"
    )
    args = ap.parse_args(argv)
    raw = args.raw.resolve()

    manifest = ingest(raw, check_zip=not args.no_zip)
    labels = read_labels(raw)
    rows = analyse(raw, manifest, labels)
    leak, views, pairs = leakage_and_views(rows, labels)
    split = make_split(rows, labels, args.seed)
    fp = input_fingerprint(raw, manifest)
    flag_cols = ("monotonic", "bb_in_bounds", "charset_ok", "bb_count_ok", "gt_eq_upper")
    label_flags = [
        {
            "name": r["name"],
            "non_monotonic": not r["monotonic"],
            "ppc_z": round(r["ppc_z"], 2),
            "hard_fail": not all(r[c] for c in flag_cols[1:]),
        }
        for r in rows
        if not r["monotonic"] or abs(r["ppc_z"]) > 3.5 or not all(r[c] for c in flag_cols[1:])
    ]

    OUT.mkdir(exist_ok=True)
    AUDIT.mkdir(exist_ok=True)
    write_csv(OUT / "manifest.csv", manifest)
    with open(OUT / "labels.jsonl", "w", encoding="utf-8") as f:
        for lb in labels:
            f.write(
                json.dumps({k: lb[k] for k in ("name", "split", "gt", "chars", "charbb")}) + "\n"
            )
    write_csv(AUDIT / "quality.csv", [{**r, "phash": f"{r['phash']:016x}"} for r in rows])
    write_csv(
        AUDIT / "dupes.csv", pairs or [{"test": "", "train": "", "hamming": "", "same_label": ""}]
    )
    write_csv(
        AUDIT / "label_flags.csv",
        label_flags or [{"name": "", "non_monotonic": "", "ppc_z": "", "hard_fail": ""}],
    )
    (AUDIT / "leak_report.json").write_text(json.dumps(leak, indent=2))
    (OUT / "test_views.json").write_text(json.dumps(views))
    (OUT / "splits.json").write_text(json.dumps({**split, "input_sha256": fp}))
    (OUT / "lexicons.json").write_text(json.dumps(shuffled_lexicons(labels, args.seed)))
    (OUT / "meta.json").write_text(
        json.dumps(
            {
                "input_sha256": fp,
                "seed": args.seed,
                "raw": str(raw),
                "phash_match": PHASH_MATCH,
                "same_word_match": SAME_WORD_MATCH,
                "zip_checked": not args.no_zip,
            },
            indent=2,
        )
    )
    print(
        json.dumps(
            {
                "images": len(manifest),
                "leak": leak,
                "split_seed": split["seed"],
                "n_val": len(split["val"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
