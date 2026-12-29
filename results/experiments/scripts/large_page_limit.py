"""Small print on large pages: how much of it survives text removal with the shipped engine.

Pages up to 2:1 are read whole on the 1024 px detector canvas, so an A4 scan at 300 dpi
(3508x2480) is seen at 0.29x. This draws seeded random words (Hershey simplex, black on white) at
fixed cap heights over a whole page, runs OCREngine.process, and counts per word the share of its
ink pixels (< 128) still dark (< 128) afterwards. A word "survives" if it keeps > 50% of its ink.
Two layouts: "normal" (stroke ~cap/10, line pitch 2x cap, word gap = cap) and "dense" (1 px strokes,
line pitch 1.35x cap, word gap cap/2), the harder case for the detector. Control: the dense 8 and
12 px A4 pages processed as two halves (each read at 0.41x). Engine as shipped.
    python results/experiments/scripts/large_page_limit.py -> results/experiments/large_page_limit.json"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from ocr_engine import OCREngine  # noqa: E402
from training.data import ROOT  # noqa: E402
from training.ledger import engine_fingerprint  # noqa: E402

FONT, CHARS = (
    cv2.FONT_HERSHEY_SIMPLEX,
    "abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ0123456789",
)
A4, TYPICAL = ("A4 300 dpi", 3508, 2480), ("2200x1700 (typical page size)", 2200, 1700)
PAGES = [(*A4, h, lay) for lay in ("normal", "dense") for h in (8, 10, 12, 14, 16, 19, 24)]
PAGES += [(*TYPICAL, h, lay) for lay in ("normal", "dense") for h in (8, 12)]


def _ink_height(scale: float, thick: int) -> int:
    """Rendered height in px of a capital H (dark pixels < 128): the cap height used below."""
    img = np.full((400, 400), 255, np.uint8)
    cv2.putText(img, "H", (50, 300), FONT, scale, 0, thick, cv2.LINE_AA)
    rows = np.where((img < 128).any(axis=1))[0]
    return int(rows.max() - rows.min() + 1)


def page(
    H: int, W: int, cap: int, seed: int, dense: bool
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """White page filled with random words of cap height `cap` px; returns it and the word rects."""
    rng = np.random.default_rng(seed)
    thick = 1 if dense else max(1, round(cap / 10))
    pitch, gap = (round(1.35 * cap) + 2, max(cap // 2, 3)) if dense else (2 * cap + 4, max(cap, 6))
    scale = min((abs(_ink_height(s / 1000, thick) - cap), s / 1000) for s in range(100, 2000, 5))[1]
    img = np.full((H, W, 3), 255, np.uint8)
    rects, y, margin = [], int(1.5 * cap) + 60, 60
    while y + cap < H - margin:
        x = margin
        while True:
            word = "".join(rng.choice(list(CHARS), int(rng.integers(3, 10))))
            (w, h), base = cv2.getTextSize(word, FONT, scale, thick)
            if x + w > W - margin:
                break
            cv2.putText(img, word, (x, y), FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)
            rects.append((y - h - 1, x - 1, y + base + 1, x + w + 1))
            x += w + gap
        y += pitch
    return img, rects


def survival(before: np.ndarray, after: np.ndarray, rects: list) -> dict:
    kept = []
    for t, left, b, r in rects:
        ink = before[t:b, left:r].min(axis=2) < 128
        if ink.any():
            kept.append(float((after[t:b, left:r].min(axis=2)[ink] < 128).mean()))
    kept = np.array(kept)
    return {"words": len(kept), "survive_gt50": int((kept > 0.5).sum()),
            "survive_gt20": int((kept > 0.2).sum()), "ink_left": round(float(kept.mean()), 4)}  # fmt: skip


def main() -> None:
    eng = OCREngine.load()
    out = {"engine_fingerprint": engine_fingerprint(), "rule": "word survives if > 50% of its ink pixels stay dark",
           "font": "Hershey simplex, anti-aliased, black on white; cap height in px", "pages": []}  # fmt: skip
    for i, (name, H, W, cap, layout) in enumerate(PAGES):
        img, rects = page(H, W, cap, seed=i, dense=layout == "dense")
        t0 = time.perf_counter()
        _, red = eng.process(img)
        row = {"page": name, "layout": layout, "size": [H, W], "cap_px": cap, "canvas_scale": round(1024 / max(H, W), 3),
               "cap_on_canvas_px": round(cap * 1024 / max(H, W), 1), **survival(img, red, rects),
               "seconds": round(time.perf_counter() - t0, 1)}  # fmt: skip
        out["pages"].append(row)
        print(row, flush=True)
        if name == A4[0] and layout == "dense" and cap in (8, 12):  # control: two halves
            half = H // 2
            red2 = np.concatenate([eng.process(img[:half])[1], eng.process(img[half:])[1]])
            key = f"halves_dense_{cap}px"
            out[key] = {"canvas_scale": round(1024 / W, 3), **survival(img, red2, rects)}
            print(key, out[key], flush=True)
    (ROOT / "results" / "experiments" / "large_page_limit.json").write_text(
        json.dumps(out, indent=1)
    )


if __name__ == "__main__":
    main()
