"""Tilted and curved words: how the shipped model reads IIIT-5K test words by the angle and bend of
their letters.

The angle and bend come from the dataset's own letter boxes (testCharBound.csv): the line from the
first to the last letter centre gives the tilt; the letter centre farthest from that line, in
letter heights, gives the bend (>= 0.5 counts as curved). Words of 1-2 letters have no angle. The
reads are the shipped model's one-time test predictions, scored like the headline accuracy
(case-insensitive, letters and digits only). Nothing is run again: the inputs are the raw letter
boxes and the predictions file, neither of which ships (both hold IIIT-5K labels).

Rotation probe: the two "THE" photos in samples/ (both tilted 30 degrees or more) are turned about
their centre in 15-degree steps and read by the shipped engine, as the CLI reads them (every box,
its read and confidence, and the JSON's words at tau). It asks whether turning the crop first would
help, and whether the most confident angle can be trusted. The engine is unchanged.
    python results/experiments/scripts/tilt_slice.py -> results/experiments/tilt_slice.json"""

import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from ocr_engine import OCREngine, decode  # noqa: E402
from training.data import DEFAULT_RAW, ROOT  # noqa: E402
from training.ledger import engine_fingerprint  # noqa: E402

PROBE = ("2020_1", "2523_9")

# the shipped recognizer's test reads (its sha starts 2cf89289)
PREDS = ROOT / "results" / "eval" / "test_onnx_rec_2cf89289_preds.jsonl"
GROUPS = [  # (name, test) in table order; a word joins the first group whose test it passes
    ("1-2 letters, no angle", lambda n, tilt, bend: n < 3),
    (
        "curved: a letter at least half a letter-height off the line",
        lambda n, tilt, bend: bend >= 0.5,
    ),
    ("straight, tilt under 5 degrees", lambda n, tilt, bend: tilt < 5),
    ("straight, tilt 5-15 degrees", lambda n, tilt, bend: tilt < 15),
    ("straight, tilt 15-30 degrees", lambda n, tilt, bend: tilt < 30),
    ("straight, tilt 30 degrees or more", lambda n, tilt, bend: True),
]
HARD = {GROUPS[1][0], GROUPS[4][0], GROUPS[5][0]}


def norm(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", s.lower())


def shape(boxes: np.ndarray) -> tuple[float, float]:
    """Tilt in degrees (0-90, direction ignored) and bend in letter heights, from [x, y, w, h] rows."""
    c = boxes[:, :2] + boxes[:, 2:] / 2
    d = c[-1] - c[0]
    tilt = abs(np.degrees(np.arctan2(d[1], d[0])))
    tilt = min(tilt, 180 - tilt)
    normal = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-9)
    return tilt, float(np.abs((c - c[0]) @ normal).max() / np.median(boxes[:, 3]))


def turned(rgb: np.ndarray, angle: int) -> np.ndarray:
    """rgb turned counter-clockwise by angle degrees about its centre, on a canvas that keeps the
    corners; the edges are repeated into the new border."""
    h, w = rgb.shape[:2]
    d = int(np.ceil(np.hypot(h, w)))
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    m[:, 2] += (d - w) / 2, (d - h) / 2
    return cv2.warpAffine(rgb, m, (d, d), borderMode=cv2.BORDER_REPLICATE)


def probe(eng: OCREngine, name: str) -> list[dict]:
    rgb = decode((ROOT / "samples" / f"{name}.png").read_bytes())
    rows = []
    for angle in range(-90, 91, 15):
        img = turned(rgb, angle)
        view, f = eng._view(img)
        words = eng._words(view, eng.det.prob_map(view), f, img.shape[:2])
        rows.append(
            {
                "angle": angle,
                "reads": [[w.word, round(w.confidence, 3)] for w in words],
                "json": [w.word for w in eng._json(words)],
            }
        )
    return rows


def main() -> None:
    pred = {}
    for line in PREDS.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        pred[r["name"]] = r["pred"]
    right = {name: [] for name, _ in GROUPS}
    with open(DEFAULT_RAW / "testCharBound.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            boxes = np.array([float(v) for v in re.findall(r"-?\d+\.?\d*", r["charBB"])]).reshape(
                -1, 4
            )
            tilt, bend = shape(boxes) if len(boxes) >= 3 else (0.0, 0.0)
            name = next(g for g, test in GROUPS if test(len(boxes), tilt, bend))
            right[name].append(norm(pred[r["ImgName"]]) == norm(r["chars"]))
    every = [ok for g in right.values() for ok in g]
    hard = [ok for g in HARD for ok in right[g]]
    out = {
        "question": "How does the shipped model read tilted and curved words?",
        "engine_fingerprint": engine_fingerprint(),
        "predictions": PREDS.name,
        "scoring": "case-insensitive, letters and digits only (the headline accuracy)",
        "words": len(every),
        "accuracy": round(float(np.mean(every)), 4),
        "groups": [
            {"group": g, "words": len(right[g]), "accuracy": round(float(np.mean(right[g])), 4)}
            for g, _ in GROUPS
        ],
        "tilted_15_or_more_or_curved": {
            "words": len(hard),
            "errors": len(hard) - sum(hard),
            "all_errors": len(every) - sum(every),
            "accuracy_if_all_read_right": round(
                (sum(every) + len(hard) - sum(hard)) / len(every), 4
            ),
        },
        "rotation_probe": {"degrees": "counter-clockwise; 0 = as given", "tau": None, "images": {}},
    }
    eng = OCREngine.load()
    out["rotation_probe"]["tau"] = eng.config.tau
    for name in PROBE:
        out["rotation_probe"]["images"][name] = probe(eng, name)
    dest = ROOT / "results" / "experiments" / "tilt_slice.json"
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
