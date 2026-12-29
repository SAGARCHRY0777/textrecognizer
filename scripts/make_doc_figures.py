"""The two report figures, remade from what the package ships (no raw data needed).

    python scripts/make_doc_figures.py      # full environment (requirements.txt): matplotlib

docs/pipeline.png          one IIIT-5K test image through the shipped engine, step by step, with the
                           real intermediate images (samples/529_3.png, one of the 50 shipped examples)
docs/model_comparison.png  the 7 recognizers' test accuracy with 95% intervals, on all 3,000 test
                           images (T0) and on new photos of new words (T3), from
                           results/test_report_test.json
The pipeline figure calls the engine's internal steps (OCREngine._view, ._words, ._json,
._to_original, ._read, ._residual and engine._reading_order) to show what each one produces; it
checks that their result equals the public OCREngine.process().
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ocr_engine import OCREngine, decode  # noqa: E402
from ocr_engine.engine import _reading_order  # noqa: E402
from ocr_engine.preprocess import crop, resize_pad  # noqa: E402
from ocr_engine.redact import grow, inpaint_regions, stroke_mask  # noqa: E402
from scripts.make_examples import BLUE, INK, MODELS, MUTED, RULE, SANS, draw_text, wrap  # noqa: E402
from training.metrics import pct  # noqa: E402

PAGE = ROOT / "samples" / "529_3.png"
GREY, GRID, AXIS, PANEL = "#8C959F", "#E7E7E7", "#C2C2C2", "#F6F8FA"


def main() -> None:
    model_comparison().savefig(ROOT / "docs" / "model_comparison.png")
    pipeline().save(ROOT / "docs" / "pipeline.png")


# ---- Figure: model comparison ----------------------------------------------------------------------


def model_comparison() -> plt.Figure:
    """Dot and 95% interval per model; the shipped model in blue, the rest grey, values labelled."""
    font_manager.fontManager.addfont(str(SANS))
    plt.rcParams.update({"font.family": "Lato", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})  # fmt: skip
    report = json.loads((ROOT / "results" / "test_report_test.json").read_text(encoding="utf-8"))
    views = {"T0": "All 3,000 test images (T0)", "T3": "New photo and new word: 531 images (T3)"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), dpi=200, sharey=True)
    ys = np.array([6.6, 5.6, 4.6, 3, 2, 1, 0])  # a gap between the pretrained and fine-tuned models
    assert len(ys) == len(MODELS)
    for ax, (view, title) in zip(axes, views.items(), strict=True):
        acc = [report["models"][f"test_{run}"]["views"][view]["original"] for _, _, run in MODELS]
        assert acc[2]["n"] == {"T0": 3000, "T3": 531}[view], "the panel title states n"
        fracs = np.array([a["ci"]["acc"] for a in acc])  # point, lo, hi
        vals = fracs * 100
        ax.axvline(vals[0, 0], color="#B6C8F2", lw=1.2, zorder=1)  # the shipped model's accuracy
        for y, (p, lo, hi), frac, (col, _, _) in zip(ys, vals, fracs[:, 0], MODELS, strict=True):
            c = BLUE if col == "shipped" else GREY
            ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(p, y, "o", ms=8, color=c, mec="white", mew=1.5, zorder=3)
            ax.text(hi + 0.5, y, f"{pct(frac)}%", va="center", fontsize=10,
                    color=INK if col == "shipped" else MUTED)  # fmt: skip
        ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
        ax.set_xlim(np.floor(vals[:, 1].min()) - 1, np.ceil(vals[:, 2].max()) + 4)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.set_xlabel("Word accuracy, % (case and punctuation ignored)")
    axes[0].set_yticks(ys, [name for _, name, _ in MODELS])
    axes[0].get_yticklabels()[0].set_color(BLUE)
    fig.text(0.01, 0.015, "Line: 95% interval, resampling whole photos. Shipped model in blue; "
             "the vertical line marks its accuracy.", color=MUTED, fontsize=9.5)  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=3)
    return fig


# ---- Figure: the pipeline --------------------------------------------------------------------------


def steps() -> dict:
    """Run the shipped engine on the sample image, keeping what each step produces."""
    eng = OCREngine.load()
    cfg = eng.config
    rgb = decode(PAGE.read_bytes())
    img, f = eng._view(rgb)
    pm = eng.det.prob_map(img)
    ocr_boxes = eng._to_original(
        eng.det.boxes(pm, cfg.bin_thresh, cfg.box_thresh), f, rgb.shape[:2]
    )
    words = eng._words(img, pm, f, rgb.shape[:2])
    kept = eng._json(words)
    red_boxes = eng._to_original(
        eng.det.boxes(pm, cfg.redact_bin_thresh, cfg.redact_box_thresh), f, rgb.shape[:2]
    )
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for x0, y0, x1, y1 in (grow(b, h, w) for b in red_boxes):  # as redact.inpaint_regions builds it
        np.maximum(mask[y0:y1, x0:x1], stroke_mask(rgb[y0:y1, x0:x1]), out=mask[y0:y1, x0:x1])
    filled = inpaint_regions(rgb, red_boxes)
    assert not ((filled != rgb).any(-1) & (mask == 0)).any(), "the drawn mask differs from redact's"
    originals = {x.word.lower() for x in words if sum(ch.isalnum() for ch in x.word) >= 2}
    residual = eng._residual(filled, originals, pm.max_scale)
    again = eng._to_original(
        eng.det.boxes(eng.det.prob_map(eng._view(filled)[0], pm.max_scale),
                      cfg.redact_bin_thresh, cfg.redact_box_thresh), f, rgb.shape[:2],
    )  # fmt: skip
    json_words, out = eng.process(rgb)
    assert [x.word for x in json_words] == [x.word for x in kept], "steps differ from process()"
    assert len(residual) == 0 and np.array_equal(out, filled), "the page needed a second pass"
    fit = pm.fit
    prob = pm.prob[fit.top : fit.top + fit.content_h, fit.left : fit.left + fit.content_w]
    boxes = eng.det.boxes(pm, cfg.bin_thresh, cfg.box_thresh)
    boxes = boxes[_reading_order(boxes)][:, :4]  # as OCREngine._words orders and reads them
    crops = [(text, resize_pad(crop(img, *b, cfg.crop_pad)), conf)  # the recognizer's 32x128 input
             for b, (text, conf) in zip(boxes, eng._read(img, boxes), strict=True)]  # fmt: skip
    return {"rgb": rgb, "prob": prob, "ocr_boxes": ocr_boxes, "words": words, "kept": kept,
            "mask": mask, "red_boxes": red_boxes, "filled": filled, "again": again,
            "crops": crops, "tau": cfg.tau}  # fmt: skip


def thumb(rgb: np.ndarray, size: tuple[int, int]) -> Image.Image:
    return Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS)


def boxed(im: Image.Image, boxes, s: float, colour=BLUE, width=3) -> Image.Image:
    d = ImageDraw.Draw(im)
    for x0, y0, x1, y1 in boxes:
        d.rectangle([x0 * s, y0 * s, x1 * s - 1, y1 * s - 1], outline=colour, width=width)
    return im


def pipeline() -> Image.Image:
    """Eight panels in two rows: reading (1-4), then text removal (5-8)."""
    st = steps()
    rgb = st["rgb"]
    P, gap, pad = 430, 66, 40
    ih = round(P * rgb.shape[0] / rgb.shape[1])
    s = P / rgb.shape[1]
    size = (P, ih)
    n_crops = min(3, len(st["crops"]))
    PH = max(
        ih, 30 + 90 * n_crops, 60 + 31 * (2 + 3 * min(2, len(st["kept"])))
    )  # room for crops, JSON

    def framed(im: Image.Image) -> Image.Image:  # the image, centred in a panel PH high
        out = Image.new("RGB", (P, PH), "white")
        out.paste(im, (0, (PH - ih) // 2))
        return out

    # 2: the detector's probability map as a blue wash, and the boxes it gives
    prob = np.asarray(Image.fromarray((st["prob"] * 255).astype(np.uint8)).resize(size)) / 255
    page = np.asarray(thumb(rgb, size)).astype(float)
    wash = page * (1 - 0.55 * prob[..., None]) + np.array([31, 79, 209]) * 0.55 * prob[..., None]
    detected = boxed(Image.fromarray(wash.astype(np.uint8)), st["ocr_boxes"], s, width=2)

    # 3: three of the recognizer's inputs, with what it read
    read = Image.new("RGB", (P, PH), PANEL)
    d = ImageDraw.Draw(read)
    for i, (word, pixels, conf) in enumerate(st["crops"][:n_crops]):  # in reading order
        y = 22 + i * 90
        read.paste(Image.fromarray(pixels).resize((224, 56), Image.Resampling.NEAREST), (16, y))
        draw_text(d, (256, y + 0), word, 25 if len(word) <= 8 else 21, mono=True)
        draw_text(
            d, (256, y + 30), f"{math.floor(conf * 1000) / 1000:.3f}", 22, mono=True, fill=MUTED
        )

    # 4: the JSON, as the CLI writes it
    js = Image.new("RGB", (P, PH), PANEL)
    d = ImageDraw.Draw(js)
    lines = ["["]
    for i, x in enumerate(st["kept"][:2]):
        t, left, b, r = x.bounding_box
        comma = "," if i + 1 < len(st["kept"]) else ""
        lines += [
            f' {{"word": "{x.word}",',
            '  "bounding_box":',
            f"    [{t}, {left}, {b}, {r}]}}{comma}",
        ]
    if len(st["kept"]) > 2:
        lines += [f"  … {len(st['kept']) - 2} more words"]
    lines += ["]"]
    for i, line in enumerate(lines):
        draw_text(d, (18, 16 + i * 31), line, 21, mono=True)

    # 5: the mask, as a stencil over the faded page
    faded = (np.asarray(thumb(rgb, size)).astype(float) * 0.25 + 255 * 0.75).astype(np.uint8)
    m = np.asarray(Image.fromarray(st["mask"]).resize(size)) > 127
    faded[m] = (31, 35, 40)
    stencil = Image.fromarray(faded)
    low = [
        f'"{w}" at {math.floor(c * 1000) / 1000:.3f}' for w, _, c in st["crops"] if c < st["tau"]
    ]

    n_json, n_read = len(st["kept"]), len(st["words"])
    panels = [
        [("1", "Input PNG", framed(thumb(rgb, size)),
          "The image as given. Its size is checked from the file header before it is decoded.",
          "image_io.py"),
         ("2", "Find the words", framed(detected),
          "DBNet scores each pixel for being inside a word (blue); each region becomes a box.",
          "detector.py"),
         ("3", "Read each box", read,
          "Each box is cut out and fitted to 32×128 (black: padding). The CRNN reads it and "
          "gives a confidence." + (f" Another box reads as {low[0]}." if low else ""),
          "recognizer.py"),
         ("4", "Write the JSON", js,
          f"A word is kept when its confidence is at least τ = {st['tau']}; "
          + (f"all {n_read} words here pass." if n_json == n_read
             else f"{n_json} of the {n_read} words here {'passes' if n_json == 1 else 'pass'}."),
          "engine.py, cli.py")],
        [("5", "Mask the text", framed(stencil),
          "The same detector output at lower thresholds, so it covers more. Each box is grown by "
          "20% of its height; inside it, only the strokes are masked.",
          "redact.py"),
         ("6", "Inpaint", framed(thumb(st["filled"], size)),
          "Navier–Stokes inpainting fills every masked pixel from the pixels around it. All boxes "
          "are masked before any is filled.",
          "redact.py"),
         ("7", "Check", framed(boxed(thumb(st["filled"], size), st["again"], s, GREY, 2)),
          ("Find and read again: no word region is left. " if len(st["again"]) == 0
           else "Find and read again: 1 region is found, and it does not read as text. "
           if len(st["again"]) == 1
           else f"Find and read again: {len(st['again'])} regions, none reads as text. ")
          + "A region that still reads is inpainted again as a whole box, twice at most, then "
          "painted with the colour around it.",
          "engine.py"),
         ("8", "Output PNG", framed(thumb(st["filled"], size)),
          "<name>_redacted.png: same size, 3 channels. Pixels outside the grown boxes are "
          "unchanged.",
          "image_io.py, cli.py")],
    ]  # fmt: skip
    rows = [("Reading the image: OCREngine.run()", panels[0]),
            ("Removing the text: OCREngine.redact(), reusing the detector output of step 2", panels[1])]  # fmt: skip
    width = 2 * pad + 4 * P + 3 * gap
    canvas = Image.new("RGB", (width, 3000), "white")
    d = ImageDraw.Draw(canvas)
    y = pad
    for heading, row in rows:
        draw_text(d, (pad, y), heading, 31)
        y += 58
        bottom = y
        for k, (num, title, im, caption, where) in enumerate(row):
            x = pad + k * (P + gap)
            draw_text(d, (x, y), f"{num}   {title}", 27)
            d.rectangle([x - 1, y + 43, x + P, y + 44 + PH], outline=RULE, width=1)
            canvas.paste(im, (x, y + 44))
            cy = y + 44 + PH + 14
            for line in wrap(caption, P, 22, False):
                draw_text(d, (x, cy), line, 22, fill=INK)
                cy += 30
            draw_text(d, (x, cy + 4), where, 20, mono=True, fill=MUTED)
            bottom = max(bottom, cy + 36)
            if k < 3:  # arrow to the next panel
                ax, ay = x + P + 14, y + 44 + PH // 2
                d.line([(ax, ay), (ax + gap - 28, ay)], fill=MUTED, width=3)
                d.polygon([(ax + gap - 24, ay), (ax + gap - 36, ay - 8), (ax + gap - 36, ay + 8)],
                          fill=MUTED)  # fmt: skip
        y = bottom + 44
    return canvas.crop((0, 0, width, y - 44 + pad))


if __name__ == "__main__":
    main()
