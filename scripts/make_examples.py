"""The examples in samples/: 50 IIIT-5K test images picked at random (seed 0), the shipped CLI's
outputs for them, the answer drawn on each photo, every model's read of each, a gallery page, and
the README figure.

    python scripts/make_examples.py      # full environment (requirements.txt): Pillow, rapidfuzz

Writes
  samples/<name>.png                    copies of the test images
  samples/outputs/<name>_text.json      the CLI's two outputs, run as a reviewer would run it
  samples/outputs/<name>_redacted.png   (the second one is the image with its text removed)
  samples/outputs/<name>_answer.png     the photo with the JSON's boxes and words, and why when empty
  samples/answers.csv                   label, the 7 models' reads, the CLI's reads with confidence,
                                        the words its JSON keeps
  samples/README.md                     the gallery: scores, then all 50 with every model's read
  docs/before_after.png                 the README figure: the first 8 examples
Needs the raw IIIT-5K data in ../data and the predictions of the 7 one-time test runs
(results/eval/test_*_preds.jsonl, written by training.evaluate; not shipped: they hold IIIT labels).
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import subprocess
import sys
from decimal import ROUND_DOWN, Decimal
from functools import cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ocr_engine import EngineConfig, OCREngine, decode  # noqa: E402
from training.metrics import adapt, pct  # noqa: E402  (case-insensitive scoring, as in docs/RESULTS.md)

RAW = ROOT.parent / "data"
SAMPLES, OUT = ROOT / "samples", ROOT / "samples" / "outputs"
N, SEED, TAU = 50, 0, EngineConfig().tau
# (column, name, test run): the 7 models scored once each on the test split (results/test_runs.log)
MODELS = (
    ("shipped", "mobilenet, pretrained (shipped)", "onnx_rec_2cf89289"),
    ("vgg16", "vgg16, pretrained", "onnx_rec_d564ac30"),
    ("parseq", "PARSeq, pretrained", "doctr_parseq_77771ef9"),
    ("ft_mobilenet_s0", "mobilenet, fine-tuned, seed 0", "onnx_rec_40295b8b"),
    ("ft_mobilenet_s1", "mobilenet, fine-tuned, seed 1", "onnx_rec_2ab0cd11"),
    ("ft_mobilenet_s2", "mobilenet, fine-tuned, seed 2", "onnx_rec_18812f4a"),
    ("ft_vgg16", "vgg16, fine-tuned", "onnx_rec_64fed2f8"),
)
FIGURE_MODELS = {"shipped": "Shipped (mobilenet)", "vgg16": "vgg16", "parseq": "PARSeq"}
FONTS = ROOT / "training" / "fonts"  # OFL fonts, bundled for the synthetic training words
SANS, MONO = FONTS / "lato" / "Lato-Regular.ttf", FONTS / "ibmplexmono" / "IBMPlexMono-Regular.ttf"
INK, MUTED, RULE, BLUE = "#1F2328", "#59636E", "#D0D7DE", "#1F4FD1"
GOOD, BAD = "#1A7F37", "#B42318"  # always next to the words "right" / "wrong", never colour alone


def main() -> None:
    labels = test_labels()
    names = pick(labels)
    reads = model_reads()
    images = run_cli(names)
    rows = make_rows(names, labels, reads, images)
    write_csv(rows)
    for r in rows:
        answer_image(r).save(OUT / f"{Path(r['image']).stem}_answer.png")
    figure(rows[:8]).save(ROOT / "docs" / "before_after.png")
    gallery(rows)
    right = sum(r["correct_shipped"] == "yes" for r in rows)
    empty = [r for r in rows if not r["cli_json_words"]]
    none = sum(not r["cli_reads"] for r in empty)
    print(f"{N} test images: recognizer right on {right}; CLI JSON empty on {len(empty)} "
          f"({len(empty) - none} read below tau, {none} with no word detected)")  # fmt: skip


# ---- the data ------------------------------------------------------------------------------------


def test_labels() -> dict[str, str]:
    """{IIIT name, e.g. test/1002_1.png: label} for the 3,000 test images."""
    with (RAW / "testdata.csv").open(encoding="utf-8") as f:
        return {r["ImgName"]: r["GroundTruth"] for r in csv.DictReader(f)}


def pick(labels: dict[str, str]) -> list[str]:
    return sorted(random.Random(SEED).sample(sorted(labels), N))


def model_reads() -> dict[str, dict[str, str]]:
    """{column: {IIIT name: read}} from the one test run of each model. Each run must be finished
    in results/test_runs.log, and the first must be the recognizer that ships."""
    shipped = hashlib.sha256((ROOT / "src/ocr_engine/models/rec.onnx").read_bytes()).hexdigest()
    assert MODELS[0][2].endswith(shipped[:8]), "the first model must be the shipped recognizer"
    log = (ROOT / "results" / "test_runs.log").read_text(encoding="utf-8").splitlines()
    done = {f[0][:8] for f in (line.split("\t") for line in log) if len(f) > 2 and f[2] == "done"}
    reads = {}
    for col, _, run in MODELS:
        assert run[-8:] in done, f"{run}: no finished test run in results/test_runs.log"
        path = ROOT / "results" / "eval" / f"test_{run}_preds.jsonl"
        with path.open(encoding="utf-8") as f:
            reads[col] = {r["name"]: r["pred"] for r in map(json.loads, f)}
    return reads


def run_cli(names: list[str]) -> list[Path]:
    """Copy the test images to samples/ and run the shipped CLI on them, as a reviewer would."""
    for p in [*SAMPLES.glob("*.png"), *OUT.glob("*")]:
        p.unlink()
    OUT.mkdir(exist_ok=True)
    for name in names:
        shutil.copy(RAW / "IIIT5K-Word_V3.0" / "IIIT5K" / name, SAMPLES / Path(name).name)
    images = [SAMPLES / Path(n).name for n in names]
    subprocess.run(
        [sys.executable, "-m", "textrecognizer", *map(str, images), "--out-dir", str(OUT)],
        check=True,
    )
    return images


def right(read: str, label: str) -> bool:
    return adapt(read, False) == adapt(label, False)


def conf(c: float) -> str:
    """Rounded down, like the tau cut: 0.8996 prints 0.899, never a 0.900 that was left out."""
    return str(Decimal(str(float(c))).quantize(Decimal("0.001"), ROUND_DOWN))


def make_rows(names, labels, reads, images) -> list[dict]:
    """One row per example. The CLI's JSON must equal the engine's reads at or above tau."""
    every = OCREngine.load(None, EngineConfig(tau=0.0))  # the CLI's reads before the tau cut
    rows = []
    for name, img in zip(names, images, strict=True):
        before = every.run(decode(img.read_bytes()))
        words = json.loads((OUT / f"{img.stem}_text.json").read_text(encoding="utf-8"))
        assert [w["word"] for w in words] == [w.word for w in before if w.confidence >= TAU], (
            f"{img.name}: CLI JSON differs from the engine's reads"
        )
        label = labels[name]
        row = {"image": img.name, "label": label, "read_shipped": reads["shipped"][name],
               "correct_shipped": "yes" if right(reads["shipped"][name], label) else "no"}  # fmt: skip
        row |= {f"read_{col}": reads[col][name] for col, _, _ in MODELS[1:]}
        row["cli_reads"] = " ".join(f"{w.word} ({conf(w.confidence)})" for w in before)
        row["cli_json_words"] = " ".join(w["word"] for w in words)
        row["_reads"] = [(w.word, w.confidence) for w in before]  # not written to the CSV
        row["_boxes"] = [w["bounding_box"] for w in words]
        rows.append(row)
    return rows


def write_csv(rows: list[dict]) -> None:
    fields = [k for k in rows[0] if not k.startswith("_")]
    with (SAMPLES / "answers.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ---- drawing (all sizes in pixels of the written PNG) ---------------------------------------------


@cache
def font(mono: bool, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(MONO if mono else SANS), size)


def draw_text(d: ImageDraw.ImageDraw, xy, s: str, size=26, mono=False, fill=INK) -> int:
    """Draw s with its top-left at xy; return its width."""
    d.text(xy, s, font=font(mono, size), fill=fill)
    return round(font(mono, size).getlength(s))


def wrap(s: str, width: int, size: int, mono: bool) -> list[str]:
    lines = [""]
    for word in s.split(" "):
        line = f"{lines[-1]} {word}".strip()
        if lines[-1] and font(mono, size).getlength(line) > width:
            lines.append(word)
        else:
            lines[-1] = line
    return lines


def photo(
    r: dict, max_h: int, max_w: int, boxes: bool = True, removed: bool = False
) -> Image.Image:
    """The test image (or the CLI's image with its text removed), scaled, with a blue box for each
    word its JSON keeps."""
    path = OUT / f"{Path(r['image']).stem}_redacted.png" if removed else SAMPLES / r["image"]
    img = Image.open(path).convert("RGB")
    s = min(max_h / img.height, max_w / img.width)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(img)
    for t, left, b, right_ in r["_boxes"] if boxes else []:
        d.rectangle([left * s, t * s, right_ * s - 1, b * s - 1], outline=BLUE, width=3)
    return img


def reads_text(reads: list[tuple[str, float]]) -> str:
    # a no-break space keeps each read on one line with its confidence when wrap() breaks the line
    return ", ".join(f"{w}\u00a0({conf(c)})" for w, c in reads)


def answer_image(r: dict) -> Image.Image:
    """The test photo with the CLI's answer: a blue box per word its JSON keeps, the words with their
    confidence, why the JSON is empty when it is, then IIIT's label and the scored read."""
    pad, key_w, val_w = 32, 300, 520
    pic = photo(r, 200, key_w + val_w)
    kept = [(w, c) for w, c in r["_reads"] if c >= TAU]
    low = [(w, c) for w, c in r["_reads"] if c < TAU]
    # (key, value, verdict): the value in the mono font, which has no Greek letters
    lines = [("Words in the JSON", reads_text(kept) if kept else "none", None)]
    if not r["_reads"]:
        lines.append(("Why none", "the detector found no word in this image", None))
    elif not kept:
        lines.append(
            ("Why none", f"every read has confidence below {TAU}: {reads_text(low)}", None)
        )
    elif low:
        lines.append((f"Below τ = {TAU}, left out", reads_text(low), None))
    lines += [("IIIT-5K label", r["label"], None),
              ("Recognizer, whole image", r["read_shipped"] or "(nothing)", r["correct_shipped"] == "yes")]  # fmt: skip
    canvas = Image.new("RGB", (2 * pad + key_w + val_w, 1200), "white")
    d = ImageDraw.Draw(canvas)
    draw_text(d, (pad, pad - 4), f"{r['image']}   IIIT-5K test image, and the CLI's answer",
              24, fill=MUTED)  # fmt: skip
    y = pad + 40
    canvas.paste(pic, (pad, y))
    y += pic.height + 24
    for key, value, verdict in lines:
        draw_text(d, (pad, y + 3), key, 24, fill=MUTED)
        for part in wrap(value, val_w, 26, True):
            w = draw_text(d, (pad + key_w, y), part, 26, mono=True)
            y += 38
        if verdict is not None:
            draw_text(d, (pad + key_w + w + 24, y - 35), "right" if verdict else "wrong", 24,
                      fill=GOOD if verdict else BAD)  # fmt: skip
        y += 6
    return canvas.crop((0, 0, canvas.width, y + pad - 6))


def figure(rows: list[dict]) -> Image.Image:
    """The README figure. Per example: the photo with the CLI's answer, the same image with its text
    removed, and IIIT's label next to three models' reads of the whole image."""
    pad, gap = 40, 44
    c1, c2, c3 = 600, 400, 600  # column widths
    x2, x3 = pad + c1 + gap, pad + c1 + gap + c2 + gap
    width = x3 + c3 + pad
    canvas = Image.new("RGB", (width, 4000), "white")
    d = ImageDraw.Draw(canvas)
    heads = [(pad, "Test image and the CLI's answer", "blue box: a word the JSON keeps"),
             (x2, "Text removed", "the CLI's second output, _redacted.png"),
             (x3, "Label and each model's read", "of the whole image; case and punctuation ignored")]  # fmt: skip
    for x, title, sub in heads:
        draw_text(d, (x, pad), title, 30)
        draw_text(d, (x, pad + 42), sub, 23, fill=MUTED)
    y = pad + 92
    for r in rows:
        d.line([(pad, y), (width - pad, y)], fill=RULE, width=2)
        y += 22
        pic, gone = photo(r, 120, c1), photo(r, 80, c2, boxes=False, removed=True)
        canvas.paste(pic, (pad, y))
        json_words = r["cli_json_words"] or "(empty)"
        draw_text(d, (pad, y + pic.height + 10), f"JSON: {json_words}", 25, mono=True)
        canvas.paste(gone, (x2, y))
        draw_text(d, (x3, y), "Label", 24, fill=MUTED)
        draw_text(d, (x3 + 250, y - 2), r["label"], 26, mono=True)
        for i, (col, name) in enumerate(FIGURE_MODELS.items(), 1):
            read = r[f"read_{col}"]
            ok = right(read, r["label"])
            draw_text(d, (x3, y + 40 * i), name, 24, fill=MUTED)
            w = draw_text(d, (x3 + 250, y + 40 * i - 2), read or "(nothing)", 26, mono=True)
            draw_text(d, (x3 + 250 + max(w, 200) + 16, y + 40 * i), "right" if ok else "wrong",
                      24, fill=GOOD if ok else BAD)  # fmt: skip
        y += max(pic.height + 50, gone.height, 40 * len(FIGURE_MODELS) + 36) + 18
    return canvas.crop((0, 0, width, y + pad - 18))


# ---- the gallery -----------------------------------------------------------------------------------


def code(s: str) -> str:
    """Inline code inside a table cell: a pipe would start a new column, a backtick end the code."""
    s = s.replace("|", "\\|")
    return f"`` {s} ``" if "`" in s else f"`{s}`"


def cell(read: str, label: str) -> str:
    mark = "✓" if right(read, label) else "✗"
    return f"{code(read)} {mark}" if read else f"*(nothing)* {mark}"


def gallery(rows: list[dict]) -> None:
    """samples/README.md: how to read it, each model's score here and on the whole test set, then
    the 50 rows."""
    report = json.loads((ROOT / "results" / "test_report_test.json").read_text(encoding="utf-8"))
    score = ["| Model | Right on these 50 | Accuracy on all 3,000 test images (95% CI) |",
             "|---|---:|---:|"]  # fmt: skip
    n_right = {col: sum(right(r[f"read_{col}"], r["label"]) for r in rows) for col, _, _ in MODELS}
    # the page says the shipped model is right most often on these 50, but not on all 3,000
    assert n_right["shipped"] > max(n for col, n in n_right.items() if col != "shipped"), n_right
    for col, name, run in MODELS:
        n = n_right[col]
        acc, lo, hi = report["models"][f"test_{run}"]["views"]["T0"]["original"]["ci"]["acc"]
        score.append(f"| {name} | {n} of {N} | {pct(acc)}% [{pct(lo)}, {pct(hi)}] |")
    table = ["| Image | Label | Shipped | vgg16 | PARSeq | Fine-tuned mobilenet, seeds 0 / 1 / 2 "
             "| Fine-tuned vgg16 | Words in the JSON | Outputs |", "|---" * 9 + "|"]  # fmt: skip
    for r in rows:
        stem, label = Path(r["image"]).stem, r["label"]
        seeds = " / ".join(cell(r[f"read_ft_mobilenet_s{i}"], label) for i in range(3))
        json_words = code(r["cli_json_words"]) if r["cli_json_words"] else "*(empty)*"
        table.append(
            f'| <img src="{r["image"]}" alt="{stem}" height="40"> {stem} | {code(label)} '
            f"| {cell(r['read_shipped'], label)} | {cell(r['read_vgg16'], label)} "
            f"| {cell(r['read_parseq'], label)} | {seeds} | {cell(r['read_ft_vgg16'], label)} "
            f"| {json_words} | [answer](outputs/{stem}_answer.png), "
            f"[text removed](outputs/{stem}_redacted.png), [JSON](outputs/{stem}_text.json) |"
        )
    empty = [r for r in rows if not r["cli_json_words"]]
    none = sum(not r["_reads"] for r in empty)
    text = GALLERY.format(
        n=N, tau=TAU, scores="\n".join(score), table="\n".join(table), empty=len(empty),
        low=len(empty) - none, none=none,
    )  # fmt: skip
    (SAMPLES / "README.md").write_text(text, encoding="utf-8")


GALLERY = """\
# Examples: {n} IIIT-5K Test Images

The system reads the words in an image, writes them with their boxes as JSON, and writes a copy of
the image with the text removed by inpainting. IIIT-5K is the dataset the assignment names: 5,000
words cropped from photos of signs, billboards and posters, 3,000 of them kept for testing. This
page shows the system's outputs on {n} of those test images, picked at random (seed 0) by
`scripts/make_examples.py`, which also wrote every file listed here. Nothing needs to be installed
to read it.

The model columns come from three docTR recognizers: mobilenet, the small CRNN that ships; vgg16, a
larger CRNN; and PARSeq, a larger attention model. The fine-tuned columns are mobilenet and vgg16
after training on IIIT-5K.

## How to read this page

Each image goes through two different paths, and the page shows both.

- **The CLI**, as shipped: `textrecognizer samples/<name>.png --out-dir samples/outputs` finds the
  word boxes, reads each box, and writes two files: `<name>_text.json` and `<name>_redacted.png`
  (the image with its text removed). The JSON keeps a word only when its confidence is at least
  τ = {tau}. The answer image `<name>_answer.png` draws that JSON on the photo, and says why when
  it is empty.
- **The recognizer on the whole image**, as scored in the results: each model reads the full test
  image once, with no detector and no τ. These are the reads in the model columns. They come from
  the one test run of each model on 25 December 2026, which `results/test_runs.log` records.

A read is right (✓) when it equals IIIT's label with case and punctuation ignored, the rule used
for every accuracy in `docs/RESULTS.md`. IIIT's labels are in upper case. The column "Words in the
JSON" is the CLI's own output after detection, and it is not scored: the detector can split a word
into pieces, and a piece can be misread with high confidence (on 2368_2 the JSON keeps "-", read at
0.999). The same reads, with the CLI's confidence for each word, are in `answers.csv`.

## Scores

On {n} images one image is worth 2 points, so the order of the models on these {n} can differ from
their order on all 3,000, and here it does: the shipped model is right most often on these {n},
yet on all 3,000 it is about 5 points behind vgg16 and PARSeq. Compare models by the last column.
Its interval resamples whole photos, because words cut from the same photo are not independent.

{scores}

## Why some JSON files are empty

The JSON is empty for {empty} of the {n} images. On {low} of them the CLI read something, but every
read was below τ = {tau}; on {none} the detector found no word at all. The recognizer can still be
right on such an image, because it reads the whole image instead of the detector's box. Text
removal looks for words at lower thresholds than reading does, so it can remove a word the JSON
never lists: the "THE" of 2523_9, where reading found no word, is gone from its output.

## Where text removal falls short

Every image goes through text removal, whatever its JSON holds. Looking at all {n} outputs by eye
on 29 and 30 December 2026:

- On 5 images letters of the word can still be read afterwards: the "77" (2028_1), "USE" and part
  of the "O" of "HOUSE" (2368_2), the first "A" of "AVATAR" (5093_1), "De" of "Dennis" (5143_1)
  and, faintly, "FANDOM" (386_7). The mask did not cover the whole word, and the engine's own check
  did not read what was left as a word. Small fragments that spell nothing remain on "BILLBOARD"
  (421_1) and "UNIVERSITY" (529_3).
- Text cut off at the image edge is not detected: above "EXPENDABLES" (70_2) a half-cut line of
  names stays readable when enlarged.
- When a word fills the whole crop, the last-resort fill can repaint all of it in one colour: 683_5
  came out white.
- Inpainting can change the picture around a word as well: on 2020_1 the white corner beside the
  black sign came out dark, and the sign's edge wavy.

## The {n} images

{table}
"""


if __name__ == "__main__":
    main()
