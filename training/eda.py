"""Visual EDA: F1-F15 from the stage a-f artifacts, F16-F17 from the test results.

F14 compares IIIT-5K words with the replay sets; F16-F17 read the test report (python -m training.eda --results).
Run: python -m training.eda   (after python -m training.data)
Aggregate figures -> results/eda/ (shippable). Figures that show IIIT crops -> results/eda/private/ (never zipped).
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from training.data import (  # noqa: E402
    AUDIT,
    DEFAULT_RAW,
    IMG_SUBDIR,
    OUT,
    ROOT,
    aspect_bucket,
    decode_rgb,
    len_bucket,
)

EDA = ROOT / "results" / "eda"
PRIV = EDA / "private"
SPLIT_C = {"train": "#257de0", "test": "#f47230", "val": "#00b894"}  # validated slots 1-3
INK, INK2, GRID, BASE, FLAG = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#dc3c3d"
plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 9,
        "text.color": INK,
        "axes.edgecolor": BASE,
        "axes.labelcolor": INK2,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
    }
)
LEN_LABELS = ["1-2", "3-4", "5-6", "7-9", "10+"]
ASPECT_LABELS = ["<1", "1-2", "2-3", "3-4", "4-6", "6-8", "≥8"]
CASES = ["upper", "title", "lower", "digits", "mixed"]


def load():
    with open(AUDIT / "quality.csv", newline="", encoding="utf-8") as f:
        q = list(csv.DictReader(f))
    for r in q:
        for k in ("w", "h", "len"):
            r[k] = int(r[k])
        for k in (
            "aspect",
            "char_h",
            "fill",
            "tight",
            "blur",
            "contrast",
            "std",
            "colorful",
            "ppc_z",
        ):
            r[k] = float(r[k])
        r["light_on_dark"] = r["light_on_dark"] == "True"
        r["gt_small_idx"] = int(r["gt_small_idx"])
    with open(OUT / "labels.jsonl", encoding="utf-8") as f:
        labels = {x["name"]: x for x in map(json.loads, f)}
    split = json.loads((OUT / "splits.json").read_text())
    val = set(split["val"])
    for r in q:
        r["part"] = "test" if r["split"] == "test" else ("val" if r["name"] in val else "train")
    return q, labels, split


def save(fig, name: str, private: bool = False) -> None:
    d = PRIV if private else EDA
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png")
    plt.close(fig)


def subtitle(fig, text: str) -> None:
    fig.text(0.01, -0.02, text, color=INK2, fontsize=8.5, ha="left", va="top", wrap=True)


def shares(rows, key, cats):
    c = Counter(key(r) for r in rows)
    n = max(len(rows), 1)
    return [100 * c[k] / n for k in cats]


def grouped(ax, cats, series: dict[str, list[float]], fmt="{:.0f}%", colors=None):
    k = len(series)
    width = 0.8 / k
    x = np.arange(len(cats))
    for i, (name, vals) in enumerate(series.items()):
        bars = ax.bar(
            x + (i - (k - 1) / 2) * width,
            vals,
            width,
            color=(colors or SPLIT_C).get(name, SPLIT_C["train"]),
            label=name,
            edgecolor="white",
            linewidth=1.5,
        )
        if k <= 2 and len(cats) <= 8:
            ax.bar_label(
                bars, labels=[fmt.format(v) for v in vals], fontsize=7, color=INK2, padding=1
            )
    ax.set_xticks(x, cats)
    if k > 1:
        ax.legend(loc="upper right")


def mosaic(images: list[np.ndarray], cols: int, cell=(48, 192), captions: list[str] | None = None):
    ch, cw = cell
    cap_h = 14 if captions else 0
    rows = (len(images) + cols - 1) // cols
    canvas = np.full((rows * (ch + cap_h + 4), cols * (cw + 4), 3), 255, np.uint8)
    for i, im in enumerate(images):
        h, w = im.shape[:2]
        s = min(ch / h, cw / w)
        im = cv2.resize(
            im,
            (max(1, int(w * s)), max(1, int(h * s))),
            interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
        )
        r, c = divmod(i, cols)
        y0, x0 = r * (ch + cap_h + 4), c * (cw + 4)
        canvas[y0 : y0 + im.shape[0], x0 : x0 + im.shape[1]] = im
        if captions:
            cv2.putText(
                canvas,
                captions[i][:28],
                (x0 + 2, y0 + ch + cap_h - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (25, 25, 25),
                1,
                cv2.LINE_AA,
            )
    return canvas


def img(name: str) -> np.ndarray:
    return decode_rgb((DEFAULT_RAW / IMG_SUBDIR / name).read_bytes())


# ---------------- figures ----------------
def f1_samples(q, labels):
    rng = random.Random(0)
    fig, axes = plt.subplots(3, 1, figsize=(13, 15), gridspec_kw={"height_ratios": [8, 8, 4]})
    for ax, split in zip(axes[:2], ("train", "test"), strict=True):
        pick = rng.sample([r for r in q if r["split"] == split], 64)
        ax.imshow(
            mosaic(
                [img(r["name"]) for r in pick],
                8,
                captions=[labels[r["name"]]["chars"] for r in pick],
            )
        )
        ax.set_title(f"F1 · 64 random {split} crops (label under each)")
    ext = (
        sorted(q, key=lambda r: r["h"])[:4]
        + sorted(q, key=lambda r: -r["aspect"])[:4]
        + sorted(q, key=lambda r: r["blur"])[:4]
        + sorted(q, key=lambda r: r["contrast"])[:4]
    )
    caps = [
        f"{t}: {labels[r['name']]['chars']}"
        for t, r in zip(
            ["tiny"] * 4 + ["wide"] * 4 + ["blur"] * 4 + ["low-contrast"] * 4, ext, strict=True
        )
    ]
    axes[2].imshow(mosaic([img(r["name"]) for r in ext], 4, captions=caps))
    axes[2].set_title("Extremes: tiniest · widest · blurriest · lowest contrast")
    for ax in axes:
        ax.axis("off")
    save(fig, "F01_samples", private=True)


def f2_length(q, labels):
    cats = list(range(1, 16))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    grouped(
        ax,
        [str(c) if c < 15 else "15+" for c in cats],
        {
            s: shares([r for r in q if r["split"] == s], lambda r: min(r["len"], 15), cats)
            for s in ("train", "test")
        },
    )
    worst = max(
        len(x["chars"]) + sum(a == b for a, b in zip(x["chars"], x["chars"][1:], strict=False))
        for x in labels.values()
    )
    ax.set_title("F2 · Word length: train and test match; mode 3-5 characters")
    ax.set_xlabel("characters per word")
    ax.set_ylabel("share of words")
    subtitle(
        fig,
        f"Longest label {max(r['len'] for r in q)} chars. CTC needs L + repeated pairs ≤ T = 32 "
        f"output steps; worst case here is {worst}, so every label is learnable.",
    )
    save(fig, "F02_length")
    return worst


def f3_size(q):
    fig, ax = plt.subplots(figsize=(7, 5))
    for s in ("train", "test"):
        rr = [r for r in q if r["split"] == s]
        ax.scatter(
            [r["w"] for r in rr],
            [r["h"] for r in rr],
            s=5,
            alpha=0.35,
            color=SPLIT_C[s],
            label=f"{s} (n={len(rr)})",
            linewidths=0,
        )
    xs = np.array([5, 4000])
    for a, lab, x in ((1, "1:1 ", 600), (4, "4:1 = 32×128 input ", 2400), (8, "8:1 ", 3600)):
        ax.plot(xs, xs / a, ls="--", lw=0.8, color=BASE)
        ax.text(x, x / a, lab, color=INK2, fontsize=7.5, ha="right", va="bottom")
    ax.axhline(32, color=INK2, lw=0.8)
    ax.text(6, 33, "model height 32 px", color=INK2, fontsize=7.5, va="bottom")
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(5, 4000),
        ylim=(6, 1000),
        xlabel="width (px)",
        ylabel="height (px)",
    )
    ax.grid(True, which="major", axis="both")
    ax.legend(loc="upper left", markerscale=3)
    ax.set_title("F3 · Crop size spans 2.5 orders of magnitude")
    up = np.mean([min(32 / r["h"], 128 / r["w"]) > 1 for r in q]) * 100
    subtitle(
        fig,
        f"{up:.1f}% of crops are upscaled to fit 32×128 (shorter than 32 px and narrower than "
        "128 px); the rest are downscaled or already fit. Aspect is preserved and padded right/bottom.",
    )
    save(fig, "F03_size")


def f4_charheight(q):
    v = np.array([r["char_h"] for r in q])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(
        np.clip(v, 0, 150),
        bins=np.arange(0, 152, 4),
        color=SPLIT_C["train"],
        edgecolor="white",
        lw=1,
    )
    ax.axvspan(15, 23, color=SPLIT_C["test"], alpha=0.15, lw=0)
    top = ax.get_ylim()[1]
    ax.annotate(
        "shaded: invoice body text, 8-12 pt at 200 dpi (estimate)",
        xy=(23, top * 0.8),
        xytext=(45, top * 0.8),
        fontsize=7.5,
        color=INK2,
        va="center",
        arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.6},
    )
    ax.axvline(np.median(v), color=INK, lw=1)
    ax.text(np.median(v) + 2, ax.get_ylim()[1] * 0.6, f"median {np.median(v):.0f} px", fontsize=7.5)
    ax.set(xlabel="median character-box height per crop (px, clipped at 150)", ylabel="crops")
    ax.set_title(
        f"F4 · Character height: {np.mean(v > 23) * 100:.0f}% of IIIT glyphs are taller "
        "than invoice body text"
    )
    subtitle(
        fig,
        f"{np.mean(v < 16) * 100:.0f}% under 16 px, {np.mean(v >= 48) * 100:.0f}% at 48 px or more. "
        "The detector's long-side cap must keep invoice text near 15-23 px.",
    )
    save(fig, "F04_char_height")


def f5_aspect(q):
    a = np.array([r["aspect"] for r in q])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(
        np.clip(a, 0, 12),
        bins=np.arange(0, 12.25, 0.25),
        color=SPLIT_C["train"],
        edgecolor="white",
        lw=0.8,
    )
    for x, lab in ((4, "4:1 fills 32×128"), (8, "8:1")):
        ax.axvline(x, color=INK, lw=1, ls="--")
        ax.text(x + 0.1, ax.get_ylim()[1] * 0.85, lab, fontsize=7.5)
    n4 = int((a > 4).sum())
    n8tr = sum(r["aspect"] > 8 for r in q if r["split"] == "train")
    n8te = sum(r["aspect"] > 8 for r in q if r["split"] == "test")
    ax.set(xlabel="width / height (clipped at 12)", ylabel="crops")
    ax.set_title("F5 · Aspect ratio: most words fit the 4:1 input without squeezing")
    subtitle(
        fig,
        f"{n4} crops ({n4 / len(a):.0%}) exceed 4:1 and are shrunk below 32 px high; "
        f"{n8tr} train / {n8te} test exceed 8:1 (read in overlapping 6:1 pieces; reported as a slice).",
    )
    save(fig, "F05_aspect")
    return n8tr, n8te


def f6_charfreq(labels):
    c = Counter("".join(x["chars"] for x in labels.values() if x["split"] == "train"))
    chars = sorted(
        set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"), key=lambda k: -c[k]
    )
    vals = [c[k] for k in chars]
    fig, ax = plt.subplots(figsize=(13, 3.8))
    cols = [FLAG if v < 30 else SPLIT_C["train"] for v in vals]
    ax.bar(range(len(chars)), [max(v, 0.8) for v in vals], color=cols, edgecolor="white", lw=0.8)
    ax.set_yscale("log")
    ax.set_xticks(range(len(chars)), chars, fontsize=7.5, fontfamily="monospace")  # I vs l
    ax.set_ylabel("occurrences in train (log)")
    rare = [f"{k}={c[k]}" for k in chars if c[k] < 30]
    ax.set_title("F6 · Character frequency (train, case-sensitive): a long tail of rare glyphs")
    subtitle(
        fig,
        "Red = fewer than 30 occurrences (accuracy on these cannot be estimated on val; synthetic "
        f"oversampling targets them): {', '.join(rare)}",
    )
    save(fig, "F06_char_freq")
    return {k: c[k] for k in chars}


def f7_case_polarity(q):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    grouped(
        a1,
        CASES,
        {
            s: shares([r for r in q if r["split"] == s], lambda r: r["case"], CASES)
            for s in ("train", "test")
        },
    )
    a1.set_title("F7a · Case type")
    a1.set_ylabel("share of words")
    lod = [100 * np.mean([r["light_on_dark"] for r in q if r["case"] == k]) for k in CASES]
    bars = a2.bar(CASES, lod, color=SPLIT_C["train"], edgecolor="white", lw=1.5)
    a2.bar_label(bars, labels=[f"{v:.0f}%" for v in lod], fontsize=7, color=INK2)
    a2.axhline(50, color=BASE, lw=0.8, ls="--")
    a2.set(ylim=(0, 100), ylabel="light text on dark background")
    a2.set_title("F7b · Polarity by case type")
    subtitle(
        fig,
        f"Light-on-dark overall: {np.mean([r['light_on_dark'] for r in q]):.0%}. "
        "Inversion augmentation is required, and text removal cannot assume dark text.",
    )
    save(fig, "F07_case_polarity")


def f8_quality(q):
    tr = [r for r in q if r["split"] == "train"]
    blur_cut = np.percentile([r["blur"] for r in tr], 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    specs = [
        (
            "colorful",
            np.clip([r["colorful"] for r in q], 0, 150),
            np.arange(0, 152, 4),
            [(15, "slight"), (33, "moderate"), (59, "quite")],
            "colourfulness (Hasler-Süsstrunk)",
        ),
        (
            "contrast",
            [r["contrast"] for r in q],
            np.arange(0, 1.02, 0.02),
            [(0.15, "flag <0.15")],
            "contrast (p95-p5)/255",
        ),
        (
            "blur",
            np.log10(np.maximum([r["blur"] for r in q], 1e-3)),
            40,
            [(np.log10(blur_cut), "train 1st pct")],
            "log10 Laplacian variance at h=32",
        ),
    ]
    for ax, (_, v, bins, lines, xl) in zip(axes, specs, strict=True):
        ax.hist(v, bins=bins, color=SPLIT_C["train"], edgecolor="white", lw=0.6)
        for i, (x, lab) in enumerate(lines):
            ax.axvline(x, color=INK, lw=0.9, ls="--")
            ax.text(x, ax.get_ylim()[1] * (0.95 - 0.09 * i), f" {lab}", fontsize=7)  # staggered
        ax.set_xlabel(xl)
    axes[0].set_ylabel("crops")
    axes[0].set_title("F8 · Image quality: colour matters, and a thin low-quality tail")
    subtitle(
        fig,
        "Grayscale is therefore an ablation, not a default. The left tails of contrast and "
        "sharpness become reported quality slices; test images are never dropped.",
    )
    save(fig, "F08_quality")


def f9_boxes(q, labels):
    rng = random.Random(1)
    pick = rng.sample([r for r in q if r["split"] == "train"], 16)
    ims = []
    for r in pick:
        im = img(r["name"]).copy()
        for x, y, w, h in np.asarray(labels[r["name"]]["charbb"]).astype(int):
            cv2.rectangle(
                im, (x, y), (x + w - 1, y + h - 1), (37, 125, 224), max(1, im.shape[0] // 60)
            )
        ims.append(im)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.imshow(mosaic(ims, 4, cell=(72, 288), captions=[labels[r["name"]]["chars"] for r in pick]))
    ax.axis("off")
    ax.set_title("F9 · Character boxes (charBB) drawn on 16 train crops")
    save(fig, "F09_char_boxes", private=True)


def f10_fill(q):
    v = np.array([r["tight"] for r in q])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(
        np.clip(v, 0, 1),
        bins=np.arange(0, 1.02, 0.025),
        color=SPLIT_C["train"],
        edgecolor="white",
        lw=0.8,
    )
    ax.axvline(np.median(v), color=INK, lw=1)
    ax.text(
        np.median(v) - 0.01,
        ax.get_ylim()[1] * 0.9,
        f"median {np.median(v):.2f} ",
        ha="right",
        fontsize=7.5,
    )
    ax.set(xlabel="word box (around all character boxes) ÷ crop area", ylabel="crops")
    ax.set_title("F10 · Crops are tight: text fills most of each image")
    subtitle(
        fig,
        "Detector crops must be padded only slightly (about 10% of box height) "
        "to look like the training data.",
    )
    save(fig, "F10_fill")


def f11_leakage(q, labels):
    tr = [r for r in q if r["split"] == "train"]
    te = [r for r in q if r["split"] == "test"]
    htr = np.array([int(r["phash"], 16) for r in tr], dtype=np.uint64)
    hte = np.array([int(r["phash"], 16) for r in te], dtype=np.uint64)
    d = np.bitwise_count(hte[:, None] ^ htr[None, :])
    mins, arg = d.min(1), d.argmin(1)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(mins, bins=np.arange(0, 34) - 0.5, color=SPLIT_C["test"], edgecolor="white", lw=0.8)
    ax.axvline(6.5, color=INK, lw=1, ls="--")
    n6 = int((mins <= 6).sum())
    ax.text(
        7, ax.get_ylim()[1] * 0.85, f" ≤6 bits = near-duplicate\n {n6} test images", fontsize=7.5
    )
    ax.set(
        xlabel="pHash distance from each test image to its closest train image (bits of 64)",
        ylabel="test images",
    )
    ax.set_title("F11 · Leakage: a small set of test images nearly copy a train image")
    note = (
        "All distances here are even: with 64 distinct DCT values each hash has exactly 32 one-bits."
        if bool((d % 2 == 0).all())
        else ""
    )
    subtitle(
        fig,
        "T1 drops these; T2 also drops same-word look-alikes (≤10 bits) and shared scenes; "
        f"T3 also drops seen words. {note}",
    )
    save(fig, "F11_leakage")
    order = np.argsort(mins)[:15]
    ims, caps = [], []
    for i in order:
        a, b = img(te[i]["name"]), img(tr[arg[i]]["name"])
        h = 64
        a = cv2.resize(a, (max(1, a.shape[1] * h // a.shape[0]), h))
        b = cv2.resize(b, (max(1, b.shape[1] * h // b.shape[0]), h))
        ims.append(np.hstack([a, np.full((h, 8, 3), 255, np.uint8), b]))
        caps.append(f"d={mins[i]} {labels[te[i]['name']]['gt']}|{labels[tr[arg[i]]['name']]['gt']}")
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.imshow(mosaic(ims, 3, cell=(64, 400), captions=caps))
    ax.axis("off")
    ax.set_title("F11 (private) · 15 closest test|train pairs")
    save(fig, "F11_leak_pairs", private=True)
    return n6


def f12_scenes(q, labels, views):
    tr_sc = {r["name"].split("/")[1].split("_")[0] for r in q if r["split"] == "train"}
    tr_w = {labels[r["name"]]["chars"].lower() for r in q if r["split"] == "train"}
    te = [r for r in q if r["split"] == "test"]
    cats = [
        "scene seen\nword seen",
        "scene seen\nword new",
        "scene new\nword seen",
        "scene new\nword new",
    ]
    cnt = Counter(
        cats[
            2 * (r["name"].split("/")[1].split("_")[0] not in tr_sc)
            + (labels[r["name"]]["chars"].lower() not in tr_w)
        ]
        for r in te
    )
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    b = a1.bar(cats, [cnt[c] for c in cats], color=SPLIT_C["test"], edgecolor="white", lw=1.5)
    a1.bar_label(b, fontsize=7.5, color=INK2)
    a1.set(ylabel="test images")
    a1.set_title("F12a · How much of test was 'seen' in train?")
    vs = ["T0", "T1", "T2", "T3"]
    b = a2.bar(
        [
            f"{v}\n{d}"
            for v, d in zip(
                vs, ["official", "no near-dup", "+ new scene", "+ new word"], strict=True
            )
        ],
        [len(views[v]) for v in vs],
        color=SPLIT_C["test"],
        edgecolor="white",
        lw=1.5,
    )
    a2.bar_label(b, fontsize=7.5, color=INK2)
    a2.set_title("F12b · Nested test views reported")
    subtitle(
        fig,
        "The official test set rewards memorisation; results are reported on all four views, "
        "and T3 is the honest generalisation number.",
    )
    save(fig, "F12_scenes_views")


def f13_lexicon(q, labels):
    lex = json.loads((OUT / "lexicons.json").read_text())
    text = (DEFAULT_RAW / IMG_SUBDIR / "lexicon.txt").read_text(encoding="utf-8", errors="replace")
    big = {w.strip().upper() for w in text.splitlines() if w.strip()}
    raw0 = np.mean([int(r["gt_small_idx"]) == 0 and int(r["gt_medium_idx"]) == 0 for r in q]) * 100
    sh0 = np.mean([lex[n]["small"][0] == labels[n]["gt"] for n in labels]) * 100
    shm = np.mean([lex[n]["medium"][0] == labels[n]["gt"] for n in labels]) * 100
    te = [n for n in labels if labels[n]["split"] == "test"]
    oov = np.mean([labels[n]["gt"].upper() not in big for n in te]) * 100
    sizes = [len(lex[n]["small"]) for n in labels]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    b = axes[0].bar(
        ["raw\n(GT first in both)", "shuffled\nsmall", "shuffled\nmedium"],
        [raw0, sh0, shm],
        color=[FLAG, SPLIT_C["train"], SPLIT_C["train"]],
        edgecolor="white",
        lw=1.5,
    )
    axes[0].bar_label(b, labels=[f"{v:.1f}%" for v in (raw0, sh0, shm)], fontsize=7.5, color=INK2)
    axes[0].set(ylim=(0, 110), ylabel="ground truth at position 0")
    axes[0].set_title("F13 · Lexicon leak and fix")
    b = axes[1].bar(
        ["in 0.5M lexicon", "missing"], [100 - oov, oov], color=SPLIT_C["test"], edgecolor="white"
    )
    axes[1].bar_label(b, labels=[f"{100 - oov:.0f}%", f"{oov:.0f}%"], fontsize=7.5, color=INK2)
    axes[1].set(ylim=(0, 110), ylabel="share of test ground truth")
    axes[1].set_title("Test words covered by the 0.5M lexicon")
    subtitle(
        fig,
        "Red = leak in the raw files (ground truth always first). After a seeded shuffle the position "
        f"carries no signal (chance = 1/{int(np.median(sizes))}). Small lexicons hold {min(sizes)}-"
        f"{max(sizes)} words after dedupe. The 0.5M lexicon misses part of test, so it stays off by default.",
    )
    save(fig, "F13_lexicon")
    return {"raw_idx0_pct": raw0, "shuffled_idx0_small_pct": sh0, "test_oov_big_lexicon_pct": oov}


def f15_parity(q, split):
    chosen = next(a for a in split["attempts"] if a["seed"] == split["seed"])
    specs = [
        ("len", LEN_LABELS, lambda r: LEN_LABELS[len_bucket(r["len"])]),
        ("case", CASES, lambda r: r["case"]),
        (
            "polarity",
            ["dark-on-light", "light-on-dark"],
            lambda r: "light-on-dark" if r["light_on_dark"] else "dark-on-light",
        ),
        ("aspect", ASPECT_LABELS, lambda r: ASPECT_LABELS[aspect_bucket(r["aspect"])]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.4), gridspec_kw={"width_ratios": [5, 7]})
    axes = axes.flatten()
    for ax, (k, cats, fn) in zip(axes, specs, strict=True):
        grouped(
            ax,
            cats,
            {
                p: shares([r for r in q if r["part"] == p], fn, cats)
                for p in ("train", "val", "test")
            },
        )
        ax.set_title(f"{k} · train vs val χ² p = {chosen['p'][k]:.2f}", fontsize=9.5)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.set_ylabel("share (%)")
        if ax is not axes[1]:
            ax.get_legend().remove()
    fig.suptitle(
        "F15 · Split parity: train, val and test have the same make-up",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=11,
    )
    fig.tight_layout()
    subtitle(
        fig,
        f"StratifiedGroupKFold, groups = scene ∪ near-duplicate cluster; seed {split['seed']} after "
        f"{len(split['attempts'])} attempt(s). Pass = p ≥ 0.01 and every bin within 5 points.",
    )
    save(fig, "F15_split_parity")


def word_kind(w: str) -> str:
    if w.isalpha():
        return "letters"
    if w.isdigit():
        return "digits"
    if w.isalnum():
        return "letters+digits"
    return "with punctuation"


def f14_domain(labels):
    """F14: how far the training words are from documents. IIIT-5K labels against the replay sets
    (CORD-v2 receipt crops, our synthetic invoice words). FATURA was not used."""
    from training.pack import PACKED

    src = {
        "IIIT-5K train": [x["chars"] for x in labels.values() if x["split"] == "train"],
        "CORD train": [str(t) for t in np.load(PACKED / "cord_train_y.npy")],
        "synthetic": [str(t) for t in np.load(PACKED / "synth_y.npy")],
    }
    colors = dict(zip(src, SPLIT_C.values(), strict=True))

    def char_kind(c):
        return "letters" if c.isalpha() else "digits" if c.isdigit() else "punctuation"

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [3, 4]})
    kinds = ["letters", "digits", "punctuation"]
    grouped(a1, kinds, {n: shares([c for w in ws for c in w], char_kind, kinds) for n, ws in src.items()},
            colors=colors)  # fmt: skip
    a1.set_title("Share of characters")
    words = ["letters", "digits", "letters+digits", "with punctuation"]
    grouped(a2, words, {n: shares(ws, word_kind, words) for n, ws in src.items()}, colors=colors)
    a2.set_title("Share of words")
    for a in (a1, a2):
        a.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        for c in a.containers:
            a.bar_label(c, fmt="%.0f", fontsize=7, color=INK2, padding=1)
    a1.get_legend().remove()
    subtitle(fig, "IIIT-5K labels have no punctuation and few digits; receipts and invoices are full "
                  "of both. The replay sets (CORD receipt crops, synthetic amounts, dates and IDs) "
                  "supply them during fine-tuning.")  # fmt: skip
    save(fig, "F14_domain_gap")
    return {n: {"words": len(ws), "punct_char_pct": round(shares([c for w in ws for c in w], char_kind, kinds)[2], 1)}
            for n, ws in src.items()}  # fmt: skip


SLICES = {  # test_report slice -> (axis label, bucket order)
    "length": ("length", LEN_LABELS),
    "case": ("case", CASES),
    "polarity": ("polarity", ["dark on light", "light on dark"]),
    "aspect": ("aspect w/h", ["<2", "2-4", "4-8", ">=8"]),
    "char_height": ("char height px", ["<16", "16-31", ">=32"]),
    "word_in_iiit_train": ("word in our train split", ["True", "False"]),
    "scene_in_train": ("scene id in our train split", ["True", "False"]),
    "word_in_lexicon": ("word in 0.5M lexicon", ["True", "False"]),
}


def f16_slices(model: dict) -> None:
    """F16: test word accuracy (case-insensitive, original labels) per view and slice, 95% CIs over photos."""
    rows = [(f"view {v}", m["original"]["n"], False, m["original"]["ci"]["acc"])
            for v, m in sorted(model["views"].items())]  # fmt: skip
    for key, (name, order) in SLICES.items():
        for b in order:
            if x := model["slices"].get(key, {}).get(b):
                label = f"{name}: " + {"True": "yes", "False": "no"}.get(b, b)
                rows.append((label, x["n"], x["low_n"], x["acc"]))
    fig, ax = plt.subplots(figsize=(8, 0.24 * len(rows) + 0.8))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    for y, (_, n, low, (v, lo, hi)) in zip(range(len(rows))[::-1], rows, strict=True):
        c = BASE if low else SPLIT_C["train"]
        ax.plot([100 * lo, 100 * hi], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(100 * v, y, "o", color=c, ms=6, mec="white", mew=1.5)
        ax.text(1.01, y, f"{100 * v:.0f}%   n={n}", transform=ax.get_yaxis_transform(), va="center",
                fontsize=7, color=INK2)  # fmt: skip
    ax.set_yticks(range(len(rows))[::-1], [r[0] for r in rows])
    ax.set_xlim(right=100)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_title("IIIT-5K test: word accuracy of the shipped recognizer, by slice")
    subtitle(fig, "Case-insensitive, original labels, 95% CI over photos. Grey: under 30 words. "
                  "T0 = all 3,000; T1 drops near-duplicates of train crops; T2 also same-word "
                  "look-alikes and scene ids shared with train; T3 also words seen in train.")  # fmt: skip
    save(fig, "F16_slices")


def f17_confusions(preds_file, labels) -> dict:
    """F17: the 20 commonest character substitutions on test (case kept, alphanumerics only)."""
    from rapidfuzz.distance import Levenshtein

    from training.metrics import adapt

    subs = Counter()
    with open(preds_file, encoding="utf-8") as f:
        for r in map(json.loads, f):
            gt, pr = adapt(labels[r["name"]]["chars"], True), adapt(r["pred"], True)
            for op in Levenshtein.editops(gt, pr):
                if op.tag == "replace":
                    subs[(gt[op.src_pos], pr[op.dest_pos])] += 1
    top = subs.most_common(20)
    case = sum(n for (a, b), n in subs.items() if a.lower() == b.lower())
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    y = np.arange(len(top))[::-1]
    ax.barh(y, [n for _, n in top], color=SPLIT_C["train"], height=0.7)
    ax.set_yticks(y, [f"{a} read as {b}" for (a, b), _ in top], fontfamily="monospace")  # I vs l
    for yi, (_, n) in zip(y, top, strict=True):
        ax.text(n, yi, f" {n}", va="center", fontsize=7, color=INK2)
    ax.set_title("IIIT-5K test: the 20 commonest character substitutions")
    subtitle(fig, f"Shipped recognizer, case kept. {case} of {sum(subs.values())} substitutions only "
                  "change the case of a letter.")  # fmt: skip
    save(fig, "F17_confusions")
    return {"substitutions": sum(subs.values()), "case_only": case}


def results() -> None:
    """F16-F17 from the one test run of the shipped recognizer (python -m training.test_report --split test)."""
    rep = json.loads((ROOT / "results" / "test_report_test.json").read_text())
    f16_slices(rep["models"][rep["ref"]])  # ref = the shipped recognizer
    with open(OUT / "labels.jsonl", encoding="utf-8") as f:
        labels = {x["name"]: x for x in map(json.loads, f)}
    print(f17_confusions(ROOT / "results" / "eval" / f"{rep['ref']}_preds.jsonl", labels))


def main() -> None:
    import sys

    if "--results" in sys.argv:
        return results()
    q, labels, split = load()
    views = json.loads((OUT / "test_views.json").read_text())
    f1_samples(q, labels)
    worst = f2_length(q, labels)
    f3_size(q)
    f4_charheight(q)
    n8 = f5_aspect(q)
    freq = f6_charfreq(labels)
    f7_case_polarity(q)
    f8_quality(q)
    f9_boxes(q, labels)
    f10_fill(q)
    n6 = f11_leakage(q, labels)
    f12_scenes(q, labels, views)
    lexs = f13_lexicon(q, labels)
    f15_parity(q, split)
    domain = f14_domain(labels)
    summary = {
        "images": len(q),
        "ctc_worst_L_plus_repeats": worst,
        "aspect_gt8_train_test": n8,
        "test_near_dup_le6": n6,
        "views": {k: len(v) for k, v in views.items()},
        "light_on_dark_pct": round(100 * np.mean([r["light_on_dark"] for r in q]), 1),
        "h_lt_32_pct": round(100 * np.mean([r["h"] < 32 for r in q]), 1),
        "char_h_median": float(np.median([r["char_h"] for r in q])),
        "fill_median": round(float(np.median([r["fill"] for r in q])), 3),
        "tight_median": round(float(np.median([r["tight"] for r in q])), 3),
        "rare_chars_lt30_train": {k: v for k, v in freq.items() if v < 30},
        **lexs,
        "domain_gap": domain,
        "split_seed": split["seed"],
        "n_val": len(split["val"]),
    }
    (EDA / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
