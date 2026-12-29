"""Stage g: synthetic invoice-style words, rendered with vendored OFL fonts, then packed.

Corpus: invoice vocabulary in several cases, amounts, dates, invoice/PO numbers, GSTIN/PAN/IFSC-like
IDs, phone numbers, e-mails and URLs, percentages, and strings that oversample the glyphs IIIT
barely has (q j x z Q, digits 6-9; EDA F6). Every IIIT test word is removed, case-folded and after
the metric's punctuation stripping, so the replay set can never teach a test label (stage e). A
render that looks like an IIIT test image (the DATA_CARD look-alike rule, on the packed content) is skipped too.
Rendering: docTR's synthesize_text_img layout with an explicit font file (no system-font fallback),
variable fonts at weight 400 or 700, half dark-on-light and half light-on-dark (IIIT is 52%
light-on-dark), font size 12-48. A render wider than 8:1 is split in half and both halves rendered:
the engine reads such crops in 6:1 pieces, never whole.

Run: python -m training.synth [--n 12000] [--seed 0]     (writes data/packed/synth_*)
     python -m training.synth --lock                      (records font hashes; once, after a review)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import string
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ocr_engine.recognizer import CRITICAL_AR
from training.metrics import adapt

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "training" / "fonts"
LOCK = FONTS / "fonts.lock.json"
SHEET = ROOT / "results" / "synth_sheet.png"
SOURCE = "https://github.com/google/fonts/tree/main/ofl/"

WORDS = [
    "Invoice",
    "Tax",
    "Total",
    "Subtotal",
    "Amount",
    "Due",
    "Date",
    "Bill",
    "Ship",
    "To",
    "From",
    "Qty",
    "Quantity",
    "Rate",
    "Price",
    "Unit",
    "Description",
    "Item",
    "Items",
    "Balance",
    "Paid",
    "Payment",
    "Bank",
    "Account",
    "Branch",
    "IFSC",
    "SWIFT",
    "Number",
    "No.",
    "GST",
    "GSTIN",
    "CGST",
    "SGST",
    "IGST",
    "HSN",
    "SAC",
    "PAN",
    "Discount",
    "Shipping",
    "Freight",
    "Charges",
    "Net",
    "Gross",
    "Grand",
    "Customer",
    "Vendor",
    "Supplier",
    "Buyer",
    "Seller",
    "Address",
    "Phone",
    "Email",
    "Order",
    "Purchase",
    "PO",
    "Reference",
    "Ref",
    "Terms",
    "Conditions",
    "Signature",
    "Authorised",
    "Signatory",
    "Thank",
    "You",
    "Business",
    "Receipt",
    "Cash",
    "Card",
    "UPI",
    "Cheque",
    "Credit",
    "Debit",
    "Note",
    "Remarks",
    "Rs.",
    "INR",
    "USD",
    "EUR",
    "Words",
    "Only",
    "Rupees",
    "Thousand",
    "Hundred",
    "Lakh",
    "Crore",
    "Place",
    "Supply",
    "State",
    "Code",
    "PIN",
    "City",
    "Country",
    "Company",
    "Ltd",
    "Pvt",
    "LLP",
    "Inc.",
    "Services",
    "Consulting",
    "Software",
    "Hardware",
    "Product",
    "Service",
    "Hours",
    "Days",
    "Month",
    "Year",
    "Week",
    "Period",
    "Valid",
    "Until",
    "Issued",
    "Page",
    "of",
    "and",
    "the",
    "for",
    "with",
    "per",
    "each",
    "Beneficiary",
    "Remittance",
    "Quotation",
    "Estimate",
    "Proforma",
    "Challan",
    "Delivery",
    "Dispatch",
    "Courier",
    "Warehouse",
    "Batch",
    "Expiry",
    "Serial",
    "Model",
    "Equipment",
    "Maintenance",
    "Annual",
    "Monthly",
    "Quarterly",
    "Advance",
    "Deposit",
    "Refund",
    "Adjustment",
    "Round",
    "Off",
    "Payable",
    "Receivable",
    "Statement",
    "Summary",
    "Particulars",
    "Mode",
    "Transaction",
    "Approved",
    "Verified",
    "Customer's",
    "Vendor's",
]
RARE = "qjxzQJXZ6789"


def _amount(r: random.Random) -> str:
    v = r.choice([r.randint(1, 999), r.randint(1000, 99999), r.randint(100000, 9999999)])
    s = f"{v:,}" if r.random() < 0.7 else str(v)
    if r.random() < 0.8:
        s += f".{r.randint(0, 99):02d}"
    s = r.choice(["", "", "", "Rs.", "$", "€", "£"]) + s  # "INR" is its own word (WORDS)
    return f"({s})" if r.random() < 0.05 else ("-" + s if r.random() < 0.05 else s)


def _date(r: random.Random) -> str:
    d, m, y = r.randint(1, 28), r.randint(1, 12), r.randint(2018, 2027)
    mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][
        m - 1
    ]
    return r.choice(
        [
            f"{d:02d}/{m:02d}/{y}",
            f"{y}-{m:02d}-{d:02d}",
            f"{d:02d}-{mon}-{y}",
            f"{d:02d}.{m:02d}.{y % 100:02d}",
            f"{mon}",
        ]
    )


def _ident(r: random.Random) -> str:
    up, dg = string.ascii_uppercase, string.digits
    pick = lambda pool, k: "".join(r.choice(pool) for _ in range(k))  # noqa: E731
    return r.choice(
        [
            f"INV-{r.randint(2018, 2027)}-{r.randint(1, 99999):05d}",
            f"#{r.randint(1, 999999):06d}",
            f"PO/{r.randint(18, 26)}-{r.randint(19, 27)}/{r.randint(1, 9999):04d}",
            f"{r.randint(1, 37):02d}{pick(up, 5)}{pick(dg, 4)}{pick(up, 1)}{r.choice(dg + up)}Z{r.choice(dg + up)}",
            f"{pick(up, 5)}{pick(dg, 4)}{pick(up, 1)}",  # PAN-like
            f"{pick(up, 4)}0{pick(dg + up, 6)}",  # IFSC-like
            pick(dg, r.randint(9, 16)),  # account number
        ]
    )


def _contact(r: random.Random) -> str:
    dom = r.choice(["acme", "globex", "initech", "umbrella", "stark", "wayne", "hooli"])
    return r.choice(
        [
            f"+91-{r.randint(70000, 99999)}-{r.randint(10000, 99999)}",
            f"{r.choice(['billing', 'accounts', 'info', 'sales'])}@{dom}.{r.choice(['in', 'com', 'co.in'])}",
            f"www.{dom}.{r.choice(['in', 'com'])}",
            f"({r.randint(10, 99)}){r.randint(1000, 9999)}-{r.randint(1000, 9999)}",
        ]
    )


def _misc(r: random.Random) -> str:
    return r.choice(
        [
            f"{r.choice([5, 12, 18, 28])}%",
            f"x{r.randint(1, 99)}",
            f"{r.randint(1, 500)}",
            "Nos.",
            "kg",
            "Pcs",
            "@18%",
        ]
    )


def _rare(r: random.Random) -> str:
    pool = RARE * 3 + string.ascii_letters + string.digits + "-./:"
    return "".join(r.choice(pool) for _ in range(r.randint(2, 10)))


def _word(r: random.Random) -> str:
    w = r.choice(WORDS)
    return r.choice([w, w, w.upper(), w.lower()])


GENERATORS = [
    (_word, 25),
    (_amount, 15),
    (_date, 10),
    (_ident, 15),
    (_contact, 8),
    (_misc, 7),
    (_rare, 20),
]


def allowed(s: str, banned: set[str], vocab: str) -> bool:
    """Non-empty, in vocab, <= 24 chars, and not an IIIT test word even once the metric strips
    case and punctuation ("@18%" scores as "18")."""
    return (
        bool(s)
        and set(s) <= set(vocab)
        and len(s) <= 24
        and not {s.casefold(), adapt(s, cs=False)} & banned
    )


def corpus(n: int, seed: int, banned: set[str], vocab: str) -> list[str]:
    r = random.Random(seed)
    gens, weights = zip(*GENERATORS, strict=True)
    out = []
    while len(out) < n:
        s = r.choices(gens, weights)[0](r)
        if allowed(s, banned, vocab):
            out.append(s)
    return out


def font_files() -> dict[str, Path]:
    return {d.name: next(d.glob("*.ttf")) for d in sorted(FONTS.iterdir()) if d.is_dir()}


def covered(font_path: Path, chars: str) -> set[str]:
    """Chars the font draws with a real glyph (not the .notdef box, not nothing)."""
    font = ImageFont.truetype(str(font_path), 32)
    notdef = bytes(font.getmask("\ue000"))  # a private-use char: no font maps it
    out = set()
    for c in set(chars):
        m = font.getmask(c)
        if c.isspace() or (m.size[0] and bytes(m) != notdef and any(bytes(m))):
            out.add(c)
    return out


def render(text: str, font: Path, r: random.Random) -> tuple[bytes, bool, float, int | None]:
    """PNG bytes, light-on-dark or not, aspect ratio, and the weight drawn (None: static font).

    Same layout as docTR's synthesize_text_img (canvas 1.1x the ink width and 1.3x its height, ink
    centred). Ours so a variable font is drawn at 400 or 700: its default instance can be
    ExtraLight (SourceCodePro: 200), and no font would ever render bold."""
    dark = tuple(r.randint(0, 80) for _ in range(3))
    light = tuple(r.randint(185, 255) for _ in range(3))
    inverted = r.random() < 0.5
    bg, fg = (dark, light) if inverted else (light, dark)
    f = ImageFont.truetype(str(font), r.randint(12, 48))
    weight = r.choice([400, 400, 700])
    try:
        axes = f.get_variation_axes()
    except OSError:  # a static font draws its own weight
        weight, axes = None, []
    if not any(a["name"] == b"Weight" for a in axes):
        weight = None  # nothing to set: record that the font drew its own weight
    if weight is not None:
        f.set_variation_by_axes(
            [
                min(max(weight, a["minimum"]), a["maximum"])
                if a["name"] == b"Weight"
                else a["default"]
                for a in axes
            ]
        )
    left, top, right, bottom = f.getbbox(text)
    tw, th = right - left, bottom - top
    if tw <= 0 or th <= 0:
        raise ValueError(f"{font.name} draws no ink for {text!r}")
    h, w = round(1.3 * th), round(1.1 * tw)
    if len(text) == 1:
        h = w = max(h, w)
    img = Image.new("RGB", (w, h), bg)
    ImageDraw.Draw(img).text(
        (round((w - tw) / 2) - left, round((h - th) / 2) - top), text, font=f, fill=fg
    )
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue(), inverted, w / h, weight


def write_lock() -> None:
    lock = {
        fam: {
            "file": str(p.relative_to(FONTS)).replace("\\", "/"),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "license": "OFL-1.1",
            "license_file": f"{fam}/OFL.txt",
            "source": SOURCE + fam,
        }
        for fam, p in font_files().items()
    }
    LOCK.write_text(json.dumps(lock, indent=2))


def contact_sheet(x: np.ndarray, rows: int = 20, cols: int = 10) -> None:
    """20 x 10 grid of packed rows (all synthetic: safe to ship)."""
    k = min(len(x), rows * cols)
    grid = np.zeros((rows * 34, cols * 130, 3), np.uint8)
    for i in range(k):
        rr, cc = divmod(i, cols)
        grid[rr * 34 : rr * 34 + 32, cc * 130 : cc * 130 + 128] = x[i]
    SHEET.parent.mkdir(exist_ok=True)
    Image.fromarray(grid).save(SHEET)


def main(argv: list[str] | None = None) -> None:
    from doctr.datasets import VOCABS

    from ocr_engine import decode
    from ocr_engine.preprocess import fit_pad
    from training.data import iiit_test_index, looks_like_test, rgb_phash
    from training.pack import PACKED, SIZE, pack

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lock", action="store_true", help="write training/fonts/fonts.lock.json")
    args = ap.parse_args(argv)
    if args.lock:
        write_lock()
        return
    vocab = VOCABS["french"]
    banned = set()
    for line in (ROOT / "data" / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["split"] == "test":
            banned |= {rec["chars"].casefold(), rec["gt"].casefold(), adapt(rec["chars"], cs=False)}
    texts = corpus(2 * args.n, args.seed, banned, vocab)
    fonts = font_files()
    cover = {fam: covered(p, "".join(set("".join(texts)))) for fam, p in fonts.items()}
    r = random.Random(args.seed + 1)
    test = iiit_test_index()
    items, info, queue, split, lookalikes = [], [], deque(texts), 0, 0
    while queue and len(items) < args.n:
        t = queue.popleft()
        fam = r.choice([f for f in fonts if set(t) <= cover[f]])
        png, inv, aspect, weight = render(t, fonts[fam], r)
        if aspect > CRITICAL_AR:  # the engine reads such crops in 6:1 pieces: train on halves
            k = len(t) // 2
            queue.extendleft(p for p in (t[k:], t[:k]) if allowed(p, banned, vocab))
            split += 1
            continue
        fitted, fit = fit_pad(decode(png), SIZE, symmetric=False)
        ph = np.array([rgb_phash(fitted[: fit.content_h, : fit.content_w])], np.uint64)
        if looks_like_test(ph, [t], *test)[0]:  # chance 6-bit matches happen (2 in 12000, 24 Dec)
            lookalikes += 1
            continue
        items.append((f"synth/{len(items):05d}/{fam}", png, t))
        info.append({"font": fam, "inverted": inv, "aspect": round(aspect, 2), "weight": weight})
    meta = pack("synth", items, vocab)
    (PACKED / "synth_render.json").write_text(json.dumps(info))
    contact_sheet(np.load(PACKED / "synth_x.npy", mmap_mode="r"))
    print(
        f"synth: {meta['n']} rows, {len(fonts)} fonts, inverted {np.mean([d['inverted'] for d in info]):.2f}, "
        f"{split} texts wider than {CRITICAL_AR}:1 split in half, {lookalikes} IIIT test look-alikes skipped"
    )


if __name__ == "__main__":
    main()
