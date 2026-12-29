"""Stage i: pack word crops into memmaps the DataLoader reads lazily.

Each row is the crop fitted top-left into 32x128 by the engine's own `fit_pad` (so train input ==
inference input), plus its content size. The DataLoader slices the content, augments it, and pastes
it back onto a zero canvas: augmenting a pre-padded row would smear the padding into the glyphs, and
fitting again would resize (docTR's int truncation turns a 105-px-wide content into 104).

Run: python -m training.pack iiit      (IIIT train/val from data/splits.json)
Other sets (synthetic, CORD) call `pack()` from their own builders.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from ocr_engine import decode
from ocr_engine.preprocess import fit_pad

ROOT = Path(__file__).resolve().parents[1]
PACKED = ROOT / "data" / "packed"
SIZE = (32, 128)
T = 32  # CTC time steps of both CRNNs at 32x128 (stage k checks feasibility)


def ctc_steps(s: str) -> int:
    """Time steps CTC needs for s: one per char plus a blank between each repeated pair."""
    return len(s) + sum(a == b for a, b in zip(s, s[1:], strict=False))


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_packed(name: str) -> dict:
    """The set's meta, after checking its image and label files are the ones it was written with."""
    meta = json.loads((PACKED / f"{name}_meta.json").read_text())
    for part in ("x", "y"):
        if file_sha256(PACKED / f"{name}_{part}.npy") != meta.get(f"{part}_sha256"):
            raise ValueError(
                f"{name}_{part}.npy does not match {name}_meta.json: re-run its packing"
            )
    return meta


def pack(name: str, items: Iterable[tuple[str, bytes, str]], vocab: str) -> dict:
    """items: (source id, encoded image bytes, label). Writes {name}_x/_y.npy and _meta.json."""
    items = list(items)
    bad = [(src, lab) for src, _, lab in items if not lab or set(lab) - set(vocab)]
    bad += [(src, lab) for src, _, lab in items if ctc_steps(lab) > T]
    if bad:
        raise ValueError(
            f"{name}: {len(bad)} labels empty, out of vocab or CTC-infeasible: {bad[:5]}"
        )
    PACKED.mkdir(parents=True, exist_ok=True)
    # write under temporary names and swap at the end: a crash mid-way never leaves new images
    # next to old labels with a matching row count
    final = [PACKED / f"{name}{suffix}" for suffix in ("_x.npy", "_y.npy", "_meta.json")]
    tmp = [f.with_name("tmp_" + f.name) for f in final]
    x = np.lib.format.open_memmap(tmp[0], "w+", np.uint8, (len(items), *SIZE, 3))
    meta = {"n": len(items), "source": [], "source_sha256": [], "content_h": [], "content_w": []}
    for i, (src, data, _) in enumerate(items):
        x[i], fit = fit_pad(decode(data), SIZE, symmetric=False)
        meta["source"].append(src)
        meta["source_sha256"].append(hashlib.sha256(data).hexdigest())
        meta["content_h"].append(fit.content_h)
        meta["content_w"].append(fit.content_w)
    x.flush()
    del x  # Windows cannot replace a file that is still mapped
    np.save(tmp[1], np.array([lab for *_, lab in items], dtype="<U32"))
    # meta is replaced last and carries the other two files' hashes: a half-finished swap (new
    # images, old labels) no longer matches and is refused by `check_packed`
    meta["x_sha256"], meta["y_sha256"] = file_sha256(tmp[0]), file_sha256(tmp[1])
    tmp[2].write_text(json.dumps(meta))
    for t, f in zip(tmp, final, strict=True):
        os.replace(t, f)
    return meta


def main(argv: list[str] | None = None) -> None:
    from doctr.datasets import VOCABS

    from training.data import DEFAULT_RAW, IMG_SUBDIR

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("set", choices=["iiit"])
    ap.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    args = ap.parse_args(argv)
    labels = {}
    for line in (ROOT / "data" / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        labels[r["name"]] = r["chars"]  # case-sensitive labels (GroundTruth is upper-case only)
    split = json.loads((ROOT / "data" / "splits.json").read_text())
    img = args.raw / IMG_SUBDIR
    for part in ("train", "val"):
        names = split[part]
        meta = pack(
            f"iiit_{part}",
            ((n, (img / n).read_bytes(), labels[n]) for n in names),
            VOCABS["french"],
        )
        print(f"iiit_{part}: {meta['n']} rows")


if __name__ == "__main__":
    main()
