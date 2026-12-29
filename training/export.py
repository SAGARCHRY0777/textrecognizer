"""Export docTR detector + recognizer to ONNX, embed preprocessing constants, check parity.

python -m training.export [--rec-ckpt runs/<id>/best.pt] [--out src/ocr_engine/models]
Without --rec-ckpt it exports docTR's pretrained Apache-2.0 weights: this is how the shipped
src/ocr_engine/models/det.onnx and rec.onnx were made. INT8 versions: training/quantize.py.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from doctr.models import detection, recognition
from doctr.models.preprocessor import PreProcessor
from doctr.models.utils import export_model_to_onnx

from training.data import PRETRAINED_REC, ROOT

DET_ARCH, REC_ARCH = "db_mobilenet_v3_large", "crnn_mobilenet_v3_large"


def _set_meta(path: Path, meta: dict) -> None:
    m = onnx.load(str(path))
    del m.metadata_props[:]
    for k, v in meta.items():
        p = m.metadata_props.add()
        p.key, p.value = k, json.dumps(v)
    onnx.checker.check_model(m)
    onnx.save(m, str(path))


def export(
    name: str, model: torch.nn.Module, shape: tuple[int, ...], out: Path, meta: dict
) -> Path:
    model = model.eval()
    dummy = torch.rand((1, *shape))
    tmp = export_model_to_onnx(
        model,
        str(out / name),
        dummy,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    path = out / f"{name}.onnx"
    if Path(tmp).resolve() != path.resolve():
        Path(tmp).replace(path)
    _set_meta(path, meta)
    return path


def load_rec(arch: str, ckpt: Path | None) -> torch.nn.Module:
    """docTR recognizer: pretrained weights, or a fine-tuned state_dict from train.py."""
    rec = recognition.__dict__[arch](pretrained=ckpt is None, exportable=True)
    if ckpt:
        rec.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return rec.eval()


def _repo_path(p) -> str:
    p = Path(p).resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.name


def export_rec(rec: torch.nn.Module, arch: str, ckpt: Path | None, out: Path) -> Path:
    """rec.onnx with the preprocessing constants the engine reads (pad side, mean/std, blank index)."""
    meta = {
        "arch": arch,
        "mean": rec.cfg["mean"],
        "std": rec.cfg["std"],
        "input_shape": rec.cfg["input_shape"],
        "symmetric_pad": False,
        "vocab": rec.cfg["vocab"],
        "blank_index": len(rec.cfg["vocab"]),
        # repo-relative: no machine path in a file that may ship
        "weights": _repo_path(ckpt) if ckpt else "docTR pretrained",
    }
    return export("rec", rec, rec.cfg["input_shape"], out, meta)


def parity(model: torch.nn.Module, path: Path, x: torch.Tensor) -> float:
    with torch.inference_mode():
        ref = model(x)["logits"] if isinstance(model(x), dict) else model(x)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input": x.numpy()})[0]
    return float(np.abs(ref.numpy() - got).max())


def _render(text: str, hw: tuple[int, int], fg, bg, scale: float) -> np.ndarray:
    img = np.full((*hw, 3), bg, np.uint8)
    cv2.putText(img, text, (4, hw[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 2, cv2.LINE_AA)
    return img


def write_golden(det: torch.nn.Module, rec: torch.nn.Module, out: Path) -> None:
    """Reference outputs from docTR's own PreProcessor + torch model, for tests/test_engine.py.

    Inputs are exactly model-sized, so no resize differs between cv2 and torchvision: any channel
    swap or normalisation error in the engine shows up in the logits. Coloured
    text on coloured backgrounds, because mean/std are nearly equal across channels.
    """
    crops = [
        _render("INVOICE", (32, 128), (220, 30, 30), (30, 40, 200), 0.7),  # red on blue
        _render("2026", (32, 128), (20, 150, 40), (250, 250, 250), 0.9),
        _render("Total", (32, 128), (255, 255, 255), (0, 0, 0), 0.9),
        _render("ABC", (32, 128), (30, 40, 200), (240, 200, 40), 0.9),  # blue on yellow
    ]
    page = np.full((1024, 1024, 3), (245, 240, 230), np.uint8)
    for k, (text, fg) in enumerate(
        [
            ("Invoice 2026-0457", (200, 20, 20)),
            ("Total 1,250.00", (20, 20, 160)),
            ("PAID", (0, 120, 0)),
        ]
    ):
        cv2.putText(
            page, text, (80, 200 + 220 * k), cv2.FONT_HERSHEY_SIMPLEX, 2.0, fg, 4, cv2.LINE_AA
        )
    # Padded cases, still with no resize: a 32x64 crop is padded on the right only; a 600x1024
    # page is centred with 212 rows above and below. Its frame is black so the engine's
    # border-colour fill equals docTR's zero padding.
    crop_pad = _render("PAY", (32, 64), (240, 200, 40), (120, 20, 120), 0.8)
    page_pad = np.zeros((600, 1024, 3), np.uint8)
    page_pad[8:-8, 8:-8] = (235, 245, 250)
    for k, text in enumerate(["Amount due", "INR 4,200"]):
        cv2.putText(
            page_pad, text, (90, 220 + 200 * k), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (40, 40, 40), 4
        )
    with torch.inference_mode():
        rp = PreProcessor(
            (32, 128),
            8,
            mean=rec.cfg["mean"],
            std=rec.cfg["std"],
            preserve_aspect_ratio=True,
            symmetric_pad=False,
        )
        rl = rec(rp(crops)[0])
        rl = rl["logits"] if isinstance(rl, dict) else rl
        rlp = rec(rp([crop_pad])[0])
        rlp = rlp["logits"] if isinstance(rlp, dict) else rlp
        dp = PreProcessor(
            (1024, 1024),
            1,
            mean=det.cfg["mean"],
            std=det.cfg["std"],
            preserve_aspect_ratio=True,
            symmetric_pad=True,
        )
        dl = det(dp([page])[0])
        dl = dl["logits"] if isinstance(dl, dict) else dl
        dlp = det(dp([page_pad])[0])
        dlp = dlp["logits"] if isinstance(dlp, dict) else dlp
    prob = torch.sigmoid(dl)[0, 0].numpy()[::4, ::4]
    prob_pad = torch.sigmoid(dlp)[0, 0].numpy()[::4, ::4]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "parity.npz",
        rec_x=np.stack(crops),
        rec_logits=rl.numpy(),
        det_x=page,
        det_prob=prob.astype(np.float16),
        rec_pad_x=crop_pad,
        rec_pad_logits=rlp.numpy(),
        det_pad_x=page_pad,
        det_pad_prob=prob_pad.astype(np.float16),
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--rec-ckpt", type=Path, help="fine-tuned recognizer state_dict (default: pretrained)"
    )
    ap.add_argument("--rec-arch", default=REC_ARCH)
    ap.add_argument("--out", type=Path, default=ROOT / "src" / "ocr_engine" / "models")
    ap.add_argument(
        "--golden-only", action="store_true", help="only rewrite tests/golden/parity.npz"
    )
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    det = detection.__dict__[DET_ARCH](pretrained=True, exportable=True)
    rec = load_rec(args.rec_arch, args.rec_ckpt)

    if args.golden_only:
        write_golden(det.eval(), rec.eval(), ROOT / "tests" / "golden")
        return

    dmeta = {
        "arch": DET_ARCH,
        "mean": det.cfg["mean"],
        "std": det.cfg["std"],
        "input_shape": det.cfg["input_shape"],
        "symmetric_pad": True,
        "bin_thresh": 0.3,
        "box_thresh": 0.1,
        "unclip_ratio": 1.5,
        "output": "logits (apply sigmoid)",
    }
    dpath = export("det", det, det.cfg["input_shape"], args.out, dmeta)
    rpath = export_rec(rec, args.rec_arch, args.rec_ckpt, args.out)

    xd = torch.rand((2, *det.cfg["input_shape"]))
    xr = torch.rand((16, *rec.cfg["input_shape"]))
    report = {"det_max_abs": parity(det, dpath, xd), "rec_max_abs": parity(rec, rpath, xr)}
    with torch.inference_mode():
        rl = rec(xr)
        rl = rl["logits"] if isinstance(rl, dict) else rl
    assert rl.shape[-1] == len(rec.cfg["vocab"]) + 1, "blank must be the last index"
    report["rec_timesteps"] = int(rl.shape[1])
    report["sizes_mb"] = {p.name: round(p.stat().st_size / 2**20, 1) for p in (dpath, rpath)}
    print(json.dumps(report, indent=2))
    assert report["det_max_abs"] <= 1e-3 and report["rec_max_abs"] <= 1e-3, "export parity failed"
    # the parity report and the golden follow the shipped weights only, never a side export
    if args.out.resolve() == (ROOT / "src" / "ocr_engine" / "models").resolve():
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results" / "export_parity.json").write_text(json.dumps(report, indent=2))
        write_golden(det, rec, ROOT / "tests" / "golden")
    # keep the pretrained mobilenet (zero-shot gates + ship-rule fallback); never another arch under its name
    if args.rec_ckpt is None and args.rec_arch == REC_ARCH:
        PRETRAINED_REC.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rpath, PRETRAINED_REC)
    from training import ledger

    ledger.sync()


if __name__ == "__main__":
    main()
