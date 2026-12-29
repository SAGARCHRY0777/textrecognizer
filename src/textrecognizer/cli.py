"""textrecognizer IMAGE [IMAGE ...] -> <stem>_text.json and <stem>_redacted.png next to each input.

Exit codes: 0 all images done, 1 at least one image failed or the models could not load,
2 bad arguments.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

from ocr_engine import EngineConfig, OCREngine, decode, encode_png

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="textrecognizer", description=__doc__.splitlines()[0])
    p.add_argument(
        "images", nargs="+", type=Path, help="input image(s); PNG per spec, JPEG accepted"
    )
    p.add_argument("--out-dir", type=Path, help="write outputs here instead of next to each input")
    p.add_argument("--grayscale", action="store_true", help="preprocess: convert to grayscale")
    p.add_argument("--sharpen", action="store_true", help="preprocess: unsharp mask")
    p.add_argument(
        "--max-side",
        type=int,
        default=EngineConfig().max_side,
        help="preprocess: downscale cap (px)",
    )
    p.add_argument(
        "--threads", type=int, help="CPU threads (default: ONNX Runtime default or OCR_THREADS)"
    )
    p.add_argument(
        "--precision",
        type=str.lower,
        choices=["fp32", "int8"],
        help="default fp32 (or OCR_PRECISION); int8 needs det_int8.onnx and rec_int8.onnx, built by "
        "training/quantize.py and not bundled",
    )
    p.add_argument("--models", type=Path, help="directory with det.onnx and rec.onnx")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # a non-UTF-8 console must not fail a finished image
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    args = build_parser().parse_args(argv)
    try:
        config = EngineConfig(
            grayscale=args.grayscale,
            sharpen=args.sharpen,
            max_side=args.max_side,
            threads=args.threads,
            precision=args.precision,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    # One file named twice (in any spelling) is processed once.
    unique = {p.resolve(): p for p in reversed(args.images)}
    inputs = [p for p in args.images if unique.get(p.resolve()) is p]
    outputs = {p: (args.out_dir or p.parent) / p.stem for p in inputs}
    # Keys are case-folded: on Windows and macOS "Scan" and "scan" are the same file.
    seen: dict[str, Path] = {}
    written: dict[str, Path] = {}
    for p, stem in outputs.items():
        key = str(stem.resolve()).casefold()
        if key in seen:
            print(f"error: {seen[key]} and {p} would write the same outputs", file=sys.stderr)
            return 2
        seen[key] = p
        written.update({f"{key}_text.json": p, f"{key}_redacted.png": p})
    for p in outputs:
        if (src := written.get(str(p.resolve()).casefold())) is not None:
            print(f"error: {p} would be overwritten by the outputs of {src}", file=sys.stderr)
            return 2
    try:
        engine = OCREngine.load(args.models, config)
    except Exception as e:  # missing models, bad OCR_THREADS / OCR_PRECISION, ORT load failure
        print(f"error: {e}", file=sys.stderr)
        return 1
    failed = 0
    for path, stem in outputs.items():
        try:
            data = path.read_bytes()
            if not data.startswith(PNG_SIGNATURE):
                print(f"warning: {path.name} is not a PNG; the spec expects PNG", file=sys.stderr)
            words, redacted = engine.process(decode(data))
            stem.parent.mkdir(parents=True, exist_ok=True)
            json_path = stem.with_name(f"{stem.name}_text.json")
            png_path = stem.with_name(f"{stem.name}_redacted.png")
            text, png = (
                json.dumps([w.to_json() for w in words], indent=2, ensure_ascii=False),
                encode_png(redacted),
            )
            try:
                json_path.write_text(text, encoding="utf-8")
                png_path.write_bytes(png)
            except OSError:  # never leave a new JSON beside an old, half-written or missing image
                for out in (json_path, png_path):
                    with contextlib.suppress(OSError):  # keep the original error, not this one
                        out.unlink(missing_ok=True)
                raise
        except Exception as e:  # one bad image must not stop the batch; exit code still says so
            failed += 1
            print(f"error: {path}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        print(f"{path.name}: {len(words)} words -> {json_path.name}, {png_path.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
