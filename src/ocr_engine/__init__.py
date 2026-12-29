"""Core OCR + redaction engine. Depends only on numpy, onnxruntime and OpenCV."""

from .engine import EngineConfig, OCREngine, Word
from .image_io import decode, encode_png

__all__ = ["EngineConfig", "OCREngine", "Word", "decode", "encode_png"]
