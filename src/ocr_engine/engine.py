"""OCREngine: detection -> recognition -> words, and inpainting-based redaction with a verify loop."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .detector import TILE_ASPECT, Detector, ProbMap
from .preprocess import crop, scale, sharpen, to_grayscale
from .recognizer import Recognizer, similarity
from .redact import fill_regions, inpaint_regions

MODEL_DIR = Path(__file__).parent / "models"


@dataclass(frozen=True, slots=True)
class Word:
    word: str
    bounding_box: tuple[
        int, int, int, int
    ]  # top, left, bottom, right (pixels; bottom/right exclusive)
    confidence: float = field(default=1.0, compare=False)

    def to_json(self) -> dict:
        """Spec output: only `word` and `bounding_box`."""
        return {"word": self.word, "bounding_box": list(self.bounding_box)}


@dataclass(frozen=True, slots=True)
class EngineConfig:
    grayscale: bool = False  # spec step; off by default (results/experiments/preproc_ablation.json)
    sharpen: bool = False  # spec step; off by default (same ablation)
    max_side: int = 4096  # scaling step: longer pages are downscaled first (tiled ones by width)
    bin_thresh: float = 0.3  # DB thresholds for the OCR output
    box_thresh: float = 0.1
    redact_bin_thresh: float = 0.2  # lower: redaction should over-cover, never under-cover
    redact_box_thresh: float = 0.05
    tau: float = (
        0.9  # min recognition confidence for a JSON word: max CORD dev word F1 (results/tau.json)
    )
    crop_pad: float = 0.1  # crop padding, fraction of box height (IIIT crops are tight)
    verify_passes: int = 2
    threads: int | None = None  # None: ORT default, or the OCR_THREADS env var
    precision: str | None = None  # "fp32" (default) | "int8"; or the OCR_PRECISION env var

    def __post_init__(self):
        if self.max_side < 32:
            raise ValueError(f"max_side must be at least 32, got {self.max_side}")
        if self.threads is not None and (
            isinstance(self.threads, bool) or not isinstance(self.threads, int) or self.threads < 1
        ):
            raise ValueError(f"threads must be a positive integer, got {self.threads}")
        if self.verify_passes < 0:
            raise ValueError(f"verify_passes must be >= 0, got {self.verify_passes}")


def _env_threads() -> int | None:
    raw = os.environ.get("OCR_THREADS", "").strip()
    if not raw:
        return None
    if not raw.isdecimal() or int(raw) < 1:
        raise ValueError(f"OCR_THREADS must be a positive integer, got {raw!r}")
    return int(raw)


def _session_options(threads: int | None) -> ort.SessionOptions:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL  # at load: CPU-specific
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # Two sessions (detector, recognizer) run back to back: with spinning on, the idle pool keeps
    # burning cores and the next session's run waits on them (audit 5: verify's detector run took
    # 443 ms vs 167 ms with spinning off; invoice page 853 -> 405 ms).
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if threads:  # leaving it unset keeps ORT's default pool and thread affinity
        so.intra_op_num_threads = threads
    return so


def _near_any(text: str, originals: set[str]) -> bool:
    """similarity(text, o) >= 0.8 for some o in `originals` (already lower-cased).

    Pairs whose lengths alone rule 0.8 out are skipped, so a dense page costs a length check per
    pair, not an edit distance.
    """
    t = text.lower()
    if t in originals:
        return True
    return any(
        abs(len(t) - len(o)) <= 0.2 * max(len(t), len(o)) and similarity(t, o) >= 0.8
        for o in originals
    )


def _reading_order(boxes: np.ndarray) -> np.ndarray:
    """Indices sorted into lines (top to bottom), each line left to right."""
    if len(boxes) == 0:
        return np.zeros(0, int)
    yc, h = (boxes[:, 1] + boxes[:, 3]) / 2, boxes[:, 3] - boxes[:, 1]
    order, lines = np.argsort(yc), []
    for i in order:
        if lines and abs(yc[i] - yc[lines[-1][0]]) < 0.5 * min(h[i], h[lines[-1][0]]):
            lines[-1].append(i)
        else:
            lines.append([i])
    return np.array([i for line in lines for i in sorted(line, key=lambda j: boxes[j, 0])])


class OCREngine:
    def __init__(self, detector: Detector, recognizer: Recognizer, config: EngineConfig):
        self.det, self.rec, self.config = detector, recognizer, config

    @classmethod
    def load(
        cls, model_dir: str | Path | None = None, config: EngineConfig | None = None
    ) -> OCREngine:
        config = config or EngineConfig()
        model_dir = Path(model_dir) if model_dir else MODEL_DIR
        threads = config.threads or _env_threads()
        cpus = os.cpu_count() or 1
        if threads and threads > cpus:  # ORT allocates every thread up front: 99999 exhausts memory
            raise ValueError(f"threads must be at most the {cpus} logical CPUs, got {threads}")
        raw = config.precision or os.environ.get("OCR_PRECISION", "")
        precision = raw.strip().lower() or "fp32"  # blank means default, as for OCR_THREADS
        if precision not in ("fp32", "int8"):
            raise ValueError(f"precision must be fp32 or int8, got {raw!r}")
        suffix = "_int8" if precision == "int8" else ""
        paths = [model_dir / f"{n}{suffix}.onnx" for n in ("det", "rec")]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"model files missing: {missing}")
        so = _session_options(threads)
        models = []
        for kind, path in zip((Detector, Recognizer), paths, strict=True):
            try:
                models.append(kind(str(path), so))
            except KeyError as e:  # e.g. det and rec swapped: the other model's metadata
                raise ValueError(
                    f"{path.name} has no {e} metadata: not a {kind.__name__.lower()} exported by"
                    " training.export (are det and rec swapped?)"
                ) from e
        return cls(*models, config)

    # ---- internals ----
    def _view(self, rgb: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
        """Working image for the models (optional downscale, grayscale, sharpen) and its (fy, fx)."""
        img = scale(rgb, self.config.max_side, TILE_ASPECT)
        if self.config.grayscale:
            img = to_grayscale(img)
        if self.config.sharpen:
            img = sharpen(img)
        return img, (img.shape[0] / rgb.shape[0], img.shape[1] / rgb.shape[1])

    @staticmethod
    def _to_original(boxes: np.ndarray, f: tuple[float, float], hw: tuple[int, int]) -> np.ndarray:
        """Working-image float boxes -> original-image int boxes (floor top/left, ceil bottom/right)."""
        h, w = hw
        fy, fx = f
        out = np.empty((len(boxes), 4), np.int64)
        for k, (x0, y0, x1, y1) in enumerate(boxes[:, :4] / [fx, fy, fx, fy]):
            out[k] = (
                max(0, math.floor(x0)),
                max(0, math.floor(y0)),
                min(w, math.ceil(x1)),
                min(h, math.ceil(y1)),
            )
        return out[(out[:, 2] > out[:, 0]) & (out[:, 3] > out[:, 1])]

    def _read(self, img: np.ndarray, boxes: np.ndarray) -> list[tuple[str, float]]:
        return self.rec.recognize([crop(img, *b, self.config.crop_pad) for b in boxes[:, :4]])

    def _words(self, img: np.ndarray, pm: ProbMap, f, hw: tuple[int, int]) -> list[Word]:
        """Every non-empty read, whatever its confidence: redaction verifies against all of them."""
        boxes = self.det.boxes(pm, self.config.bin_thresh, self.config.box_thresh)
        boxes = boxes[_reading_order(boxes)]
        texts = self._read(img, boxes)
        words = []
        for (x0, y0, x1, y1), (text, conf) in zip(
            self._to_original(boxes, f, hw), texts, strict=True
        ):
            if text.strip():
                words.append(Word(text, (int(y0), int(x0), int(y1), int(x1)), conf))
        return words

    def _residual(
        self, rgb: np.ndarray, originals: set[str], max_scale: float | None = None
    ) -> np.ndarray:
        """Boxes (original coords) that still read as text after redaction.

        Re-detected at the (lower) redaction thresholds and at the scale detection used
        (`max_scale`), so verification is at least as sensitive as masking and costs one detector
        run. A read is residual if it has >= 2 alphanumerics and is either confident (>= 0.5) or
        close to a word read before redaction (`originals`, lower-case; similarity >= 0.8).
        """
        img, f = self._view(rgb)
        pm = self.det.prob_map(img, max_scale)
        boxes = self.det.boxes(pm, self.config.redact_bin_thresh, self.config.redact_box_thresh)
        keep = []
        for i, (t, c) in enumerate(self._read(img, boxes)):
            if sum(ch.isalnum() for ch in t) < 2:
                continue
            if c >= 0.5 or _near_any(t, originals):
                keep.append(i)
        return self._to_original(boxes[keep], f, rgb.shape[:2])

    def _redact(self, rgb: np.ndarray, pm: ProbMap, f, words: list[Word]) -> np.ndarray:
        originals = {w.word.lower() for w in words if sum(ch.isalnum() for ch in w.word) >= 2}
        boxes = self.det.boxes(pm, self.config.redact_bin_thresh, self.config.redact_box_thresh)
        out = inpaint_regions(rgb, self._to_original(boxes, f, rgb.shape[:2]))
        for _ in range(self.config.verify_passes):
            residual = self._residual(out, originals, pm.max_scale)
            if len(residual) == 0:
                return out
            out = inpaint_regions(out, residual, full_box=True)
        residual = self._residual(out, originals, pm.max_scale)
        return fill_regions(out, residual) if len(residual) else out

    # ---- public API ----
    def run(self, rgb: np.ndarray) -> list[Word]:
        """OCR: words in reading order with [top, left, bottom, right] boxes in input pixels."""
        img, f = self._view(rgb)
        return self._json(self._words(img, self.det.prob_map(img), f, rgb.shape[:2]))

    def _json(self, words: list[Word]) -> list[Word]:
        """The JSON keeps a word only at confidence >= tau; redaction never sees this cut."""
        return [w for w in words if w.confidence >= self.config.tau]

    def redact(self, rgb: np.ndarray) -> np.ndarray:
        """Same-size RGB image with detected text removed by inpainting (verified, fill fallback)."""
        return self.process(rgb)[1]

    def process(self, rgb: np.ndarray) -> tuple[list[Word], np.ndarray]:
        """run() and redact() sharing one detector pass."""
        img, f = self._view(rgb)
        pm = self.det.prob_map(img)
        words = self._words(img, pm, f, rgb.shape[:2])
        return self._json(words), self._redact(rgb, pm, f, words)
