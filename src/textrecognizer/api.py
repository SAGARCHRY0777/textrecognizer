"""HTTP interface to the engine (FastAPI). Imports ocr_engine; the engine never imports this.

    uvicorn textrecognizer.api:app --workers 1      # then open http://127.0.0.1:8000/

    POST /v1/ocr     multipart field "file" (PNG) -> [{"word", "bounding_box": [top, left, bottom, right]}]
    POST /v1/redact  multipart field "file" (PNG) -> the same PNG with its text removed
    POST /v1/steps   multipart field "file" (PNG) -> the step before the JSON: every box the detector
                     found that some recognizer reads as text, and what each loaded recognizer reads
                     in it, with its confidence (the JSON keeps a read at confidence >= tau). The
                     server's own recognizer comes first; OCR_COMPARE adds more, which read the same
                     boxes
    GET  /health     200 {"status": "ok"}; uvicorn serves nothing until the models are loaded
    GET  /v1/usage   CPU seconds, wall clock and memory of this server process (the page polls it)
    GET  /           a small page to try the endpoints in a browser; /docs is the OpenAPI UI

/v1/ocr is the assignment's contract and never changes; /v1/steps is for looking inside. Every POST
route adds `Server-Timing: engine;dur=<ms>, cpu;dur=<ms>`: wall and process CPU time of
the engine call, measured inside the lock, so time spent waiting for it is left out.

Errors: 415 not a PNG, 413 body over 10 MiB, 400 unreadable PNG or over 50 MP, 422 no file field.
Environment: OCR_MODELS (folder with det.onnx + rec.onnx), OCR_THREADS, OCR_PRECISION, and
OCR_COMPARE: folders holding a rec.onnx each (separated by os.pathsep), loaded for /v1/steps only.

One engine per process, loaded at startup. A lock lets one request use it at a time, so ONNX
Runtime's thread pool is never oversubscribed: scale with more processes or containers, each with
--workers 1. The engine endpoints are plain `def` (FastAPI runs them in its thread pool); /health and
/v1/usage are `async def`, so they answer even while every worker thread waits for the lock.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import math
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response

from ocr_engine import OCREngine, decode, encode_png
from ocr_engine.engine import MODEL_DIR, _env_threads, _reading_order, _session_options
from ocr_engine.recognizer import Recognizer

MAX_BODY = 10 * 2**20
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
LOCK = threading.Lock()
STATE: dict[str, OCREngine] = {}
# The demo page polls /v1/usage up to four times a second: keep those lines out of the access log.
logging.getLogger("uvicorn.access").addFilter(lambda r: "/v1/usage" not in r.getMessage())


@dataclass
class WordBox:
    word: str
    bounding_box: list[int]  # [top, left, bottom, right], pixels of the input image


@dataclass
class StepModel:
    rec: str  # first 8 hex digits of the rec.onnx file's sha256: which recognizer this is
    seconds: float  # its time to read every box of this image


@dataclass
class StepRead:
    word: str  # "" if this recognizer reads nothing in the box
    confidence: float  # 0-1, cut (not rounded) to 3 decimals; the JSON keeps word if >= tau


@dataclass
class StepBox:
    bounding_box: list[int]  # [top, left, bottom, right], pixels of the input image
    reads: list[StepRead]  # one per model, in the order of Steps.models


@dataclass
class Steps:
    tau: float
    models: list[StepModel]  # the server's own recognizer first: /v1/ocr is its reads >= tau
    boxes: list[StepBox]  # every box some recognizer reads as text, in reading order


@dataclass
class Usage:
    cpu_seconds: float  # CPU time of every thread of this process since it started
    seconds: float  # a wall clock; CPU seconds / seconds between two calls = cores in use
    logical_cores: int
    memory_mb: float | None  # working set now, MiB (None on macOS)
    peak_memory_mb: float  # largest working set since the process started, MiB


class _Counters(ctypes.Structure):  # Windows PROCESS_MEMORY_COUNTERS
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
        (name, ctypes.c_size_t)
        for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
        )
    ]  # fmt: skip


def _proc_status_mb(text: str) -> tuple[float, float]:
    """(now, peak) resident memory in MiB from Linux /proc/self/status (VmRSS, VmHWM, in kB)."""
    kb = {}
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key in ("VmRSS", "VmHWM"):
            kb[key] = int(value.split()[0])
    return kb["VmRSS"] / 1024, kb["VmHWM"] / 1024


def _memory_mb() -> tuple[float | None, float]:
    """(now, peak) working set of this process in MiB, as training/benchmark.py reports it, with
    the standard library only (psutil is not a runtime dependency). macOS gives the peak only."""
    if sys.platform == "win32":
        c = _Counters(cb=ctypes.sizeof(_Counters))
        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        if not psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(kernel32.GetCurrentProcess()), ctypes.byref(c), c.cb
        ):
            raise ctypes.WinError()
        return c.WorkingSetSize / 2**20, c.PeakWorkingSetSize / 2**20
    if sys.platform.startswith("linux"):
        return _proc_status_mb(Path("/proc/self/status").read_text())
    import resource  # macOS: ru_maxrss is in bytes

    return None, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def _sha8(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]


def _recognizers(eng: OCREngine) -> list[tuple[str, Recognizer]]:
    """(sha8, recognizer): the engine's own, then one per OCR_COMPARE folder, in its order."""
    own = Path(os.environ.get("OCR_MODELS") or MODEL_DIR)
    int8 = os.environ.get("OCR_PRECISION", "").strip().lower() == "int8"
    out = [(_sha8(own / ("rec_int8.onnx" if int8 else "rec.onnx")), eng.rec)]
    for folder in filter(None, os.environ.get("OCR_COMPARE", "").split(os.pathsep)):
        path = Path(folder) / "rec.onnx"
        if not path.exists():  # a wrong folder stops the server instead of vanishing from the page
            raise FileNotFoundError(f"OCR_COMPARE: no rec.onnx in {folder}")
        # OCR_THREADS as the engine's own sessions (load() has already checked it)
        out.append((_sha8(path), Recognizer(str(path), _session_options(_env_threads()))))
    return out


@asynccontextmanager
async def lifespan(_: FastAPI):
    STATE["engine"] = OCREngine.load(os.environ.get("OCR_MODELS") or None)
    STATE["recognizers"] = _recognizers(STATE["engine"])
    yield
    STATE.clear()


try:
    VERSION = version("textrecognizer")
except PackageNotFoundError:  # run from a source checkout without `pip install .`
    VERSION = "0+source"

app = FastAPI(
    title="textrecognizer",
    version=VERSION,
    description="CPU OCR and text removal by inpainting. Upload a PNG as the `file` field.",
    lifespan=lifespan,
    max_body_size=MAX_BODY,  # FastAPI answers 413 itself, before the body is read into memory
)


ERRORS = {
    400: {"description": "unreadable PNG, or more than 50 megapixels"},
    413: {"description": "request body over 10 MiB"},
    415: {"description": "not a PNG"},
}


def _png(file: UploadFile) -> bytes:
    data = file.file.read()
    if not data.startswith(PNG_SIGNATURE):
        raise HTTPException(415, "send a PNG image in the multipart field 'file'")
    return data


def _locked(work):
    """Run work() with the engine to itself; return its result and a Server-Timing value."""
    with LOCK:
        wall, cpu = time.perf_counter(), time.process_time()
        out = work()
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    return out, f"engine;dur={1000 * wall:.1f}, cpu;dur={1000 * cpu:.1f}"


def _image(data: bytes) -> np.ndarray:
    """Decode under the lock: queued requests then hold at most 10 MiB of PNG bytes each, not the
    decoded pixels (a 0.2 MB PNG can decode to 140 MB)."""
    try:
        return decode(data)
    except ValueError as e:  # corrupt, truncated, or more pixels than the engine accepts
        raise HTTPException(400, f"unreadable PNG: {e}") from None


@app.post(
    "/v1/ocr", response_model=list[WordBox], responses=ERRORS, summary="Words and their boxes"
)
def ocr(file: UploadFile, response: Response) -> list[dict]:
    data = _png(file)
    words, timing = _locked(lambda: STATE["engine"].run(_image(data)))
    response.headers["Server-Timing"] = timing
    return [w.to_json() for w in words]


@app.post(
    "/v1/redact",
    response_class=Response,
    responses={
        200: {"content": {"image/png": {}}, "description": "the image without visible text"},
        **ERRORS,
    },
    summary="Same image with the text inpainted away",
)
def redact(file: UploadFile) -> Response:
    data = _png(file)
    red, timing = _locked(lambda: STATE["engine"].redact(_image(data)))
    return Response(encode_png(red), media_type="image/png", headers={"Server-Timing": timing})


def _step_read(text: str, confidence: float) -> StepRead:
    if not text.strip():  # OCREngine._words drops these reads, so the JSON never has them
        return StepRead("", 0.0)
    # cut down, so a confidence just under tau never shows as 0.900 beside "below tau"
    return StepRead(text, math.floor(confidence * 1000) / 1000)


def _steps(eng: OCREngine, recognizers: list[tuple[str, Recognizer]], rgb: np.ndarray) -> Steps:
    """The engine's own steps, called as OCREngine._words() calls them (scripts/make_doc_figures.py
    makes the same calls), once per recognizer on one detector pass, so every recognizer reads
    the same boxes. Reads are matched to boxes by position, so two equal boxes keep their own
    reads. Reading them here leaves the engine, and every number measured on it, unchanged."""
    cfg, hw = eng.config, rgb.shape[:2]
    img, f = eng._view(rgb)
    pm = eng.det.prob_map(img)
    boxes = eng.det.boxes(pm, cfg.bin_thresh, cfg.box_thresh)
    boxes = boxes[_reading_order(boxes)]  # the order _words reads them in
    models, columns = [], []
    for sha8, rec in recognizers:
        t = time.perf_counter()
        texts = OCREngine(eng.det, rec, cfg)._read(img, boxes)
        models.append(StepModel(sha8, round(time.perf_counter() - t, 3)))
        columns.append([_step_read(text, conf) for text, conf in texts])
    rows = zip(eng._to_original(boxes, f, hw), zip(*columns, strict=True), strict=True)
    return Steps(
        cfg.tau,
        models,
        [
            StepBox([int(y0), int(x0), int(y1), int(x1)], list(reads))
            for (x0, y0, x1, y1), reads in rows
            if any(r.word for r in reads)  # a box nobody reads as text is left out
        ],
    )


@app.post(
    "/v1/steps",
    response_model=Steps,
    responses=ERRORS,
    summary="Inside the engine: every box, its read and confidence",
)
def steps(file: UploadFile, response: Response) -> Steps:
    data = _png(file)
    out, timing = _locked(lambda: _steps(STATE["engine"], STATE["recognizers"], _image(data)))
    response.headers["Server-Timing"] = timing
    return out


@app.get("/health")
async def health() -> JSONResponse:
    ok = "engine" in STATE
    return JSONResponse({"status": "ok" if ok else "loading"}, status_code=200 if ok else 503)


@app.get("/v1/usage", response_model=Usage, summary="CPU and memory used by this server process")
async def usage() -> Usage:
    now, peak = _memory_mb()
    return Usage(time.process_time(), time.perf_counter(), os.cpu_count() or 1, now, peak)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def page() -> str:
    return files("textrecognizer").joinpath("demo.html").read_text(encoding="utf-8")
