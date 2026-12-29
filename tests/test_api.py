"""FastAPI service contract: spec JSON, PNG out, 413/415/400/422, /health and /v1/usage
answering while the engine is busy, the CPU and memory figures, the intermediate steps of
/v1/steps, and a demo page that loads nothing from the network."""

import os
import re
import threading
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.conftest import ROOT, SAMPLES, needs_examples
from textrecognizer import api


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:  # `with` runs the lifespan, which loads the engine
        yield c


@pytest.fixture(scope="module")
def invoice_png():
    return (SAMPLES / "synthetic_invoice.png").read_bytes()


def post(client, path, data, name="x.png"):
    return client.post(path, files={"file": (name, data, "image/png")})


def test_ocr_returns_only_the_spec_fields(client, invoice_png):
    r = post(client, "/v1/ocr", invoice_png)
    assert r.status_code == 200 and r.headers["content-type"] == "application/json"
    h, w = cv2.imdecode(np.frombuffer(invoice_png, np.uint8), cv2.IMREAD_COLOR).shape[:2]
    words = r.json()
    assert len(words) >= 20 and "INVOICE" in {x["word"] for x in words}
    for x in words:
        assert set(x) == {"word", "bounding_box"}
        top, left, bottom, right = x["bounding_box"]
        assert all(isinstance(v, int) for v in x["bounding_box"])
        assert 0 <= top < bottom <= h and 0 <= left < right <= w


def test_redact_returns_a_three_channel_png_with_no_readable_word(client, invoice_png, reader):
    r = post(client, "/v1/redact", invoice_png)
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    out = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_UNCHANGED)
    src = cv2.imdecode(np.frombuffer(invoice_png, np.uint8), cv2.IMREAD_COLOR)
    assert out.shape == src.shape and out.shape[2] == 3
    left = [w.word for w in reader.run(out[..., ::-1]) if sum(c.isalnum() for c in w.word) >= 3]
    assert left == []


@pytest.mark.parametrize(
    "data", [cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes(), b"just text"]
)
@pytest.mark.parametrize("path", ["/v1/ocr", "/v1/steps"])
def test_anything_but_png_is_415(client, data, path):
    assert post(client, path, data).status_code == 415


def test_body_over_10_mib_is_413(client):
    big = b"\x89PNG\r\n\x1a\n" + b"\0" * api.MAX_BODY
    assert post(client, "/v1/redact", big).status_code == 413


def test_corrupt_png_is_400_with_the_reason(client, invoice_png):
    r = post(client, "/v1/ocr", invoice_png[:200])
    assert r.status_code == 400 and "unreadable PNG" in r.json()["detail"]


def test_missing_file_field_is_422(client):
    assert client.post("/v1/ocr").status_code == 422


class _WatchedLock:
    """api.LOCK stand-in that says when a request has reached it."""

    def __init__(self):
        self.lock, self.reached = threading.Lock(), threading.Event()

    def __enter__(self):
        self.reached.set()
        self.lock.acquire()

    def __exit__(self, *exc):
        self.lock.release()

    def locked(self):
        return self.lock.locked()


def test_health_answers_while_the_engine_is_busy(client, invoice_png, monkeypatch):
    """The lock is held as if a long page were being processed: an OCR request reaches it and waits,
    /health still answers at once, and the waiting request completes once the lock is free."""
    lock, result = _WatchedLock(), {}
    monkeypatch.setattr(api, "LOCK", lock)
    with lock.lock:
        t = threading.Thread(target=lambda: result.update(r=post(client, "/v1/ocr", invoice_png)))
        t.start()
        assert lock.reached.wait(30)  # the request is waiting for the engine
        start = time.perf_counter()
        health = client.get("/health")
        assert health.status_code == 200 and health.json() == {"status": "ok"}
        assert client.get("/v1/usage").status_code == 200  # the page's CPU meter keeps moving
        assert time.perf_counter() - start < 2 and "r" not in result
    t.join(timeout=60)
    assert result["r"].status_code == 200


def test_png_is_decoded_only_once_the_engine_is_free(client, invoice_png, monkeypatch):
    # queued requests hold PNG bytes (<= 10 MiB), not decoded pixels (a 0.2 MB PNG can be 140 MB)
    seen, real = [], api.decode
    monkeypatch.setattr(api, "decode", lambda b: seen.append(api.LOCK.locked()) or real(b))
    assert post(client, "/v1/ocr", invoice_png).status_code == 200 and seen == [True]


def test_demo_page_loads_nothing_from_the_network(client):
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    for route in ("/v1/ocr", "/v1/steps", "/v1/usage"):
        assert route in r.text
    assert "http://" not in r.text and "https://" not in r.text


def test_demo_page_shows_the_boxes_not_the_text_removed_image(client):
    # the page reads words and draws boxes; the text-removed PNG is the CLI's and /v1/redact's
    assert "redact" not in client.get("/").text.lower()


@pytest.mark.parametrize("path", ["/v1/ocr", "/v1/redact", "/v1/steps"])
def test_engine_routes_report_wall_and_cpu_time(client, invoice_png, path):
    timing = post(client, path, invoice_png).headers["server-timing"]
    found = dict(re.findall(r"(\w+);dur=([\d.]+)", timing))
    assert set(found) == {"engine", "cpu"} and float(found["engine"]) > 0
    assert float(found["cpu"]) > 0


def test_usage_reports_this_process_cpu_and_memory(client, invoice_png):
    before = client.get("/v1/usage").json()
    post(client, "/v1/ocr", invoice_png)
    after = client.get("/v1/usage").json()
    assert after["logical_cores"] == os.cpu_count()
    assert after["cpu_seconds"] > before["cpu_seconds"] and after["seconds"] > before["seconds"]
    assert 0 < after["memory_mb"] <= after["peak_memory_mb"]


@pytest.mark.skipif(os.name != "nt", reason="Linux reads /proc/self/status, tested below")
def test_memory_reader_agrees_with_psutil_on_windows():
    psutil = pytest.importorskip("psutil")  # dev only; the API reads memory through ctypes
    _, peak = api._memory_mb()
    theirs = psutil.Process().memory_info().peak_wset / 2**20
    assert abs(peak - theirs) <= 0.05 * theirs


def test_usage_polls_stay_out_of_the_access_log():
    log = __import__("logging").getLogger("uvicorn.access")
    line = '%s - "%s %s HTTP/%s" %d'
    usage = log.makeRecord(log.name, 20, "", 0, line, ("ip", "GET", "/v1/usage", "1.1", 200), None)
    ocr = log.makeRecord(log.name, 20, "", 0, line, ("ip", "POST", "/v1/ocr", "1.1", 200), None)
    assert not log.filter(usage) and log.filter(ocr)


def test_linux_memory_status_is_parsed():
    sample = "Name:\tuvicorn\nVmHWM:\t  204800 kB\nVmRSS:\t  102400 kB\nThreads:\t9\n"
    assert api._proc_status_mb(sample) == (100.0, 200.0)


def test_openapi_lists_the_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/v1/ocr", "/v1/redact", "/v1/steps", "/health", "/v1/usage"} <= set(paths)
    for path in ("/v1/ocr", "/v1/redact", "/v1/steps"):
        assert {"400", "413", "415", "422"} <= set(paths[path]["post"]["responses"])


def test_steps_reads_at_or_above_tau_are_exactly_the_ocr_json(client, invoice_png):
    steps = post(client, "/v1/steps", invoice_png).json()
    ocr = post(client, "/v1/ocr", invoice_png).json()
    assert steps["tau"] == 0.9 and set(steps) == {"tau", "models", "boxes"}
    assert steps["models"][0]["rec"] == "2cf89289"  # the shipped recognizer, by file hash
    own = [(b["bounding_box"], b["reads"][0]) for b in steps["boxes"]]
    kept = [
        {"word": r["word"], "bounding_box": box}
        for box, r in own
        if r["word"] and r["confidence"] >= 0.9
    ]
    assert kept == ocr  # same words, boxes and order as the JSON
    for _, r in own:
        assert set(r) == {"word", "confidence"} and 0 <= r["confidence"] <= 1


@needs_examples
def test_steps_show_why_a_json_is_empty(client):
    # samples/148_6.png: every read is below tau, so the JSON is [] but the boxes are there
    steps = post(client, "/v1/steps", (ROOT / "samples" / "148_6.png").read_bytes()).json()
    reads = [b["reads"][0] for b in steps["boxes"]]
    assert reads and all(r["word"] and r["confidence"] < steps["tau"] for r in reads)


def test_compared_recognizers_read_the_same_boxes(monkeypatch, engine, invoice):
    from ocr_engine.engine import MODEL_DIR

    for name in ("OCR_MODELS", "OCR_PRECISION"):  # the shipped FP32 models, whatever the shell says
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(
        "OCR_COMPARE", str(MODEL_DIR)
    )  # the shipped recognizer, loaded a second time
    recognizers = api._recognizers(engine)
    assert [sha for sha, _ in recognizers] == ["2cf89289", "2cf89289"]
    steps = api._steps(engine, recognizers, invoice)
    assert len(steps.models) == 2 and len(steps.boxes) >= 20
    assert all(len(b.reads) == 2 and b.reads[0] == b.reads[1] for b in steps.boxes)


def test_a_compare_folder_without_a_recognizer_stops_the_server(monkeypatch, engine, tmp_path):
    monkeypatch.setenv("OCR_COMPARE", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="OCR_COMPARE"):
        api._recognizers(engine)


def test_compared_recognizers_use_ocr_threads(monkeypatch, engine):
    from ocr_engine.engine import MODEL_DIR

    for name in ("OCR_MODELS", "OCR_PRECISION"):  # the shipped FP32 models, whatever the shell says
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OCR_COMPARE", str(MODEL_DIR))
    monkeypatch.setenv("OCR_THREADS", "1")
    _, rec = api._recognizers(engine)[1]
    assert rec.session.get_session_options().intra_op_num_threads == 1


def test_int8_names_the_int8_recognizer(monkeypatch, engine, tmp_path):
    (tmp_path / "rec_int8.onnx").write_bytes(b"int8")
    monkeypatch.setenv("OCR_MODELS", str(tmp_path))
    monkeypatch.setenv("OCR_PRECISION", "int8")
    monkeypatch.delenv("OCR_COMPARE", raising=False)
    assert [sha for sha, _ in api._recognizers(engine)] == [api._sha8(tmp_path / "rec_int8.onnx")]


class _TwoEqualBoxes:  # a detector that finds the same box twice
    def prob_map(self, img):
        return None

    def boxes(self, pm, bin_thresh, box_thresh):
        return np.array([[10, 10, 60, 30, 0.9], [10, 10, 60, 30, 0.9]], float)


class _Reads:  # a recognizer that reads the given texts, in box order
    def __init__(self, *texts):
        self.texts = texts

    def recognize(self, crops):
        assert len(crops) == len(self.texts)
        return [(t, 0.95) for t in self.texts]


def test_steps_keep_each_box_by_position_and_show_boxes_only_a_compared_model_reads(
    engine, invoice
):
    from ocr_engine import OCREngine

    eng = OCREngine(_TwoEqualBoxes(), _Reads(" ", ""), engine.config)
    steps = api._steps(eng, [("own", eng.rec), ("other", _Reads("A", "B"))], invoice)
    assert [[r.word for r in b.reads] for b in steps.boxes] == [["", "A"], ["", "B"]]
    assert steps.boxes[0].bounding_box == steps.boxes[1].bounding_box


def test_steps_confidence_is_cut_down_so_it_never_shows_0_900_below_tau():
    assert api._step_read("A", 0.89996).confidence == 0.899
    assert api._step_read("  ", 0.99) == api.StepRead("", 0.0)  # blank reads count as none
