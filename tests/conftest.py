import socket
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "tests" / "pages"  # test pages; the examples for reviewers are in samples/
# samples/ holds 50 IIIT-5K test images, which state no licence, so a copy may leave them out;
# the tests that read them then skip
EXAMPLES = (ROOT / "samples" / "answers.csv").is_file()
needs_examples = pytest.mark.skipif(
    not EXAMPLES, reason="samples/ (the IIIT-5K examples) is not in this copy"
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """The engine must never touch the network (no model downloads at runtime)."""

    def guard(*args, **kwargs):
        raise RuntimeError("network access attempted in a test")

    monkeypatch.setattr(socket.socket, "connect", guard)


@pytest.fixture(scope="session")
def engine():
    from ocr_engine import OCREngine

    return OCREngine.load()


@pytest.fixture(scope="session")
def reader(engine):
    """The same engine without the JSON confidence cut: every read counts when a test checks that
    redacted text cannot be read again, or measures reading itself."""
    from dataclasses import replace

    from ocr_engine import OCREngine

    return OCREngine(engine.det, engine.rec, replace(engine.config, tau=0.0))


@pytest.fixture(scope="session")
def invoice():
    from ocr_engine import decode

    return decode((SAMPLES / "synthetic_invoice.png").read_bytes())
