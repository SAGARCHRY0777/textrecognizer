"""Engine re-implementations vs docTR's own code on the same inputs (training env: needs docTR).

Covers the two pieces of docTR logic the engine ports without its dependencies: the DB box
post-processing (engine gate: >=99% of boxes at IoU >=0.95) and the wide-crop merge.
"""

import random
from pathlib import Path

import numpy as np
import pytest
from doctr.models.detection.differentiable_binarization.base import DBPostProcessor
from doctr.models.recognition.utils import merge_strings as doctr_merge

from ocr_engine import OCREngine, decode
from ocr_engine.detector import ProbMap
from ocr_engine.preprocess import Fit
from ocr_engine.recognizer import ctc_greedy, merge_strings
from training.benchmark import synthetic_page

ROOT = Path(__file__).resolve().parents[1]


def test_merge_strings_equals_doctr():
    rng = random.Random(0)
    for _ in range(3000):  # small alphabet: many tied alignments, the hard part to reproduce
        a = "".join(rng.choice("abcd.-1") for _ in range(rng.randint(0, 14)))
        b = "".join(rng.choice("abcd.-1") for _ in range(rng.randint(0, 14)))
        r = rng.random()
        assert merge_strings(a, b, r) == doctr_merge(a, b, r), (a, b, r)


def test_ctc_decode_and_confidence_equal_doctr():
    import torch
    from doctr.models.recognition.crnn.pytorch import CTCPostProcessor

    vocab = "abc.-1"
    rng = np.random.default_rng(0)
    for scale in (1.0, 4.0):  # flat and peaked distributions
        logits = (rng.normal(size=(200, 32, len(vocab) + 1)) * scale).astype(np.float32)
        logits[:, :, -1] += 1.5  # blank-heavy, as real CRNN output
        ref = CTCPostProcessor(vocab)(torch.from_numpy(logits))
        for (t, c), (rt, rc) in zip(ctc_greedy(logits, vocab), ref, strict=True):
            assert t == rt and c == pytest.approx(rc, abs=1e-6)


def _best_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For each box in a (x0, y0, x1, y1), its best IoU with any box in b."""
    if len(b) == 0:
        return np.zeros(len(a))
    ix = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    iy = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = ix.clip(0) * iy.clip(0)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return (inter / (area(a)[:, None] + area(b)[None, :] - inter)).max(1)


@pytest.fixture(scope="module")
def prob_maps():
    eng = OCREngine.load()
    pages = [decode((ROOT / "tests/pages/synthetic_invoice.png").read_bytes()), synthetic_page()]
    return eng, [eng.det.prob_map(eng._view(p)[0]).prob for p in pages]


@pytest.mark.parametrize("bin_thresh,box_thresh", [(0.3, 0.1), (0.2, 0.05)])  # OCR, redaction
def test_db_postprocessing_matches_doctr(prob_maps, bin_thresh, box_thresh):
    eng, probs = prob_maps
    for prob in probs:
        h, w = prob.shape
        ours = eng.det.boxes(ProbMap(prob, Fit(1, 1, 0, 0, h, w), (h, w)), bin_thresh, box_thresh)
        ref = DBPostProcessor(box_thresh=box_thresh, bin_thresh=bin_thresh)(prob[None, ..., None])
        ref = ref[0][0][:, :4] * [w, h, w, h]
        assert len(ours) == len(ref)
        assert (_best_iou(ours[:, :4], ref) >= 0.95).mean() >= 0.99
