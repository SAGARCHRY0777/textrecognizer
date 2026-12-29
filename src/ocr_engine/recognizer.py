"""CRNN word recognizer: ONNX Runtime session + CTC greedy (best-path) decoding. Blank = last index.

Crops wider than 8:1 are read in overlapping 6:1 pieces whose texts are merged, as docTR's
predictor does (split_crops / merge_strings, Apache-2.0, see NOTICE): squeezing a long word into
32x128 leaves glyphs a few pixels tall and the read collapses.
"""

from __future__ import annotations

import json
import math

import numpy as np
import onnxruntime as ort

from .preprocess import normalize, resize_pad

BATCH = 64
CRITICAL_AR, TARGET_AR, OVERLAP = 8, 6, 0.5  # docTR RecognitionPredictor defaults


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def ctc_greedy(logits: np.ndarray, vocab: str) -> list[tuple[str, float]]:
    """(N, T, len(vocab)+1) logits -> [(text, confidence)].

    Best path: argmax per step, collapse repeats, drop blanks. Confidence = the lowest character
    probability, a character's being the highest max-class probability over its run of steps;
    blank steps do not count, and no character gives 0 (docTR 1.2 CTCPostProcessor, "min").
    Counting blank steps too marked sure reads as unsure: on IIIT val, recall at the JSON cut
    rose 85.2 -> 91.0% at higher precision (results/experiments/confidence.json).
    """
    blank = len(vocab)
    probs = softmax(logits.astype(np.float32))
    out = []
    for seq, p in zip(probs.argmax(-1), probs.max(-1), strict=True):
        starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])
        labels, char_p = seq[starts], np.maximum.reduceat(p, starts)
        ch = labels != blank
        out.append(
            ("".join(vocab[i] for i in labels[ch]), float(char_p[ch].min()) if ch.any() else 0.0)
        )
    return out


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similarity(a: str, b: str) -> float:
    """1 - normalised edit distance, case-insensitive."""
    a, b = a.lower(), b.lower()
    return 1.0 - levenshtein(a, b) / max(len(a), len(b), 1)


def _cuts(s: str, t: str) -> list[tuple[int, int]]:
    """Where the alignment of s and t may be cut: (i, j) means s[:i] pairs with t[:j].

    Same points docTR takes from rapidfuzz's Levenshtein opcodes: the start, after every matched
    char, and at the end of each run of same-type edits. The alignment reproduces rapidfuzz's
    (common prefix/suffix stripped, then its backtrace preference), so ties break the same way.
    """
    pre = suf = 0
    while pre < min(len(s), len(t)) and s[pre] == t[pre]:
        pre += 1
    while suf < min(len(s), len(t)) - pre and s[-1 - suf] == t[-1 - suf]:
        suf += 1
    S, T = s[pre : len(s) - suf], t[pre : len(t) - suf]
    n, m = len(S), len(T)
    d = [list(range(m + 1))] + [[i] + [0] * m for i in range(1, n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(
                d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (S[i - 1] != T[j - 1])
            )
    steps, i, j = [], n, m  # backtrace from the end: (type, point after the step)
    while i or j:
        pt = (i + pre, j + pre)
        if i and (not j or d[i][j] == d[i - 1][j] + 1):
            kind, i = "delete", i - 1
        elif not i or d[i][j - 1] < d[i - 1][j - 1]:
            kind, j = "insert", j - 1
        else:
            kind = "equal" if S[i - 1] == T[j - 1] else "replace"
            i, j = i - 1, j - 1
        steps.append((kind, pt))
    steps = (
        [("equal", (k, k)) for k in range(1, pre + 1)]
        + steps[::-1]
        + [("equal", (len(s) - suf + k, len(t) - suf + k)) for k in range(1, suf + 1)]
    )
    cuts = [(0, 0)]
    for k, (kind, pt) in enumerate(steps):
        if kind == "equal" or k + 1 == len(steps) or steps[k + 1][0] != kind:
            cuts.append(pt)
    return cuts


def merge_strings(a: str, b: str, overlap_ratio: float) -> str:
    """Join the reads of two horizontally overlapping pieces (docTR's merge_strings).

    The last char of `a` and the first of `b` may be cut by the split, so they are dropped. Then the
    overlap (i chars of a, j of b, |i - j| <= 2) with the lowest cost wins: edit distance plus the
    distance from the expected overlap length. Both reads of the overlap are joined in the middle
    of their alignment: chars near a piece border are the least reliable.
    """
    overlap_ratio = min(max(overlap_ratio, 0.0), 1.0)
    if min(len(a), len(b)) <= 1:
        return a + b
    a_crop, b_crop = a[:-1], b[1:]
    expected = len(b) * overlap_ratio - 2
    best_cost, best_i, best_j, best_dist = max(expected, 0.0) + 1.0, 0, 0, math.inf
    # Lengths closest to the expected overlap first; stop once no remaining one can win (docTR).
    for i in sorted(
        range(1, min(len(a_crop), len(b_crop)) + 1), key=lambda n: (abs(n - expected), -n)
    ):
        length_cost = abs(i - expected)
        if length_cost > best_cost:
            break
        for j in range(max(1, i - 2), min(len(b_crop), i + 2) + 1):
            fixed_cost = length_cost + 0.25 * abs(i - j)
            cutoff = min(math.floor(0.8 * max(i, j)), math.floor(best_cost - fixed_cost))
            if cutoff < abs(i - j):  # the edit distance is at least the length difference
                continue
            dist = levenshtein(a_crop[-i:], b_crop[:j])
            if dist > cutoff:
                continue
            cost = dist + fixed_cost
            if cost < best_cost or (cost == best_cost and (dist, -i) < (best_dist, -best_i)):
                best_cost, best_i, best_j, best_dist = cost, i, j, dist
    if best_i == 0:
        return a + b if len(b) * overlap_ratio < 1 else a_crop + b_crop
    tail, head = a_crop[-best_i:], b_crop[:best_j]
    ca, cb = min(_cuts(tail, head), key=lambda c: abs(c[0] + c[1] - (best_i + best_j) / 2))
    return a_crop[: len(a_crop) - best_i] + tail[:ca] + head[cb:] + b_crop[best_j:]


def split_wide(crop: np.ndarray) -> tuple[list[np.ndarray], list[float]]:
    """Pieces of a crop wider than CRITICAL_AR, and the overlap ratio of each consecutive pair."""
    h, w = crop.shape[:2]
    if h == 0 or w / h <= CRITICAL_AR:
        return [crop], []
    sw = math.ceil(h * TARGET_AR)
    starts = list(range(0, w - sw + 1, sw - math.floor(sw * OVERLAP)))
    if starts[-1] + sw < w:
        starts.append(w - sw)
    ratios = [(s0 + sw - s1) / sw for s0, s1 in zip(starts, starts[1:], strict=False)]
    return [crop[:, s : s + sw] for s in starts], ratios


class Recognizer:
    def __init__(self, path: str, options: ort.SessionOptions):
        self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        meta = {
            k: json.loads(v) for k, v in self.session.get_modelmeta().custom_metadata_map.items()
        }
        self.mean, self.std, self.vocab = meta["mean"], meta["std"], meta["vocab"]
        self.size = tuple(meta["input_shape"][1:])
        if meta.get("symmetric_pad"):
            raise ValueError(
                "recognizer was trained with symmetric padding; engine pads right/bottom"
            )
        n_out = self.session.get_outputs()[0].shape[-1]
        if isinstance(n_out, int) and n_out != len(self.vocab) + 1:
            raise ValueError(f"model emits {n_out} classes, vocab+blank is {len(self.vocab) + 1}")

    def logits(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, 0, len(self.vocab) + 1), np.float32)
        parts = []
        for i in range(0, len(crops), BATCH):
            batch = np.stack([resize_pad(c, self.size) for c in crops[i : i + BATCH]])
            parts.append(
                self.session.run(None, {"input": normalize(batch, self.mean, self.std)})[0]
            )
        return np.concatenate(parts)

    def recognize(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        """[(text, confidence)] per crop; wide crops are read in pieces and merged."""
        pieces, spans = [], []
        for c in crops:
            parts, ratios = split_wide(c) if c.size else ([], [])  # an empty crop reads as ""
            spans.append((len(pieces), len(parts), ratios))
            pieces += parts
        reads = ctc_greedy(self.logits(pieces), self.vocab) if pieces else []
        out = []
        for start, n, ratios in spans:
            if n == 0:
                out.append(("", 0.0))
                continue
            parts = reads[start : start + n]
            text = parts[0][0]
            for (t, _), r in zip(parts[1:], ratios, strict=True):
                text = merge_strings(text, t, r)
            confs = [c for t, c in parts if t] or [c for _, c in parts]
            out.append((text, min(confs)))
        return out
