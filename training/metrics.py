"""Recognition metrics (formulas in docs/RESULTS.md and the docstrings below).

Protocol (PARSeq CharsetAdapter): decode with the full vocab, then filter BOTH prediction and ground
truth. Case-insensitive (CI) = lowercase, keep [0-9a-z]; case-sensitive (CS) = keep [0-9A-Za-z].

Per sample, with rapidfuzz's Levenshtein alignment gt -> pred (S substitutions, D deletions,
I insertions):  dist = S + D + I,  match C = |gt| - S - D.
Corpus metrics (micro-averaged unless noted):
  acc      exact-match word accuracy
  cer      sum(dist) / sum(|gt|)
  char_p   sum(C) / sum(|pred|)      char_r  sum(C) / sum(|gt|)      char_f1  2PR / (P + R)
  ned1     mean over samples of 1 - dist / max(|gt|, |pred|)   (ICDAR "1-NED")
  mean_lev mean raw edit distance (the spec's "edit distance")
Each metric function works along the last axis, so the same code scores a (n,) sample and a
(B, n) batch of bootstrap resamples.
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

# rapidfuzz and scipy are imported where they are used: pct() and adapt() must import in the lean
# install (tests/test_docs.py checks the docs' numbers there)
_NON_ALNUM = re.compile(r"[^0-9A-Za-z]")


def pct(x: float, nd: int = 1) -> str:
    """A fraction as a percentage, rounded half-up: pct(0.6685) == "66.9" (round() gives 66.8).
    The one rounding rule for every percentage the docs, figures and gallery print."""
    return str((Decimal(str(float(x))) * 100).quantize(Decimal(1).scaleb(-nd), ROUND_HALF_UP))


def adapt(s: str, cs: bool) -> str:
    """CharsetAdapter: drop everything outside [0-9A-Za-z]; lowercase unless case-sensitive."""
    s = _NON_ALNUM.sub("", s)
    return s if cs else s.lower()


def per_sample(preds: list[str], gts: list[str], cs: bool = False) -> dict[str, np.ndarray]:
    """Per-sample counts after the charset adapter: dist, match, n_gt, n_pred, exact."""
    from rapidfuzz.distance import Levenshtein

    if len(preds) != len(gts):
        raise ValueError(f"{len(preds)} predictions for {len(gts)} labels")
    rows = []
    for p, g in zip(preds, gts, strict=True):
        p, g = adapt(p, cs), adapt(g, cs)
        ops = [op.tag for op in Levenshtein.editops(g, p)]
        s, d = ops.count("replace"), ops.count("delete")
        rows.append((len(ops), len(g) - s - d, len(g), len(p), p == g))
    a = np.array(rows, dtype=np.int64).reshape(-1, 5)
    return dict(zip(("dist", "match", "n_gt", "n_pred", "exact"), a.T, strict=True))


def _ratio(num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        return num / den  # empty denominator -> nan/inf, never a silent 0


def _f1(a):
    p, r = (
        _ratio(a["match"].sum(-1), a["n_pred"].sum(-1)),
        _ratio(a["match"].sum(-1), a["n_gt"].sum(-1)),
    )
    return _ratio(2 * p * r, p + r)


METRICS = {
    "acc": lambda a: a["exact"].mean(-1),
    "cer": lambda a: _ratio(a["dist"].sum(-1), a["n_gt"].sum(-1)),
    "char_p": lambda a: _ratio(a["match"].sum(-1), a["n_pred"].sum(-1)),
    "char_r": lambda a: _ratio(a["match"].sum(-1), a["n_gt"].sum(-1)),
    "char_f1": _f1,
    "ned1": lambda a: (1 - a["dist"] / np.maximum(np.maximum(a["n_gt"], a["n_pred"]), 1)).mean(-1),
    "mean_lev": lambda a: a["dist"].mean(-1),
}


def _resamples(n: int, n_boot: int, seed: int, chunk: int = 1000):
    """Yield (chunk, n) index arrays; chunked so 10k x 3000 never sits in memory at once."""
    rng = np.random.default_rng(seed)
    for start in range(0, n_boot, chunk):
        yield rng.integers(0, n, size=(min(chunk, n_boot - start), n))


def score(ps: dict[str, np.ndarray], n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05):
    """{metric: (value, ci_low, ci_high)} with a percentile bootstrap over samples."""
    n = len(ps["dist"])
    boots = {k: [] for k in METRICS}
    for idx in _resamples(n, n_boot, seed):
        sub = {k: v[idx] for k, v in ps.items()}
        for k, f in METRICS.items():
            boots[k].append(f(sub))
    out = {}
    for k, f in METRICS.items():
        lo, hi = np.nanquantile(np.concatenate(boots[k]), [alpha / 2, 1 - alpha / 2])
        out[k] = (float(f(ps)), float(lo), float(hi))
    return out


def paired_diff(a: dict, b: dict, metric: str, n_boot: int = 10_000, seed: int = 0, alpha=0.05):
    """metric(a) - metric(b) on the same samples, with a paired bootstrap CI (the ship rule)."""
    if len(a["dist"]) != len(b["dist"]):
        raise ValueError("paired comparison needs the same samples")
    f, diffs = METRICS[metric], []
    for idx in _resamples(len(a["dist"]), n_boot, seed):
        diffs.append(f({k: v[idx] for k, v in a.items()}) - f({k: v[idx] for k, v in b.items()}))
    lo, hi = np.nanquantile(np.concatenate(diffs), [alpha / 2, 1 - alpha / 2])
    return float(f(a) - f(b)), float(lo), float(hi)


def mcnemar(a_correct: np.ndarray, b_correct: np.ndarray) -> dict:
    """Exact McNemar (two-sided binomial on discordant pairs). Reporting only, never selection."""
    from scipy.stats import binomtest

    a, b = np.asarray(a_correct, bool), np.asarray(b_correct, bool)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    p = 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)
    return {"a_only": n01, "b_only": n10, "p": p}


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error: |accuracy - mean confidence| per equal-width bin, weighted."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    which = np.minimum((conf * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def punct_recall(preds: list[str], gts: list[str]) -> float:
    """Share of ground-truth punctuation chars (not alphanumeric, not space) that the prediction
    reproduces, aligned by rapidfuzz on the raw strings: the forgetting gate.
    nan when the ground truth has no punctuation."""
    from rapidfuzz.distance import Levenshtein

    hit = total = 0
    for p, g in zip(preds, gts, strict=True):
        is_p = [not (c.isalnum() or c.isspace()) for c in g]
        total += sum(is_p)
        for op in Levenshtein.opcodes(g, p):
            if op.tag == "equal":
                hit += sum(is_p[op.src_start : op.src_end])
    return _ratio(hit, total) if total else float("nan")


def punct_precision(preds: list[str], gts: list[str]) -> float:
    """Share of predicted punctuation chars that the ground truth has at the aligned place: recall
    alone rewards a model that adds punctuation. nan when no prediction has any."""
    return punct_recall(gts, preds)


def iou(a, b) -> float:
    """Boxes (x0, y0, x1, y1)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def word_matches(pred: list, gt: list, min_iou: float = 0.5, text: bool = True) -> int:
    """One-to-one matches between (box, text) lists: IoU >= min_iou and, with text=True, the same
    string (exact). Greedy, best IoU first."""
    pairs = sorted(
        ((iou(pb, gb), i, j) for i, (pb, pt) in enumerate(pred) for j, (gb, gtxt) in enumerate(gt)
         if not text or pt == gtxt),
        reverse=True,
    )  # fmt: skip
    used_p, used_g, n = set(), set(), 0
    for v, i, j in pairs:
        if v < min_iou:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            n += 1
    return n


def word_f1(n_match: int, n_pred: int, n_gt: int) -> dict[str, float]:
    """End-to-end word precision, recall and F1 (reported separately)."""
    p, r = n_match / max(n_pred, 1), n_match / max(n_gt, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


# ---------- lexicon decoding ----------
def ctc_scores(logp: np.ndarray, words: list[list[int]], blank: int) -> np.ndarray:
    """log p(word | frames) for every word at once: the CTC forward pass (Graves 2006) in log space.

    logp: (T, C) per-frame log-probabilities; words: non-empty class-index lists.
    Returns one log-probability per word, -inf when the word cannot fit in T frames.
    """
    if not all(words):
        raise ValueError("lexicon words must be non-empty")
    W, S = len(words), 2 * max(map(len, words)) + 1
    ext = np.full((W, S), blank)  # blank, c1, blank, c2, ..., blank; padded with blanks
    for i, w in enumerate(words):
        ext[i, 1 : 2 * len(w) : 2] = w
    skip = np.zeros((W, S), bool)  # s-2 -> s allowed between two different characters
    skip[:, 2:] = (ext[:, 2:] != blank) & (ext[:, 2:] != ext[:, :-2])
    alpha = np.full((W, S), -np.inf)
    alpha[:, :2] = logp[0, ext[:, :2]]
    pad = np.full((W, 2), -np.inf)
    for t in range(1, len(logp)):
        prev1 = np.concatenate([pad[:, :1], alpha[:, :-1]], 1)
        prev2 = np.where(skip, np.concatenate([pad, alpha[:, :-2]], 1), -np.inf)
        alpha = np.logaddexp(np.logaddexp(alpha, prev1), prev2) + logp[t, ext]
    end, rows = np.array([2 * len(w) for w in words]), np.arange(W)
    return np.logaddexp(alpha[rows, end], alpha[rows, end - 1])


def fold_case(logp: np.ndarray, vocab: str) -> np.ndarray:
    """Merge each lower-case class into its upper-case partner (logsumexp): case-insensitive scoring."""
    out = logp.copy()
    for i, ch in enumerate(vocab):
        up = ch.upper()
        if up != ch and len(up) == 1 and up in vocab:
            j = vocab.index(up)
            out[:, j] = np.logaddexp(out[:, j], logp[:, i])
            out[:, i] = -np.inf
    return out


def lexicon_decode(logits: np.ndarray, lexicons: list[list[str]], vocab: str) -> list[str]:
    """Per crop, the lexicon word with the highest CTC probability, case folded.

    logits: (N, T, len(vocab)+1), blank last. Exact score ties go to the alphabetically first word,
    so the order of a lexicon never changes the answer (IIIT puts the ground truth first).
    """
    idx = {c: i for i, c in enumerate(vocab)}
    out = []
    for lg, lex in zip(logits.astype(np.float64), lexicons, strict=True):
        logp = fold_case(lg - np.logaddexp.reduce(lg, -1, keepdims=True), vocab)
        s = ctc_scores(logp, [[idx[c] for c in w.upper()] for w in lex], len(vocab))
        out.append(min(zip(-s, lex, strict=True))[1])
    return out


def sum_columns(ps: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """per_sample() columns as additive per-sample terms, so whole clusters can be resampled."""
    cols = {c: ps[c] for c in ("dist", "match", "n_gt", "n_pred", "exact")}
    cols["ned"] = 1 - ps["dist"] / np.maximum(np.maximum(ps["n_gt"], ps["n_pred"]), 1)
    cols["n"] = np.ones(len(ps["dist"]))
    return cols


SUM_METRICS = {  # METRICS from summed columns; char_f1 = 2 match / (n_pred + n_gt), = 2PR/(P+R) but 0, not nan, when nothing matches
    "acc": lambda s: s["exact"] / s["n"],
    "cer": lambda s: _ratio(s["dist"], s["n_gt"]),
    "char_p": lambda s: _ratio(s["match"], s["n_pred"]),
    "char_r": lambda s: _ratio(s["match"], s["n_gt"]),
    "char_f1": lambda s: _ratio(2 * s["match"], s["n_pred"] + s["n_gt"]),
    "ned1": lambda s: s["ned"] / s["n"],
    "mean_lev": lambda s: s["dist"] / s["n"],
}


def cluster_ci(cols, clusters, metrics, ref=None, n_boot=10_000, seed=0, alpha=0.05) -> dict:
    """{metric: (value, lo, hi)} with a bootstrap over whole clusters (photos): crops of one scene
    are not independent, so resampling crops makes the CI too narrow. `cols` are
    additive per-sample columns; `metrics` map their sums to a number. With `ref` (the same samples
    for another model), the paired difference metric(cols) - metric(ref) on the same resamples."""
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    k = int(inv.max()) + 1

    def sums(c):
        return {
            n: np.bincount(inv, weights=np.asarray(v, float), minlength=k) for n, v in c.items()
        }

    a, b = sums(cols), (sums(ref) if ref is not None else None)

    def value(sel):
        sa = {n: v[sel].sum(-1) for n, v in a.items()}
        sb = {n: v[sel].sum(-1) for n, v in b.items()} if b else None
        return {m: f(sa) - (f(sb) if sb else 0) for m, f in metrics.items()}

    rng, boots = np.random.default_rng(seed), {m: [] for m in metrics}
    for start in range(0, n_boot, 1000):
        for m, v in value(rng.integers(0, k, size=(min(1000, n_boot - start), k))).items():
            boots[m].append(np.atleast_1d(v))
    point = value(np.arange(k))
    out = {}
    for m in metrics:
        lo, hi = np.nanquantile(np.concatenate(boots[m]), [alpha / 2, 1 - alpha / 2])
        out[m] = (float(point[m]), float(lo), float(hi))
    return out
