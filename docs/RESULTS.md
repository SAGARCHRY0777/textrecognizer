# Results

For a reader who wants to check a number: every measured result, how it was measured, and the file
it comes from. `docs/REPORT.md` explains what the numbers mean for the decisions.

Every number here comes from a file in `results/`. The **Ledger** column names the matching row in
`results/ledger.jsonl`, which collects those files. An id can repeat: the latest row is current and
earlier rows are history (for example `gate/tau` reads 0.8 until the confidence fix of 24 Dec, then
0.9, re-tuned on dev before the one CORD test run).

Intervals are 95% bootstrap CIs over 10,000 resamples. The ones printed in §1–§2 and in the rule-D
table resample whole photos (IIIT test: 952 scene ids; validation: 128 photo and look-alike groups;
CORD: photos), because the words of one photo succeed or fail together; they come from
`results/test_report_val.json`, `results/test_report_test.json`, `results/cord_dev.json`,
`results/cord_test.json` and `results/d_rule.json`. Three outputs resample single words, which gives
narrower intervals: `results/eval/*.json` and their ledger rows, the ship rule's paired CER
differences in `results/selection.json`, and the crop rows of `exp/bn-drift` and
`exp/preproc-ablation`. For the ship rule a narrower interval is the lenient direction, and no
fine-tune passed it. Values are rounded half up.

Hardware: Intel i7-13700HX (24 logical CPUs; it has AVX-VNNI, which Python cannot detect on Windows,
so the benchmark CSV says "not detected"), ONNX Runtime 1.32, FP32, Python 3.12.

## Metric definitions (`training/metrics.py`)

Both strings are first reduced to `[0-9a-z]` (case-insensitive) or `[0-9A-Za-z]` (case-sensitive,
"CS"); IIIT-5K labels carry no punctuation, so none is scored there. Per word, the Levenshtein
alignment gives substitutions S, deletions D and insertions I, and C = |gt| − S − D matching
characters.

- **Word accuracy:** the share of words read exactly.
- **CER:** Σ(S + D + I) / Σ|gt|.
- **Character precision / recall:** ΣC / Σ|pred| and ΣC / Σ|gt|. For a cropped word, word-level
  precision and recall would both equal accuracy, so precision and recall are given per character.
- **Mean edit distance:** the mean Levenshtein distance (S + D + I) per word.
- **P / R at τ:** precision is the share of words kept in the JSON (confidence ≥ τ) that are read
  exactly; recall is the share of all words that are read exactly and kept.
- **Pages (CORD):** a predicted word matches at most one ground-truth word, at IoU ≥ 0.5; end to
  end also needs the exact text.

## 1. Recognition on IIIT-5K

### 1.1 Test split, scored once per model

3,000 words, scored once per model on 25 Dec (`results/test_runs.log` refuses a second run).
Case-insensitive unless marked CS; CIs over photos from `results/test_report_test.json`;
"vs shipped": words only this model reads correctly against words only the shipped model reads,
with McNemar's exact test (reported, never used to choose). McNemar treats words as independent;
the photo-clustered paired differences in `results/test_report_test.json` agree (seed 0 −0.47
[−1.26, +0.34] points, pretrained vgg16 +4.67 [+3.64, +5.74]).

| Model | Accuracy | CS accuracy | CER | Char P / R | Mean edit distance | P / R at τ | vs shipped | Ledger |
|---|---|---|---|---|---|---|---|---|
| **docTR mobilenet, pretrained (shipped)** | **82.4** [79.5, 84.8] | 79.9 [77.1, 82.3] | 7.43 [6.00, 9.37] | 94.3 / 93.2 | 0.38 | 97.4 / 73.5 | | `eval/T0/test_onnx_rec@2cf89289` |
| mobilenet fine-tuned, seed 0 | 81.9 [79.0, 84.4] | 79.3 | 7.64 | 94.2 / 93.0 | 0.39 | 98.1 / 66.6 | 65 vs 79 words, p = 0.28 | `eval/T0/test_onnx_rec@40295b8b` |
| mobilenet fine-tuned, seed 1 | 82.2 [79.2, 84.7] | 79.5 | 7.51 | 94.4 / 93.0 | 0.38 | 98.1 / 67.5 | 66 vs 71, p = 0.73 | `eval/T0/test_onnx_rec@2ab0cd11` |
| mobilenet fine-tuned, seed 2 | 82.3 [79.4, 84.8] | 79.5 | 7.73 | 94.1 / 92.9 | 0.39 | 98.1 / 67.3 | 67 vs 69, p = 0.93 | `eval/T0/test_onnx_rec@18812f4a` |
| docTR vgg16, pretrained | 87.0 [84.4, 89.1] | 84.6 | 4.98 | 96.4 / 95.4 | 0.25 | 97.9 / 79.8 | 188 vs 48, p < 1e-20 | `eval/T0/test_onnx_rec@d564ac30` |
| vgg16 fine-tuned, seed 0 | 87.1 [84.4, 89.2] | 84.6 | 4.95 | 96.8 / 95.3 | 0.25 | 98.5 / 75.0 | 195 vs 53, p < 1e-19 | `eval/T0/test_onnx_rec@64fed2f8` |
| docTR PARSeq, pretrained (PyTorch) | 88.0 [85.4, 90.1] | 85.5 | 4.41 | 96.5 / 96.1 | 0.22 | 93.1 / 87.1 | 212 vs 42, p < 1e-27 | `eval/T0/test_doctr_parseq@77771ef9` |

**What it shows.**
- **Fine-tuning on IIIT-5K bought nothing on test either.** The three mobilenet seeds are within
  0.5 points of their pretrained model, and McNemar finds no difference (p 0.28 to 0.93). This
  agrees with the ship rule, which was decided on validation before test was opened.
- **vgg16 and PARSeq read about 5 points more words.** vgg16 needs about 5× the recognizer CPU time. vgg16
  missed the speed budget (section 1.3); PARSeq (23.8M parameters, attention decoder, run in
  PyTorch) was a comparison row only.
- **Test is much harder than validation** (82.4% against 94.3% for the same model). The drop is
  largest where test shares nothing with the training split: on the nested views the shipped
  model reads 82.4% (T0, all words), 82.1% (T1, no near-duplicates of training crops), 71.4% (T2,
  also no shared scene ids or same-word look-alikes) and 66.9% (T3, also no word seen in training).
  Words that also occur in our 1,600-word training split are read at 88.0%, others at 77.9%
  (`results/eda/F16_slices.png`).
  Validation comes from the training split, and docTR's pretraining data is not disclosed, so the
  pretrained models may have seen those words or photos. T2 and T3 are the fair numbers for unseen
  text, as far as IIIT-5K's own split goes; they cannot rule out that the pretraining saw test images.
- **Audited labels** (37 reviewed, 11 relabelled, 2 dropped as unreadable; see DATA_CARD) move every
  model up by 0.3 to 0.4 points (shipped: 82.7% on 2,998 words). Original labels stay primary. The
  candidates were proposed partly by pretrained vgg16 and PARSeq, so their audited numbers are
  flagged `audit_biased` in `results/test_report_test.json`.
- **At the JSON cut τ = 0.9** the shipped model keeps 75.4% of the words, 97.4% of them read
  correctly (73.5% of all test words).
  τ was tuned on receipts, where a dropped junk box matters more than a dropped word.

Where the errors are (`results/eda/F16_slices.png`, `results/eda/F17_confusions.png`): long words
(10+ characters: 69.9%), upper-case words (78.9%), large glyphs (79% at ≥ 32 px). 19% of character
substitutions only change the case of a letter.

Tilted and curved words (`results/experiments/tilt_slice.json`; tilt and bend from the dataset's
letter boxes, reads from the same single test run): straight words tilted under 5° are read at
85.7% (2,012 words), 5–15° at 80.0% (380), 15–30° at 49.2% (65) and 30° or more at 2.9% (35);
curved words, with a letter at least half a letter-height off the line, at 13.5% (74); words of
1–2 letters at 91.9% (434). The 174 words tilted 15° or more or curved hold 131 of the 529 errors:
read right, they would lift T0 from 82.4% to at most 86.7%. In the same file, a rotation probe on
the two tilted "THE" photos in `samples/`: turned 45° counter-clockwise, 2523_9 reads
"THE" at confidence 0.964 and enters the JSON; turned 45° clockwise, 2020_1 reads "THE" at 0.591,
below τ. Turned other ways, 2020_1 gives wrong reads at higher confidence ("-" at 0.977, "6" at
0.913), so picking the angle by confidence alone would pick wrong.

### 1.2 Validation: 400 words from 147 photos

The 2,000 official training words are split by photo (and by look-alike cluster) into 1,600 for
training and 400 for validation. Case-insensitive unless marked CS. "P / R at τ": word precision and
recall once the JSON drops reads with confidence below τ = 0.9.

| Model | Accuracy | CS accuracy | CER | Char P / R | Mean edit distance | P / R at τ | Ledger |
|---|---|---|---|---|---|---|---|
| **docTR mobilenet, pretrained (shipped)** | **94.3** [91.3, 96.7] | 91.5 [87.3, 95.0] | 2.66 [1.27, 4.40] | 97.9 / 97.7 | 0.13 | 99.7 / 91.0 | `eval/val/val_onnx_rec@2cf89289` |
| docTR vgg16, pretrained | 96.0 [94.2, 97.8] | 93.5 [90.7, 96.3] | 1.38 [0.64, 2.31] | 99.1 / 98.8 | 0.07 | 98.9 / 93.3 | `eval/val/val_onnx_rec@d564ac30` |
| docTR PARSeq, pretrained (PyTorch) | 97.8 [96.3, 99.0] | 95.0 [92.4, 97.3] | 1.48 [0.43, 2.96] | 98.9 / 98.9 | 0.07 | 98.5 / 97.8 | `eval/val/val_doctr_parseq@77771ef9` |
| mobilenet fine-tuned, seed 0 | 94.3 [91.4, 96.6] | 91.3 [87.0, 94.7] | 2.91 [1.24, 5.37] | 97.5 / 97.9 | 0.14 | 99.4 / 86.0 | `eval/val/val_onnx_rec@40295b8b` |
| mobilenet fine-tuned, seed 1 | 94.8 [92.1, 97.0] | 91.8 [87.7, 95.0] | 2.81 [1.17, 5.11] | 97.7 / 97.8 | 0.14 | 99.7 / 86.0 | `eval/val/val_onnx_rec@2ab0cd11` |
| mobilenet fine-tuned, seed 2 | 94.0 [91.3, 96.5] | 91.0 [87.2, 94.5] | 3.37 [1.40, 6.29] | 97.2 / 97.4 | 0.17 | 99.2 / 87.3 | `eval/val/val_onnx_rec@18812f4a` |
| vgg16 fine-tuned, seed 0 | 96.8 [95.0, 98.4] | 94.5 [91.9, 97.0] | 1.33 [0.55, 2.36] | 99.2 / 98.8 | 0.07 | 99.7 / 91.8 | `eval/val/val_onnx_rec@64fed2f8` |

With the IIIT lexicons (the ground truth moved off index 0 first, see DATA_CARD), the shipped
model reaches 99.3% with the 50-word lexicon and 98.3% with the 1,000-word one
(`eval/val/val_onnx_rec@2cf89289`, `ci.lex50`, `ci.lex1k`).

### 1.3 Which recognizer ships

Two rules were written down before any model was trained (`training/ship_rule.py`):
1. A fine-tuned model is eligible only if its validation CER beats its own pretrained model, with
   a paired 95% CI that excludes 0, and its punctuation recall on CORD dev drops by at most 2 points.
2. Among eligible models, vgg16 wins only if it beats the mobilenet seed mean by more than the seed
   range, CI excluding 0. Otherwise mobilenet.

**Result: no fine-tuned model was eligible, so the pretrained docTR mobilenet ships** (`gate/ship-rule`).
Fine-tuning moved validation CER by −0.05 to +0.72 points, all with CIs that include 0. Almost all of
the mobilenet deficit comes from the 2 validation crops wider than 8:1, which the engine reads in
6:1 pieces while training squeezed them whole (`val_edits_wide` in `results/selection.json`). On
CORD receipt crops the fine-tunes were clearly better: CER 0.94% to 0.68–0.69% for the mobilenet
seeds, −0.25 to −0.26 points with every CI below 0, and 0.39% for fine-tuned vgg16 (`exp/cord-crop-cer`).

**Two biases pull in opposite directions.** The same validation set picked the recipe and the
checkpoints, which flatters the fine-tunes. And validation comes from IIIT-5K's training photos,
which docTR's undisclosed pretraining may include, which flatters the pretrained model: every
pretrained model reads 9–12 points better on validation than on test (mobilenet 94.3 against 82.4,
vgg16 96.0 against 87.0, PARSeq 97.8 against 88.0). Test views T2 and T3 carry neither bias. There
the mobilenet fine-tunes are within −0.9 to +0.8 points of the shipped model, every photo-clustered
paired CI includes 0 and every McNemar p is above 0.35; fine-tuned vgg16 reads the same as pretrained vgg16
(79.1 against 79.1 on T2, 75.1 against 75.3 on T3) (`results/test_report_test.json`, `vs_ref`).

**Power, stated after the fact.** With 400 validation words the paired CER intervals reach about
±1 point, so rule 1 could only detect a fine-tune that removed roughly a third of the pretrained
model's 2.66% CER. Both rules were kept as written rather than loosened once the numbers came in.

Two recipe changes were found one variable at a time, and both are training defaults:

| Change | Before | After | Ledger |
|---|---|---|---|
| Keep the pretrained BatchNorm statistics (`--freeze-bn`) | val CER 3.37% (scored inside training, where the pretrained model scores 3.17%; the engine's path, which splits wide crops, gives it 2.66%) | 2.97% | `exp/bn-drift` |
| Give IIIT labels back the punctuation the image shows (`--restore-punct`; 154 train, 37 val labels) | CORD punctuation recall 91.6% | 95.0% | `exp/punct-labels` |

**A licence-clean fine-tune (rule D).** IIIT-5K states no licence, so a model trained on it is for
evaluation only. Rule D asked whether a mobilenet fine-tuned on our synthetic words and CORD receipt
crops alone (`train.py --no-iiit`; CC BY 4.0 data on Apache-2.0 weights, with no IIIT image in
training; IIIT validation still chose its checkpoint) could replace the shipped model. It was written down before training (`training/d_rule.py`): every one of 3 seeds must
(1) lower CORD dev crop CER, CI < 0; (2) stay within +0.5 points on IIIT validation CER (upper CI
bound); (3) raise CORD dev end-to-end F1, CI > 0, each model at its own τ; (4) lose at most 2 points
of punctuation recall. Differences to the shipped model (`gate/d-rule`):

| Seed | CORD dev crop CER, points | IIIT val CER, points | CORD dev end-to-end F1, points (τ) | Punctuation recall, points |
|---|---|---|---|---|
| 0 | −0.32 [−0.54, −0.11] | +0.46 [−0.43, **+1.64**] | +2.84 [+1.87, +3.90] (0.75) | +2.48 |
| 1 | −0.20 [−0.41, −0.02] | +0.56 [−0.45, **+1.97**] | +2.65 [+1.70, +3.69] (0.80) | +1.74 |
| 2 | −0.37 [−0.59, −0.18] | +0.61 [−0.52, **+2.28**] | +3.12 [+2.19, +4.13] (0.75) | +2.36 |

**Result: fail on condition 2, so the pretrained model stays.** On receipts all three seeds are
clearly better, by about 3 points of end-to-end F1. On IIIT-5K they may be slightly worse, and 400
validation words cannot show they are not: the intervals are 2 to 3 points wide, and each upper
bound sits 1.2–1.7 points above its point estimate, so even an equivalent model could not have met
the +0.5 margin. A larger
validation set is the way to settle it (see the README's limitations). τ was tuned on the same
dev pages it is scored on, for both models alike.

**Latency switch.** Pretrained vgg16 halves the validation CER, so a third rule, set on 24 Dec after
the ship rule failed (vgg16's validation CER was known then, its speed was not), let it replace the
mobilenet if it met the speed budget: p95 ≤ 1.0 s and peak memory ≤ 1 GB on the typical page, in a
quiet window. That budget is our own; the assignment names no number. It took 1.97 s and 1,071 MB, so the mobilenet ships (`bench/bench#1`).

## 2. Whole pages: CORD-v2 receipts

`python -m training.cord_eval`. A predicted word counts when it matches one ground-truth word at
IoU ≥ 0.5. τ = 0.9 was chosen on the dev photos (maximum end-to-end F1 on a 0.05 grid,
`gate/tau`) and frozen before the single test run.

| Precision / recall / F1 | Test: 100 photos, 2,356 words (`eval/cord-test`) | Dev: 98 photos, 2,132 words (`eval/cord-dev`) |
|---|---|---|
| Detection, every box read as text | 65.5 / 94.4 / 77.3 | 64.4 / 95.1 / 76.8 |
| Detection, JSON words only | 90.7 / 82.4 / 86.3 | 90.4 / 86.4 / 88.4 |
| End to end, exact text | 86.4 / 78.5 / **82.3** [79.0, 85.3] | 86.6 / 82.7 / 84.6 [82.1, 87.0] |
| End to end, case-insensitive | 86.6 / 78.8 / 82.5 | 86.6 / 82.8 / 84.7 |

Without the τ cut, dev F1 is 69.8: most of the detector's extra boxes read as junk with low
confidence. Some dev words contain a space ("SUB TOTAL") and can never match one detected word, so
recall cannot reach 100%.

## 3. Text removal

| Check | Result | Ledger |
|---|---|---|
| Tesseract 5.4 (a different OCR engine) on the 100 CORD test receipts: ground-truth words of ≥ 3 characters it reads on the original and again on our output. It reads only 990 of the 1,914 such words even on the originals, so this checks those 990: 0 of 990 puts the residual below about 0.3% (95%, rule of three, words treated as independent) | **0 of 990** | `gate/redaction-residual` |
| Golden pages (two invoices, one with a colour banner; light-on-dark, small text, rotated): words of ≥ 3 alphanumerics our own engine re-reads | 0 | `gate/tests` |
| Faint copy left inside the original glyphs (95th percentile of the colour difference to the local background, worst word) | 0.0 (was 9.75 with TELEA, 107 on the typical page) | `exp/inpaint-ns` |
| Small print on synthetic A4 pages at 300 dpi (read at 0.29×): words keeping more than half their ink after removal, by capital height. Ordinary spacing: 14 of 7,802 at 8 px, 2 at 10 px, 1 at 12 px, 0 from 14 px. Dense 1 px-stroke print: 98.8% at 8 px, 14.0 / 23.4 / 13.1% at 10 / 12 / 14 px, 0 from 16 px. Same dense pages cut in half: 6.1% at 8 px, 0 at 12 px. A known limit, not fixed (README, Limitations) | 0 from 16 px capitals | `exp/large-page-small-text` |

Navier–Stokes inpainting replaced TELEA, and every box is masked before any is filled: TELEA carried
the masked text's own colour into the fill, and filling boxes one at a time let a word borrow ink
from its unmasked neighbour.

## 4. Speed and memory

`python -m training.benchmark`: the whole CLI path (read, remove text, verify) on one page, 200
timed runs after 10 warm-up runs. The limits (p95 ≤ 1.0 s, peak memory ≤ 1 GB) are a budget we set
before measuring; the assignment names none.

| Page | Recognizer | p50 | p95 | Peak memory | Ledger |
|---|---|---|---|---|---|
| `tests/pages/typical_invoice.png` (in `samples/` when measured), 1700×2200, 235 printed words (231 in its JSON), quiet machine | **mobilenet (shipped)** | 0.69 s | **0.92 s** | 831 MB | `bench/bench#0` |
| same | vgg16 | 1.81 s | 1.97 s | 1,071 MB | `bench/bench#1` |
| dense synthetic page, ~650 words, busy machine, 5 runs, measured 24 Dec before the spinning and Navier–Stokes fixes below (reported, not gated) | mobilenet | 4.46 s | 4.93 s | 788 MB | `bench/bench_dense_24dec#0` |

What made it fast enough, each measured before and after:

| Change | Before | After | Ledger |
|---|---|---|---|
| `allow_spinning=0`: the two ONNX sessions run back to back, and a spinning idle pool stole the other's cores | invoice 870 ms, dense 2.15 s | 404 ms, 1.56 s | `exp/ort-spinning` |
| Navier–Stokes inpainting per region, shared mask | typical-page inpaint 268 ms | 218 ms | `exp/inpaint-ns` |
| Thread count: ORT's default against 4, 8 and 16 (24 Dec engine) | default p95 0.89 s | 1.06–1.16 s (12 runs each, busy machine), so the default stays | `exp/threads` |
| INT8 (static QDQ, LSTM kept FP32) | — | failed its agreement checks against FP32: recognizer reads agree on 96.2% of 5,088 crops (gate 99%); detector keeps 47% of boxes at IoU 0.9 (gate 99%). End-to-end F1 at τ = 0 rose 69.9 → 74.8 (on the earlier 24 Dec engine), because INT8 keeps fewer boxes; at τ = 0.9, and its speed, were not measured. Shipped as FP32 only | `gate/int8` |

On the dense page, inpainting is the largest stage: 0.84 s of 1.56 s in the profile taken with
TELEA (`bench/profile/dense`). Measured back to back in one session, the switch to Navier–Stokes
took it from 1.13 s to 0.73 s (`exp/inpaint-ns`).

Speed was measured on one fast CPU. With 4 threads the typical page took 1.08 s at p95 (12 runs,
busy machine, `exp/threads`), over the budget, so expect roughly that on a 4-core server. ONNX
Runtime against docTR's PyTorch predictor was not benchmarked under controlled conditions.

## 5. Other measured decisions

| Question | Answer | Ledger |
|---|---|---|
| Which confidence decides τ? | docTR's: the weakest character, each scored by the best step of its run. Our first version took the weakest of all 32 steps, blanks included. CORD dev F1 +2.04 [+1.25, +2.86] points | `exp/confidence-def` |
| Grayscale and sharpening (the spec's preprocessing steps) | Implemented, off by default: on word crops within noise (CER −0.10 [−0.84, +0.57] points); on CORD dev pages grayscale+sharpen +0.83 [−0.11, +1.74] points F1 | `exp/preproc-ablation` |
| Small images | Never enlarged to fill the canvas (CLI words equal to the label: 1% → 83%); re-read at up to 2× when the median box is under 14 px (small-page recall 0.75 → 0.96) | `exp/crop-mode`, `exp/two-pass` |
| Very wide crops (wider than 8:1) | Split into 6:1 pieces with 50% overlap and merged, as docTR does (`www.TopStockResearch.com` read whole: `wmmopsiodinesendh.con`) | `exp/wide-crop` |
| Does our engine match docTR? | Box post-processing: 100% of boxes at IoU ≥ 0.95. Preprocessing: 98.75% identical reads, CER difference 0.00. ONNX export: max logit difference 0.0006 | `exp/db-parity`, `exp/preprocess-parity`, `gate/export-parity` |

Limitations are listed in the README.
