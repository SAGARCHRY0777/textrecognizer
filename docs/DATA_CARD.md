# Data Card

For a reader who needs to know what data was used, under which licence, how it was checked, and what
it cannot support.

This card follows the structure of Gebru et al., "Datasheets for Datasets".

All IIIT-5K counts were measured on 23 Dec by read-only checks over every image (`training/data.py`; the gates in `training/check_data.py` recompute them).

## 1. Motivation
- **IIIT-5K Words** (Mishra, Alahari & Jawahar, BMVC 2012) is the training and evaluation set mandated for the recognizer.
- **The replay set** (OFL-font synthetic words, plus CORD receipt crops) exists for one reason: IIIT labels contain no punctuation and few digits. Fine-tuning on IIIT alone would teach the model to drop the `. , $ -` that invoices need.
- **CORD-v2 pages** are where the parts IIIT-5K cannot test are measured: IIIT-5K has word crops only, with no pages or word boxes, so the detector, τ, the end-to-end JSON and text removal are measured on CORD. `docs/REPORT.md` (section 4) gives every reason for the three datasets.

## 2. Composition

| Set | Images | Content | Labels |
|---|---|---|---|
| IIIT-5K train | 2000 crops from 679 scenes | Cropped scene-text words | `GroundTruth` (uppercase), `chars` (case-sensitive), one `charBB` box per character |
| IIIT-5K test | 3000 crops | Same | Same |
| Lexicons | Per image, 50 and 1k words, plus a 0.5M global list | Candidate words | GT at index 0 in **100%** of rows (fixed by shuffling with seed 0) |
| Synthetic replay | 12,000 words (`results/replay_leak.json`) | Amounts, dates, IDs and random strings rendered in OFL fonts | Exact (rendered) |
| CORD crops | 18,119 train crops for replay (`results/replay_leak.json`); 2,088 dev crops from 98 photos for the punctuation gate (`results/experiments/cord_crop_cer.json`); the test split is never cut into crops | Receipt words | CC BY 4.0 annotations |

**Which data each step uses, and where it lives.** The IIIT-5K download sits in `../data`, beside
the project folder, and is only read; CORD-v2 is downloaded to `data/cord_raw/`. Everything made
from them goes to `data/` inside the project.
Neither folder is in this package; the commands to rebuild `data/` are in the README
(Reproduce training and evaluation).

| Step | Data | Raw files (IIIT-5K in `../data`) | Made from them, in `data/` | Made by |
|---|---|---|---|---|
| Training | IIIT-5K training split minus validation: 1,600 words | `IIIT5K-Word_V3.0/IIIT5K/train/` (2,000 PNGs), `traindata.csv`, `trainCharBound.csv` | `splits.json` (seed 4); `packed/iiit_train_x.npy`, `packed/iiit_train_y.npy` | `training.data`, then `training.pack iiit` |
| Training (replay) | 12,000 synthetic words | none: rendered from the fonts in `training/fonts/` | `packed/synth_x.npy`, `packed/synth_y.npy` | `training.synth` |
| Training (replay) | 18,119 CORD-v2 word crops | Hugging Face `naver-clova-ix/cord-v2`, revision 7f0115a, downloaded to `data/cord_raw/data/train-*.parquet` | `packed/cord_train_x.npy`, `packed/cord_train_y.npy` | `training.cord` |
| Validation | 400 IIIT-5K training words, split off by photo and look-alike cluster | as for training | `splits.json`; `packed/iiit_val_x.npy`, `packed/iiit_val_y.npy` | `training.data`, `training.pack iiit` |
| Validation (punctuation check, τ) | 98 CORD-v2 dev photos: 2,088 crops, and the whole pages | `data/cord_raw/data/validation-*.parquet` | `packed/cord_dev_x.npy`, `packed/cord_dev_y.npy` | `training.cord`; τ by `training.tau` |
| Test, once per model | IIIT-5K test: 3,000 words, views T0–T3 | `IIIT5K-Word_V3.0/IIIT5K/test/` (3,000 PNGs), `testdata.csv`, `testCharBound.csv` | `test_views.json` | `training.data`; scored by `training.evaluate --split test` |
| Test, once | 100 CORD-v2 test photos, end to end and text removal | `data/cord_raw/data/test-*.parquet` | none: never cut into crops | `training.cord_eval --split test`, `training.residual` |

The results of each step are in `results/` (validation: `results/eval/`; IIIT-5K test:
`results/test_report_test.json`; CORD: `results/cord_dev.json`, `results/cord_test.json`). No model
was trained on IIIT-5K alone: each fine-tune on IIIT-5K mixed every IIIT-5K training word with one
replay word, and the licence-clean models trained on the two replay sets only (the 400 IIIT-5K
validation words still chose their checkpoint). The shipped recognizer is docTR's
pretrained model, trained by docTR on data it does not disclose.

**IIIT-5K profile:**
- **Charset:** 62 classes `[0-9A-Za-z]`; no punctuation, no whitespace.
- **Word length:** 1–22, mean 4.8.
- **Case:** UPPER 46%, Title 23%, lower 17%, digits 11%, mixed 3%.
- **Image size:** width 6–2836 px, height 10–772 px. 45% are shorter than 32 px (42.6% are upscaled to fit 32×128); 13% have aspect >4; 28 crops (11 train, 17 test) have aspect >8.
- **Polarity:** light-on-dark 53%. **Colour (Hasler–Süsstrunk):** 32% near-grey (<15), 28% quite or highly colourful (≥59).
- **Rare glyphs (case-sensitive train counts):** q 1, j 2, Q 2, x/z 5.
- **Digits:** 6–9 are each about 0.5% of characters or less (0.34–0.51% in train).
- **Seen words:** 48% of test words also appear in train.
- **Lexicon coverage:** 22% of test GT is missing from the 0.5M lexicon.

## 3. Collection and quality checks

| Check | Train | Test |
|---|---|---|
| Files ↔ CSV rows, decode failures, exact duplicates | 0 / 0 / 0 | 0 / 0 / 0 |
| Label issues (non-alnum, whitespace, GT≠upper(chars), charBB count) | 0 | 0 |
| Non-monotonic character order (±2 px) | 4 in total | |
| Tiny (<12 px) / near-blank | 4 / 0 | 11 / 1 |
| CSV equals `.mat` | yes | yes |

**Leakage in the official split:**
- **Near-duplicates:** 43 train/test pairs at pHash Hamming ≤6 (38 with the same label), touching 40 test images. 14 pairs are at ≤4 and 2 at ≤2. Example: `train/2059_4` and `test/2059_6` ("SHORTLY"), the same sign cropped twice, 4 bits apart.
- **Same-word look-alikes:** 129 test images lie within 10 bits of a train image with the same word. Between 7 and 10 bits, a recrop of the same photo cannot be told apart from another photo of the same word, so these are treated as look-alikes.
- **Shared scenes:** 509 scene IDs appear in both splits.

**Test views reported:**

| View | Images | Definition |
|---|---|---|
| T0 | 3000 | Official split |
| T1 | 2960 | Near-dup-free |
| T2 | 915 | T1, no same-word look-alike, and scene-disjoint |
| T3 | 531 | T2 and unseen word |

## 4. Preprocessing, cleaning and labelling
- **Labels:** the recognizer trains on the case-sensitive `chars` field. `GroundTruth` is uppercase only.
- **Label audit (test labels, before the single test run):** `training/label_audit.py` picks candidates from signals independent of the shipped recognizer: the label-rule flags (15) and the cases where two zero-shot models we neither trained nor ship (docTR's pretrained vgg16 CRNN and PARSeq) agree, both with confidence ≥ 0.9, on a case-folded reading that differs from the label (22). 37 candidates, under the cap of 50; each was reviewed one at a time against its crop by an AI coding assistant, at the author's request, before the single test run (keep / relabel / drop, with a reason). The Long & Yao re-annotation was not used: it is not available offline here and states no licence. The script refuses to run if the vgg16 file ever becomes the shipped recognizer.
- **Test labels:** never chosen by our model. Results are reported on original labels (primary) and audited labels. The audited file is frozen by its sha256 before the single test run, and every test run logs that sha. Review: 24 kept, 11 relabelled, 2 dropped as unreadable; the changed names are listed in `results/test_report_test.json` (no images).
- **Validation split:** StratifiedGroupKFold(5). Groups are sceneId joined with look-alike clusters (pHash ≤6, or ≤10 with the same word); strata are length buckets. Parity rule: χ² p ≥0.01 and every bin within 5 points, with bins of expected count <5 merged. Seeds 0–3 failed on case mix; **seed 4** passed: 400 val crops, p = 1.00 / 0.15 / 0.61 / 0.25 (length / case / polarity / aspect), KS log-aspect p = 0.41. Val has no `q`, `x` or `z`.
- **Replay data:** no replay image looks like an IIIT test image (pHash rule above; 0 hits in `results/replay_leak.json`). The synthetic words share no word with IIIT test. CORD's receipt words are real text, so common words overlap: 1,485 of the 3,000 test words occur in IIIT train or the replay words (slice `word_in_train_or_replay` in `results/test_report_test.json`, where they are read at 87.4% against 77.4% for the rest).
- **CORD splits:** CORD stores some photos in two splits (re-encoded copies). A train photo that is also in dev or test, and a dev photo that is also in test, are dropped (`training/cord.py`), so CORD test stays fully held out.

## 5. Uses
- **Intended:** training and evaluating an English printed-text recognizer; removing detected text from images.
- **Out of scope:** handwriting; non-Latin scripts (detected and removed, but not read); rotated pages without deskew; small print on large pages (capitals under about 1/220 of the page's long side; see the README's limitations).

## 6. Distribution and licences

| Item | Licence | Consequence |
|---|---|---|
| IIIT-5K | **No licence stated**; citation requested; images harvested from Google | Weights tuned on it are labelled **"evaluation use"**. 50 test images ship in `samples/` as examples, by the author's choice, with the CLI's outputs, an answer image for each, their labels and every model's read (`scripts/make_examples.py`; the gallery `samples/README.md` shows them), 8 of them in the README figure `docs/before_after.png`, and one (529_3) in `docs/pipeline.png`; no other IIIT image is in this ZIP or the docs |
| docTR pretrained weights | Apache-2.0; pretraining data undisclosed | Shipped (detector and recognizer); the caveat is stated |
| CORD | CC BY 4.0 ([licence](https://creativecommons.org/licenses/by/4.0/)) | Attribution: Park, Shin, Lee, Lee, Surh, Seo and Lee, "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing", Document Intelligence Workshop at NeurIPS 2019; data from Hugging Face `naver-clova-ix/cord-v2`, revision 7f0115a. Changes: train-split words cut into crops for replay training; dev photos used to tune τ and, cut into crops, for the punctuation check; test photos used only for the single evaluation. No CORD image is included in this package |
| Synthetic words | Our renders; fonts under OFL (licence files kept in `training/fonts/`) | Free to use |

**Better, but excluded for licence:**

| Dataset | Licence |
|---|---|
| Union14M | NC or unknown sources |
| SynthText | NC |
| MJSynth | No licence |
| SynthAdd | Academic only |
| FUNSD | NC |
| XFUND | NC-SA |
| Total-Text | NC |
| ArT / LSVT | NC |
| IAM | NC |
| HierText | ShareAlike |
| IIIT-ILST | Research-only |

## 7. Maintenance
- **Provenance:** every derived artifact records what it was built from, and the gates recompute it:
  `data/meta.json` (sha256 of the raw inputs, the lexicon-shuffle seed), `data/splits.json` (split seed
  and the manifest sha256), `data/packed/*_meta.json` (per-row source sha256 and the packed files' sha256),
  `training/fonts/fonts.lock.json` (font sha256s), and each training run's `runs/<id>/meta.json` (every
  argument, seed included, and the torch version). Package versions are pinned in `requirements.txt`.
- **Staleness:** a stale artifact fails `pytest training/check_data.py`.
- **Version control:** DVC is not used (single machine, 113 MB, read-only raw data). Add it when a second person or a remote is involved.
