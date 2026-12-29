# Exploratory Data Analysis: IIIT-5K Words

What the training data looks like, where it is weak, and which design decision each finding led to,
figure by figure.

Every figure is reproducible with `python -m training.data && python -m training.eda`; F16 and F17 read the one test run (`python -m training.eda --results`). The numbers come from `results/eda/summary.json`, the `audit/` CSVs and `results/test_report_test.json`. The `audit/` folder is not included, because it lists IIIT-5K file names and labels; the two commands above rebuild it from the raw data.

Each figure answers one question and drives one design decision.

Figures F1, F9 and the paired-image view of F11 show IIIT crops. They are kept locally in `results/eda/private/` and are **not distributed**, because IIIT-5K has no licence; see `DATA_CARD.md`. The only IIIT images in this package are the 50 test examples in `samples/`, their CLI outputs and answer images in `samples/outputs/`, the gallery `samples/README.md` that shows them, the README figure `docs/before_after.png`, made from 8 of them, and `docs/pipeline.png`, which follows one of them (529_3) through the engine. Every figure in this document is an aggregate.

## Headline findings

| # | Finding | Decision it drives |
|---|---|---|
| 1 | **The official split leaks.** 40 test images are near-copies of a train image (pHash ≤6 bits). 1033 test images share both scene and word with train. | Report four nested test views, T0–T3. T3 (531 images: new photo, new word) is the fair generalization number. |
| 2 | **The lexicons leak.** The ground truth is the first entry in 100% of the 50- and 1k-word lexicons. | Shuffle with seed 0 (this leaves 1.8% at position 0, chance level); test that moving the GT last changes nothing. |
| 3 | **Labels carry no punctuation and few digits.** 8 glyphs occur fewer than 30 times in train (q = 1). | A replay set of synthetic amounts, dates and IDs plus CORD crops; a punctuation-recall gate. |
| 4 | **Scene text, not documents.** 53% of images are light-on-dark, and colour varies widely. | Inversion augmentation. Grayscale is only an ablation. Text removal never assumes dark text. |
| 5 | **Size and shape vary widely.** 45% of crops are shorter than 32 px (43% are upscaled to fit 32×128), and 13% are wider than 4:1. | Aspect-preserving resize, padded right/bottom. Crops wider than 8:1 (28) are read in overlapping pieces and reported as a slice. |
| 6 | **Every label fits CTC.** The worst case is 24 required steps (length plus repeated pairs), within T = 32. | No label is silently dropped by `zero_infinity`. |

## F2: Word length
![F2](../results/eda/F02_length.png)

**Finding.**
- Train and test have the same length distribution, with a mode of 3–5 characters. The longest label has 22 characters.
- CTC needs L + repeated pairs ≤ T = 32 output steps. The worst case here needs 24.

**Decision.** Length buckets stratify the validation split, and the feasibility gate in `train.py --sanity` asserts 100% of labels are feasible.

## F3: Crop size
![F3](../results/eda/F03_size.png)

**Finding.**
- Widths range from 6 to 2836 px and heights from 10 to 772 px: 2.5 orders of magnitude.
- 45% of crops are shorter than the model's 32 px input height. 42.6% are upscaled: they are both shorter than 32 px and narrower than 128 px. Wide short crops are still scaled down, because the width limit binds first.

**Decision.** Aspect-preserving resize to 32×128, using INTER_AREA when shrinking and INTER_LINEAR when enlarging, then zero padding on the right and bottom. This is what docTR's pretrained recognizer saw.

## F4: Character height vs document text
![F4](../results/eda/F04_char_height.png)

**Finding.**
- The median character box is 24 px. 22% are under 16 px and 18% are 48 px or more. About half (51%) are taller than the invoice band.
- Invoice body text scanned at 200 dpi is roughly 15–23 px (an estimate).

**Decision.** Cap the detector's long side so document text reaches the recognizer at a scale the training data covers. Report accuracy sliced by character height.

## F5: Aspect ratio
![F5](../results/eda/F05_aspect.png)

**Finding.**
- 628 crops (13%) are wider than 4:1. They fill the 128 px width and end up shorter than 32 px.
- 11 train and 17 test crops are wider than 8:1.

**Decision.** Crops wider than 8:1 are read in overlapping 6:1 pieces whose texts are merged, as docTR does. Read whole, such a crop leaves glyphs a few pixels tall: `www.TopStockResearch.com` came back as garbage, while its pieces read exactly. Only 28 IIIT crops are affected, but invoices are full of long tokens (URLs, tax IDs, IBANs). The 28 crops are also reported as a slice.

## F6: Character frequency
![F6](../results/eda/F06_char_freq.png)

**Finding.** A long tail of rare glyphs in train (case-sensitive counts): J 27, Z 16, X 15, x 5, z 5, j 2, Q 2, q 1.

**Decision.**
- Accuracy on these glyphs cannot be estimated on validation, so they are reported as "low n".
- Synthetic replay oversamples them, and digits too.

## F7: Case type and polarity
![F7](../results/eda/F07_case_polarity.png)

**Finding.**
- Case mix: UPPER 46%, Title 23%, lower 17%, digits 11%, mixed 3%. Test matches train.
- 53% of images are light text on a dark background, and this holds across case types.

**Decision.**
- Train on the case-sensitive `chars` labels (`GroundTruth` is uppercase only).
- Report both case-sensitive and case-insensitive accuracy.
- Use inversion augmentation, and pick the stroke-mask polarity for text removal from the border colour.

## F8: Image quality
![F8](../results/eda/F08_quality.png)

**Finding.**
- Colour is common and informative.
- Contrast and sharpness have a thin low-quality tail. The flags (contrast below 0.15, the bottom 1% of blur) cover at most 3% of train.

**Decision.**
- Grayscale and sharpening are implemented, but ablated and off by default.
- Quality tails become reported slices. Test images are never dropped.

## F10: Crop tightness
![F10](../results/eda/F10_fill.png)

**Finding.** The word box (around all character boxes, clipped to the image) covers a median 77% of the crop. IIIT crops are tight.

**Decision.** Detector crops get only about 10% height padding, so they look like the training data.

## F11: Leakage between the official train and test splits
![F11](../results/eda/F11_leakage.png)

**Finding.**
- 40 test images lie within 6 bits (out of 64) of a train image.
- By pHash distance, train–test pairs number 2 at ≤2 bits, 14 at ≤4 and 43 at ≤6. 38 of the 43 share the label.
- In this data every distance is even: when the 64 DCT values are distinct, each hash has exactly 32 one-bits, so two hashes differ in an even number of places. Ties would break this, so it is checked rather than assumed.
- Between 7 and 10 bits the matches are mixed. A probe with NCC and RGB difference could not separate "same photo, recropped" from "same word, another photo". So T2 conservatively also drops any test image within 10 bits of a train image **with the same word** (129 test images).

**Decision.** Test view T1 removes them. The same rule (≤6 bits, or ≤10 bits with the same word) groups look-alikes in the train/val split and guards replay↔test.

## F12: How much of test was seen in train
![F12](../results/eda/F12_scenes_views.png)

**Finding.** Of the 3000 test images:

| Scene | Word | Images |
|---|---|---|
| Seen in train | Seen in train | 1033 |
| Seen | New | 1034 |
| New | Seen | 402 |
| New | New | 531 |

509 scene IDs appear in both splits.

**Decision.** Report every number on all four views:

| View | Images | Definition |
|---|---|---|
| T0 | 3000 | Official split |
| T1 | 2960 | No near-duplicates |
| T2 | 915 | T1, no same-word look-alike (≤10 bits), and a new scene |
| T3 | 531 | T2 plus a new word |

## F13: Lexicons
![F13](../results/eda/F13_lexicon.png)

**Finding.**
- The ground truth is always the first lexicon entry. After a seeded shuffle, it lands first 1.8% of the time (chance is 1/50).
- The 0.5M-word lexicon misses 22% of test words.

**Decision.** Lexicon-free results are primary. The 50- and 1k-word lexicon rows are reported. The 0.5M lexicon is off by default.

## F14: Domain gap between IIIT-5K and documents
![F14](../results/eda/F14_domain_gap.png)

**Finding.**
- IIIT-5K labels hold no punctuation at all, and digits are 7% of their characters. In CORD receipt crops digits are 37% and punctuation 9%. In our synthetic invoice words they are 45% and 12%.
- 88% of IIIT-5K words are letters only. Among CORD words that share is 46%, and 38% of them hold punctuation (amounts such as `75,000`, dates, codes).
- FATURA was not used: CORD covers the receipt layout, and the synthetic set covers invoice fields.

**Decision.** Fine-tuning replays CORD and synthetic words 1:1 with IIIT-5K, so the model keeps punctuation and digits. Punctuation recall on CORD dev is gated: it may drop at most 2 points.

## F15: Split parity
![F15](../results/eda/F15_split_parity.png)

**Finding.**
- Validation has 400 crops. It is group-disjoint from train by scene and by look-alike cluster.
- Seeds 0–3 failed the parity rule: each had a case-mix gap above 5 points (5.1, 12.2, 8.1, 9.9), and seeds 1–2 also a polarity gap. Seed 4 passed.
- Seed 4, train vs val: χ² p-values length 1.00, case 0.15, polarity 0.61, aspect 0.25; largest bin gap 4.75 points (case); KS on log-aspect p = 0.41.
- Validation has no `q`, `x` or `z`. Those glyphs cannot be scored on val and are reported as "low n".

**Decision.** Use seed 4. All five attempts are logged in `data/splits.json`, and `check_data.py` recomputes the parity instead of trusting the stored flag.

## F16: Where the shipped recognizer fails on test
![F16](../results/eda/F16_slices.png)

**Finding.**
- 82.4% of the 3,000 test words are read exactly (case-insensitive). The nested views fall to 71.4% (T2) and 66.9% (T3), as the photos and words get further from IIIT-5K train.
- Words that also occur in our 1,600-word training split are read at 88.0%, others at 77.9%; test photos whose scene id is in that split at 86.1%, others at 77.8%. docTR does not disclose its pretraining data, so part of this gap may be memorization.
- Accuracy falls with length (1–2 characters 91.9%, 10+ characters 69.9%) and is lowest for upper-case (78.9%) and mixed-case (72.5%) words; digits are read at 95.4%.
- Polarity hardly matters (84% dark on light, 81% light on dark). Crops wider than 8:1 (17 words) are too few to judge.

**Decision.** T2 and T3 are reported next to the official number as the fair measure for unseen text. No slice is weak enough on its own to justify a targeted fix; the errors are spread across long words, capitals and look-alike letters (F17).

## F17: Character confusions on test
![F17](../results/eda/F17_confusions.png)

**Finding.**
- The shipped recognizer makes 955 character substitutions on the 3,000 test words (case kept, alphanumerics only).
- 182 of them (19%) only change the case of a letter, such as `O` read as `o` or `c` as `C`. The letters o, c and s have the same shape in both cases; only their size next to other letters tells them apart.
- The rest are look-alike shapes: `C`/`G`, `r`/`n`, `a`/`e`/`o`, `L`/`E`, `R`/`B`. No single pair accounts for more than 1.5% of the substitutions.

**Decision.** Case-insensitive accuracy is the primary IIIT number, as in the literature, and case-sensitive is reported beside it. No confusion is frequent enough to justify a targeted fix.

## Limits of the data

| Limit | Consequence |
|---|---|
| Recognition only: no page images, no word boxes | The detector cannot be trained or evaluated on IIIT. End-to-end evaluation uses CORD. |
| Scene text, not documents | There is a domain gap to invoices; F14 measures it against CORD and our synthetic words. |
| No punctuation; few digits | Replay set plus punctuation and digit slices. |
| 2000 training words, 679 scenes | Training from scratch is not viable, so we start from pretrained weights. Validation has low power, so the model is chosen on CER with seed variance. |
| English, Latin script only | Other scripts are detected and their text removed, but not read. |
| No licence stated | Weights are labelled "evaluation use"; only the 50 test examples in `samples/` are distributed. |
