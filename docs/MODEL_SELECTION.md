# Model and Tool Selection

Which options were considered for each part of the system, why each lost or won, and the record of
every decision.

**How the choice was made.** 168 options were catalogued: 72 models and toolkits, and 96 datasets, inpainting methods, runtimes, preprocessing steps and metrics. Each option's code licence and weights licence were checked separately at the source. The catalogue itself is not included; this page keeps its outcome.

Three end-to-end approaches were compared on weighted criteria: spec fit 20%, delivery risk 20%, accuracy 20%, CPU cost 15%, ML depth 15%, licensing 10%.

| Approach | Score |
|---|---|
| Fine-tune docTR | **7.95** |
| Custom CRNN from scratch | 7.30 |
| PaddleOCR | 6.40 |

A licence filter (open source **and** commercially usable) and a failure-mode review were applied afterwards.

Every option is classified as:
- **SELECTED**
- **ALTERNATIVE**: viable, but lost on a stated criterion.
- **REJECTED**: technical reason.
- **EXCLUDED**: better on paper, but the licence forbids commercial use.

> Written 23 Dec, before any training, and updated as decisions were measured. `RESULTS.md` holds the measured results and overrides any estimate here. Speed and accuracy figures for tools not run in this project are marked *(published)*: they come from those projects' own benchmarks and were not measured here.

## Summary table

| Component | SELECTED | ALTERNATIVE | REJECTED (why) | EXCLUDED: licence (what it would have bought) |
|---|---|---|---|---|
| Text detector | docTR `db_mobilenet_v3_large` (DBNet, word-level, 4.2M params, Apache-2.0) | `db_resnet50` (better precision, ~2.2× slower *(published, docTR model zoo)*; not run here); `linknet_resnet18`; PP-OCR det (line-level) | EAST (GPL-3.0); CRAFT (weights unlicensed); original DBNet repo (no LICENSE file); MSER (misses text) | Surya (OpenRAIL: layout and reading order) |
| Recognizer | docTR CRNN, CTC: `crnn_mobilenet_v3_large` vs `crnn_vgg16_bn`, decided by a pre-declared rule (ADR-2) | PARSeq (attention decoder, ~19× slower on CPU *(published, docTR model zoo)*; scored on IIIT-5K in `RESULTS.md`); SVTRv2 (strongest on paper, but Union14M provenance) | ViTSTR, MASTER, SAR (17–61× slower *(published, docTR model zoo)*); TrOCR (334M+ params); from-scratch CRNN (2,000 training words are far too few to learn a recognizer) | ABINet (NC); MGP-STR (research-only); CLIP4STR and PARSeq real-data weights (Union14M sources are NC or unknown) |
| Toolkit | docTR 1.2.0 for training; our own ONNX Runtime code for inference | OnnxTR (used as a parity reference only); RapidOCR; Tesseract 5 (used here as the independent check of text removal, not as an OCR baseline) | keras-ocr (last release Nov 2023, TF ≤2.15); EasyOCR (slower on CPU); MMOCR (inactive); Calamari (GPL-3.0) | MinerU (AGPL) |
| VLMs (17 surveyed) | none | none | Florence-2, Qwen3-VL-2B, olmOCR-2, Donut and others: seconds per page on CPU, no reliable word boxes, can hallucinate | Nougat (NC); Qwen2.5-VL-3B (research); Chandra (OpenRAIL) |
| Training data | IIIT-5K train (mandated); replay set of OFL-font synthetic words plus CORD crops (CC BY 4.0) | TextOCR (CC BY 4.0; future work) | none | Union14M (our estimate +1–3 pt, not measured); SynthText (NC); MJSynth (no licence); FUNSD (NC); IAM (NC); HierText (ShareAlike) |
| Inpainting | `cv2.inpaint` Navier–Stokes (NS) per region, with a median-ring fill fallback | TELEA (left a faint ghost: see ADR-6); MI-GAN (MIT code and weights); LaMa (Apache-2.0, slow on CPU) | Blur and pixelation (reversible: McPherson et al. 2016 recovered obfuscated content with neural networks); Stable Diffusion (hallucinates text); PatchMatch (copies glyphs into the hole) | MAT, EraseNet, ViTEraser (NC) |
| CPU runtime | ONNX Runtime (MIT), `ORT_ENABLE_ALL` at load time | OpenVINO (slower than ORT FP32 *(published, OnnxTR benchmark)*) | IPEX (end of life); TorchScript; TFLite / ncnn / TVM (a second toolchain) | none |
| Quantization | ORT static QDQ S8S8 per-channel, Conv/MatMul only; INT8 is **opt-in** | NNCF | Dynamic INT8 for the CRNN; FP16 on CPU (ORT casts it back to FP32) | none |
| Edit distance | rapidfuzz (MIT) | numpy DP | none | python-Levenshtein (GPL) |
| Augmentation | docTR transforms | straug (Apache-2.0) | imgaug (dead); albumentations (archived) | AlbumentationsX (AGPL) |

## Decision records

**ADR-1: Two stages (word detector + crop recognizer), not end-to-end.**
- **Why:** IIIT-5K contains only cropped words, so only the recognizer can be trained on it. The detector must come pretrained. DBNet gives native word boxes, which is exactly the spec's output.
- **Cost:** the detector's errors are not reduced by our training. We measure them end-to-end on CORD.

**ADR-2: CTC CRNN, choice made by a rule fixed before any results.**
- **The rules:** fine-tune `crnn_mobilenet_v3_large` (3 seeds) and `crnn_vgg16_bn` (1 seed). Rule 1: a fine-tune is eligible only if its validation CER beats its own pretrained model with a paired-bootstrap 95% CI excluding 0, and its CORD dev punctuation recall drops by at most 2 pt. Rule 2: among eligible models, ship mobilenet unless vgg16 beats the mobilenet seed mean on validation CER by more than the seed range, **and** the paired-bootstrap 95% CI excludes 0.
- **Result:** no fine-tune passed rule 1, so docTR's pretrained mobilenet ships (`RESULTS.md` §1.3).
- **Why CTC:** non-autoregressive, so it is fast on CPU and simple to export to ONNX and INT8.
- **Why CER, not word accuracy:** validation has about 400 crops, so a single word moves accuracy by 0.25 pt.

**ADR-3: Keep docTR's 126-character `french` vocabulary.**
- **Why:** no head re-initialization, and invoices need `$ . , / -`.
- **IIIT scoring:** decode with the full vocabulary, then filter both prediction and ground truth to 62 (case-sensitive) or 36 (case-insensitive) characters. This is the PARSeq protocol.

**ADR-4: Fine-tune with replay.**
- IIIT labels drop punctuation, so fine-tuning on IIIT alone would teach the model to drop `. , $`.
- A 1:1 replay set (OFL-font synthetic amounts, dates and IDs, plus CORD crops), with LR ÷10, guards against this.
- **Gate:** punctuation character recall on CORD dev may drop by at most 2 pt.

**ADR-5: Preprocessing.**
- **Always on:** aspect-preserving resize plus padding.
- **Implemented as the spec requires, exposed as CLI flags, off by default:** grayscale and unsharp mask.
- **Ablation (24 Dec, `results/experiments/preproc_ablation.json`):** on the 400 IIIT val word crops every
  variant is within noise (both steps: CER −0.10 pt [−0.84, +0.57]). On the 98 CORD dev pages end to end at
  τ = 0.9, grayscale + sharpen changes word F1 from 84.6 to 85.4 (+0.83 pt [−0.11, +1.74]), mostly precision;
  grayscale alone −0.10, sharpen alone +0.29. With the earlier step-minimum confidence (ADR-10) the same
  pair gave +1.54 pt [+0.38, +2.71] (ledger `exp/preproc-ablation`, the 24 Dec 13:45 row): much of that gain was cleaner crops lifting under-scored reads over τ.
  No variant clearly helps, and the pages are the ones τ was tuned on, so the default stays off.
- **Why off by default:** the ablation shows no clear gain, and published work finds deep recognizers do better on unbinarized input (DFKI, ICDAR 2015).

**ADR-6: Text removal by inpainting, with a check loop.**
- **Steps:**
  1. Build a detector mask at a lower threshold than the OCR output uses.
  2. Inpaint with Navier–Stokes (`cv2.INPAINT_NS`), every box masked before any is filled.
  3. Re-detect and re-read the result.
  4. Fill any region that is still readable.
- **Verification:** an independent Tesseract pass measures residual text.
- **Why NS, not TELEA (changed 24 Dec, measured):** OpenCV's TELEA carries the masked pixels' own values into its fill. White text on a red banner came back as a faint light ghost, legible at 8× contrast (glyph-pixel 95th percentile colour difference 9–10), even though every pixel around the mask was pure background. Navier–Stokes reproduced the background exactly and inpainted 19–36% faster on three test pages (`results/experiments/inpaint_ns.json`). Filling one box at a time also let a word borrow ink from its unmasked neighbour; every box is now masked first.

**ADR-7: Inference runs on ONNX Runtime, no torch.**
- **Runtime dependencies:** numpy, onnxruntime and opencv-python-headless (plus FastAPI and uvicorn for the API).
- **Why own code:** about 30 lines of DB post-processing adapted from OnnxTR (Apache-2.0, NOTICE kept) replace OnnxTR's extra dependencies (scipy, pyclipper, rapidfuzz, huggingface-hub, pypdfium2 and others).

**ADR-8: FP32 by default, INT8 opt-in (`OCR_PRECISION=int8`).**
- **Why:** INT8 is usually faster only on CPUs with VNNI or dotprod instructions; without them the quantize/dequantize overhead can make it slower than FP32, so it is never forced on a reviewer's machine.
- **Disclosure:** every benchmark row records the CPU. The i7-13700HX used here has AVX-VNNI, which Python cannot detect on Windows, so the CSV says "not detected". INT8 was never timed: it failed its agreement checks against FP32 first (below).
- **Result (24 Dec):** static S8S8 INT8 missed its gates, so only FP32 ships. Recognizer reads agree on 96.2% of 5,088 crops (gate 99%); the detector keeps 47.5% of FP32 boxes at IoU 0.9 (gate 99%). Keeping the DBNet head in FP32 or quantizing Conv only did not help: the error is spread through the MobileNetV3 backbone (`results/experiments/int8_variants.json`, script `results/experiments/scripts/int8_variants.py`). On CORD dev end-to-end F1 at τ = 0 the INT8 pair actually scored higher (69.9 → 74.8), because its detector keeps fewer boxes; at the operating point τ = 0.9 it was not measured. Quantization-aware training is the next step, not taken.

**ADR-9: Leakage-aware evaluation.**
- **Lexicons are shuffled:** the ground truth sits at index 0 in 100% of IIIT lexicons.
- **Validation split:** grouped by scene ID and pHash cluster.
- **Test reporting:** results on the official split, plus three de-leaked views (see `DATA_CARD.md`).
- **One run only:** the test set is evaluated once per model.

**ADR-10: The JSON keeps a word only at confidence ≥ τ; text removal ignores τ.**
- **Why:** the detector finds about 95% of CORD receipt words but only 64% of its boxes are words, so a JSON with every read is mostly noise (word F1 69.8 with no cut).
- **Confidence:** the lowest probability among the word's characters, each character taking the best step of its CTC run (docTR 1.2's definition). Until 24 Dec we took the lowest of all 32 steps, blanks included, which scored sure reads as unsure: switching raised CORD dev F1 by 2.0 pt [+1.3, +2.9] and IIIT val recall at the cut from 85.3% to 91.0% at higher precision (`results/experiments/confidence.json`).
- **τ = 0.9:** the value that maximizes end-to-end word F1 on CORD dev (84.6), on a fixed 0.05 grid, frozen before the one CORD test run (`results/tau.json`).

**ADR-11: No licence-clean fine-tune ships (rule D, 25 Dec).**
- **Question:** IIIT-5K states no licence, so weights trained on it are for evaluation only. Can a mobilenet fine-tuned on our OFL-font synthetic words and CORD-v2 receipt crops alone (CC BY 4.0 data on Apache-2.0 weights) replace the pretrained one?
- **Rule, written before training (`training/d_rule.py`):** all 3 seeds must lower CORD dev crop CER (CI < 0), stay within +0.5 pt on IIIT val CER (upper CI bound), raise CORD dev end-to-end F1 (CI > 0, each at its own τ) and lose at most 2 pt of punctuation recall. Seed 0 was named as the one to ship.
- **Result: fail.** All seeds gain on receipts (end-to-end F1 +2.6 to +3.1 pt, every CI above 0; punctuation recall +1.7 to +2.5 pt), but none can be shown non-inferior on IIIT val: upper bounds +1.6 to +2.3 pt. The pretrained model ships. With 400 val words the upper bounds sit 1.2–1.7 pt above the point estimates, so a 0.5 pt margin could not be met even by an equivalent model; the rule was kept as written rather than loosened after the numbers came in. A larger validation set would settle it (`results/d_rule.json`, `docs/RESULTS.md` §1.3).

## Sources
- docTR: https://github.com/mindee/doctr. Model zoo, `references/recognition/train.py`, the `french` vocab, and the `Resize` padding defaults.
- OnnxTR: https://github.com/felixdittrich92/OnnxTR. DB post-processing (Apache-2.0); 8-bit benchmark rows.
- PARSeq (Bautista & Atienza, ECCV 2022): https://github.com/baudm/parseq. CharsetAdapter protocol; Tables 4 and 6.
- ONNX Runtime quantization: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- ORT arena growth with variable input shapes: https://github.com/microsoft/onnxruntime/issues/11627
- McPherson, Shokri & Shmatikov, "Defeating Image Obfuscation with Deep Learning", 2016.
