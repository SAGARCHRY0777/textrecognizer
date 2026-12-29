# OCR and Text Removal on CPU: Approach, Decisions and Results

29 December 2026

This report is for the people reviewing my submission. It explains what I built, how I went about
it, why I made each main choice and what each choice cost. Every number in it comes from a file in
`results/`; `docs/RESULTS.md` lists each one with its source, and the README has the commands to
run everything.

## Contents

1. [Summary](#1-summary)
2. [The assignment and how I read it](#2-the-assignment-and-how-i-read-it)
3. [How I organized the work](#3-how-i-organized-the-work)
4. [Understanding the data](#4-understanding-the-data)
5. [Choosing the approach](#5-choosing-the-approach)
6. [The system](#6-the-system)
7. [Training on IIIT-5K](#7-training-on-iiit-5k)
8. [Evaluation and model comparison](#8-evaluation-and-model-comparison)
9. [Text removal](#9-text-removal)
10. [Speed on CPU](#10-speed-on-cpu)
11. [Engineering and reproducibility](#11-engineering-and-reproducibility)
12. [Trade-offs at a glance](#12-trade-offs-at-a-glance)
13. [Limitations and next steps](#13-limitations-and-next-steps)

[Appendix A: Where to find everything](#appendix-a-where-to-find-everything).
[Appendix B: Glossary](#appendix-b-glossary).

## 1. Summary

The assignment asks for a CPU-only tool that reads the words in an image, writes them with their
positions as JSON, and writes a copy of the image with the text removed by inpainting. The
recognizer has to be trained on IIIT-5K and reported with accuracy, precision, recall and edit
distance, and the core engine has to be a library kept apart from a command-line tool and a
FastAPI service.

What ships:

- **`src/ocr_engine`, the engine.** A word detector and a word recognizer from docTR, run as ONNX
  models in ONNX Runtime on the CPU, and text removal by OpenCV inpainting followed by a check that
  reads the result again. It depends on numpy, onnxruntime and OpenCV only.
- **`src/textrecognizer`, the interfaces.** The command-line tool and the FastAPI service. They call
  the engine; the engine never imports them.
- **`training/`, the offline work.** The code that checked the data, fine-tuned and scored the
  recognizers, and produced every measurement in this report.

Four numbers describe the result:

| Result | Value | Measured on |
|---|---|---|
| Words read correctly | **82.4%** | IIIT-5K test, 3,000 words, scored once |
| Words found and read exactly, end to end (F1) | **82.3%** | CORD-v2 receipts, 100 test photos, scored once |
| Receipt words still readable after text removal | **0 of 990** | the 990 words of 3 or more characters that Tesseract 5.4, a second OCR engine, reads on the same 100 receipts before removal |
| Time to read one page and remove its text, 95th percentile | **0.92 s** | a generated 1700×2200 invoice with 235 words, on one 24-thread laptop CPU (i7-13700HX) |

Training on IIIT-5K was done and measured, but it did not change what ships. I fine-tuned four
recognizers on IIIT-5K. Before training, I wrote down a rule: a fine-tuned model ships only if it
beats the pretrained model it started from on validation, by a margin its confidence interval can
show. None did, and the test split later agreed: the fine-tuned mobilenets read 81.9–82.3% of test
words against 82.4% for the pretrained one. So docTR's pretrained mobilenet ships. It is also the
choice with a clear licence, because IIIT-5K states none and weights trained on it are for
evaluation only; for the same reason the fine-tuned weights are not in the package, and the README's
section "Reproduce training and evaluation" rebuilds them. Training did help on receipt words, where it cut the character error rate by about
a quarter (section 7).

Figure 1 shows the system these numbers come from. Section 8 compares all seven recognizers I
scored, section 12 collects the trade-offs in one table, and `samples/README.md` shows real outputs
on 50 test images.

*Figure not included in the public copy: it shows IIIT-5K test images, which state no licence.*

**Figure 1. One test image through the engine.** *How to read it:* the IIIT-5K test image
`samples/529_3.png` run through the shipped engine. Each panel is the real output of one step, with
the source file that does it underneath. The top row reads the image; the bottom row removes its
text, reusing the detector output from step 2. *What it shows:* reading and text
removal share one detector pass. Removal takes more boxes than reading (lower thresholds, and no
confidence cut), then finds and reads its own result again before it writes the image. Steps 3 and
4 show the confidence cut at work: the detector finds two boxes, UNIVERSITY is read at 0.999 and
kept, and a small second box is read as "-" at 0.275, so τ = 0.9 keeps it out of the JSON. Its
pixels are still removed in steps 5 to 8.

## 2. The assignment and how I read it

| Requirement | How I read it |
|---|---|
| JSON of words with `[top, left, bottom, right]` boxes | I follow the written order. Boxes are integers in pixels, with bottom and right exclusive, so a word is `img[top:bottom, left:right]`. The second example box in the brief has bottom < top, so it cannot be one of these boxes as given; I followed the text, and a test enforces top < bottom and left < right. The JSON holds only `word` and `bounding_box`. |
| An image "with the text removed using inpainting" | Every detected text region is filled by inpainting from its surroundings, never blurred or blacked out. I added a check that reads the output again, because the point of removal is that nobody can read the text afterwards. |
| "Trained on IIIT-5K" | IIIT-5K holds cropped words only, with no full pages, so only the recognizer can be trained on it; the detector has to come pretrained. I read the requirement as: fine-tune the recognizer on IIIT-5K's training split, choose by a rule fixed beforehand, score the test split once, and ship what the rule says, even if that is the pretrained model. |
| Accuracy, precision, recall, edit distance | For a cropped word, word-level precision and recall both equal accuracy, so I give precision and recall per character (from the edit alignment) and per word at the JSON's confidence cut. Edit distance is the mean Levenshtein distance per word, with the character error rate beside it. |
| CPU-specific optimization | Each change measured before and after on the same page, with a speed budget set before measuring. |
| A library kept apart from the CLI and the API | Two packages; the engine imports neither, nor torch, and a test fails if it does. |

I also made four assumptions, and the design follows from them:

1. **"Text" is whatever the detector finds**, readable or not. Removal covers every detected box,
   including those whose reading is too unsure to go into the JSON.
2. **English printed text in Latin script.** IIIT-5K contains nothing else.
3. **Documents such as invoices and receipts are the main use.** So besides IIIT-5K word crops I
   measured whole receipt pages end to end on CORD-v2 (a public set of 1,000 receipt photos with
   word boxes and text, CC BY 4.0) and timed a generated invoice page.
4. **Every model and library shipped must be open source and usable commercially** (Apache-2.0,
   MIT or BSD). Better options under non-commercial licences are named, with what they would have
   bought, but not used. Two exceptions, both data: the OFL fonts used for the synthetic words, and
   the 50 IIIT-5K test images in `samples/`, included by choice although IIIT-5K states no licence.

## 3. How I organized the work

I worked to five rules:

- **Data before models.** I read and checked every image before choosing a model.
- **Rules before results.** Each decision that a number would settle got its rule, a pass or fail
  threshold, written down before the number existed (the code calls these gates): which recognizer ships, whether INT8 ships, the speed budget, and the
  confidence cut τ.
- **Test once.** Each model is scored on the test split once. The scoring code logs every run and
  refuses a second one for the same model (`results/test_runs.log`, `results/cord_test_runs.log`).
- **One change at a time, measured.** Every change to the engine came with a before and after
  number, and every number went into one ledger, `results/ledger.jsonl`.
- **Review after each piece of code.** A separate review checked each piece for bugs, unhandled
  cases and departures from the plan, and its findings were fixed before the next piece started.

| Date | Work | What decided it |
|---|---|---|
| 23 Dec | Checked every IIIT-5K image and label; data analysis figures; compared approaches and chose docTR with ONNX Runtime; built the engine and CLI around docTR's pretrained models; baseline scores on validation | Data checks with fixed thresholds; approaches scored against criteria weighted in advance (section 5); the engine's preprocessing had to match docTR's (98.75% identical reads) |
| 24 Dec | Engine fixes from review (small images, wide crops, box parity with docTR); synthetic words and CORD receipt crops; four fine-tuned recognizers and two recipe fixes; the API, a demo page and packaging; INT8, τ and text-removal checks; the single CORD test run | Ship rule: no fine-tune eligible. INT8: failed its agreement checks against FP32. Tesseract re-read 0 of 990 words. CORD test F1 82.3% |
| 25 Dec | Review of 37 doubtful test labels; benchmark on a quiet machine; a licence-clean variant; the IIIT-5K test run, once per model; the results document; first full package | vgg16 missed the speed budget (1.97 s). The licence-clean variant failed its rule. Test agreed with validation |
| 29 Dec | What a reviewer sees first: the assignment checklist, 50 test images with every model's output, this report; the final package | From the ZIP, the package installs and passes its tests in a fresh environment; in Docker the image builds and the CLI runs |

## 4. Understanding the data

IIIT-5K Words has 5,000 cropped word images cut from scene photos: 2,000 for training (from 679
photos) and 3,000 for test. Each has an upper-case label, a case-sensitive label, a box per
character, and two candidate-word lists (lexicons). I checked every image and label before
training (`training/data.py`; the gates in `training/check_data.py` recompute them): no image
failed to decode, none was an exact duplicate, and no label broke its format. What the checks
found, and what each finding changed:

| Finding | Evidence | What I did |
|---|---|---|
| Labels leave out punctuation the image shows | `www.TopStockResearch.com` is labelled without its dots; 0% of labels carry punctuation | Fine-tuned with replay data (extra synthetic and receipt words mixed into training, section 7) that has punctuation, with a limit on lost punctuation recall, and gave IIIT labels back the punctuation the image shows |
| Scene text, not documents: few digits, often light on dark | Digits are 7% of characters; 53% of images are light text on a dark background | Synthetic amounts, dates and IDs plus receipt crops in training; text removal works out the text colour from the border, never assuming dark text |
| The official split overlaps with training | 43 near-duplicate train/test pairs; 509 photos have words in both splits; 48% of test words also occur in training | Results on four nested test views, T0 to T3 (below, Figure 2) |
| The label is the first entry of every lexicon | 100% of 5,000 lexicons | Lexicons shuffled with a fixed seed, and a test that moving the label changes nothing |
| Words from one photo are not independent | The 3,000 test words come from 952 photos | Validation split by photo (and by look-alike cluster): 400 words from 147 photos; confidence intervals resample whole photos |
| Many images are tiny | 45% are shorter than 32 px | Aspect ratio kept; small images never enlarged to fill the detector's canvas |
| No licence | Citation requested only; images collected from the web | Weights trained on it labelled for evaluation only; no IIIT-5K image shipped except 50 test images picked at random (seed 0), so that outputs on the assignment's own data can be seen without running anything |

The test views separate memory from reading. **T0** is the official 3,000. **T1** drops the 40
test images that nearly duplicate a training crop (2,960). **T2** also drops same-word look-alikes
and every photo shared with training (915). **T3** also drops words that occur in training (531):
a new photo and a new word.

![Bar charts: test images by whether their photo and word were seen in training, and the size of each nested test view](../results/eda/F12_scenes_views.png)

**Figure 2. How much of the test set was seen in training.** *How to read it:* left, test images
counted by whether their photo (scene id) and their word also occur in IIIT-5K's training split;
right, the size of each nested view. *What it shows:* over two thirds (69%) of the test images come from a
photo that also has words in training, so the official score partly rewards memory. T3, 531
images with a new photo and a new word, is the fair measure of text the model has not seen.

The second finding that shaped the work is the gap between IIIT-5K and documents (Figure 3).

![Bar charts: share of letters, digits and punctuation in IIIT-5K, CORD receipts and synthetic words](../results/eda/F14_domain_gap.png)

**Figure 3. What IIIT-5K lacks for documents.** *How to read it:* left, the share of characters that
are letters, digits or punctuation; right, the share of words of each kind. Blue is IIIT-5K
training, orange CORD receipt words, green my synthetic words. *What it shows:* IIIT-5K's labels
carry no punctuation at all and few digits, while 38% of receipt words carry punctuation. Fine-tuning on
IIIT-5K alone would teach the model to drop it, so the replay data supplies it.

**Three datasets, and which step uses each.** Only IIIT-5K was given; I added two. No model I
trained saw IIIT-5K alone: every fine-tune on IIIT-5K mixed each IIIT-5K training word with one
replay word.

| Dataset | Training | Validation | Test |
|---|---|---|---|
| IIIT-5K (given) | 1,600 words of its training split | The other 400 training words, split off by photo | Its 3,000 test words, once per model |
| Synthetic words (rendered by me in OFL fonts) | 12,000 words: amounts, dates, IDs and others | — | — |
| CORD-v2 receipts (CC BY 4.0) | 18,119 word crops from its training photos | 98 dev photos: 2,088 crops for the punctuation check, and the whole pages to tune τ | 100 test photos, once: end-to-end F1 and text removal |

The shipped recognizer is docTR's pretrained model, trained on none of the three.
`docs/DATA_CARD.md` gives where each file lives and how it was made.

**Why not IIIT-5K alone.** The data was not bad and accuracy on it was not low: the pretrained
model already reads 82.4% of its test words, and no fine-tune beat that by a margin I could show.
The other two datasets cover what IIIT-5K cannot:
- *Word crops, not pages.* IIIT-5K has no pages and no word boxes, so the detector, the JSON's
  boxes, τ and text removal cannot be measured on it. CORD's receipt photos have word boxes: τ was
  tuned on CORD dev, and the end-to-end F1 (82.3%) and the removal check (0 of 990 words re-read)
  come from CORD test.
- *Labels without punctuation.* Training on them teaches the model to drop the `. , $ / -` that
  documents need. Synthetic words and receipt crops carry it; in section 7, giving IIIT-5K labels
  back their punctuation also raised punctuation recall on CORD dev from 91.6% to 95.0%.
- *Small and narrow.* 2,000 training words from 679 photos (1,600 after the validation split), all
  scene text, with few digits (6 to 9 are each about 0.5% of characters or less). A fine-tune on so little
  forgets what the pretrained model knew; mixing replay words in 1:1 is meant to hold that back
  (expected, not measured: every run used replay), and the
  synthetic words add amounts, dates and IDs.
- *No validation split and no licence.* Validation had to be cut from its training split. Because
  it states no licence, the licence-clean attempt in section 7 trained on synthetic words and CORD
  alone.

## 5. Choosing the approach

I catalogued 168 options (models, toolkits, datasets, inpainting methods, runtimes, preprocessing
steps and metrics) and checked the code licence and the weights licence of each separately, at the
source. Five families of approach mattered:

| Approach | For | Against | Verdict |
|---|---|---|---|
| docTR's pretrained detector and a fine-tuned CRNN recognizer, run in ONNX Runtime | Apache-2.0 code and weights; word-level boxes, as the JSON needs; small CTC models that are fast on a CPU; a training script to start from | docTR does not disclose its pretraining data; the detector cannot be trained on IIIT-5K | **Chosen** |
| My own CRNN, trained from scratch | Full control; small | 2,000 training words are far too few to learn a recognizer from nothing; published recipes train on millions of words | Rejected |
| PaddleOCR (PP-OCR) | Accurate and fast | Line-level boxes that would need splitting into words; a second framework; training it on this Windows machine's new GPU was a known risk | Alternative |
| Tesseract | Mature, runs on CPU | Cannot be trained on IIIT-5K crops in the time; weak on scene text | Used as the independent check of text removal |
| Vision-language models (Florence-2, Qwen-VL, olmOCR and others) | Read almost anything | Seconds per page on a CPU, no reliable word boxes, and they can invent text | Rejected |

I scored the three serious approaches out of 10 against six criteria, weighted in advance: fit to the brief 20%, delivery
risk 20%, accuracy 20%, CPU cost 15%, depth of the ML work 15%, licensing 10%. Fine-tuning docTR
scored 7.95, a CRNN from scratch 7.30 and PaddleOCR 6.40.

**The licence filter.** Some options read better than what I chose, but their licences forbid
commercial use, so I left them out and recorded what each would have bought:

- **Training data:** Union14M (my estimate: 1 to 3 points on IIIT-5K, not measured), SynthText,
  MJSynth, FUNSD, IAM.
- **Recognizers:** ABINet and MGP-STR.
- **Toolkits:** MinerU (AGPL).
- **Learned text removal:** MAT, EraseNet and ViTEraser.

`docs/MODEL_SELECTION.md` has the full table and a record for each decision.

**Why ONNX Runtime for inference.** It removes torch from the shipped code. The runtime then needs
only numpy, onnxruntime and opencv-python-headless (plus FastAPI and uvicorn for the API). It also
applies its full graph optimization when the model loads, so the optimized graph always matches
the CPU it runs on.

## 6. The system

This section walks through Figure 1. For each stage it gives the choice, the main alternative, what
the choice gained and what it cost.

**Input checks** (`image_io.py`, step 1).
- *Choice:* the engine accepts PNG and JPEG only. It reads the image size from the file header and
  refuses anything over 50 megapixels before decoding. Transparency is flattened onto white, or
  onto black when the text in the image is light; 16-bit images are reduced to 8 bits.
- *Alternative:* let OpenCV decode any format.
- *Gained:* oversized "decompression bomb" files are refused, and no text can hide in an alpha
  channel of the output.
- *Cost:* BMP, TIFF and WebP are refused.

**Finding the words** (`detector.py`, step 2).
- *Choice:* docTR's DBNet with a MobileNetV3 backbone (4.2M parameters, as docTR's model zoo lists it). It scores every pixel of
  a 1024 px canvas for "inside a word", and a short post-processing step turns the regions into
  boxes. I adapted that step from OnnxTR (Apache-2.0); it matches docTR's own boxes on 100% of
  boxes at an intersection over union (IoU: the overlap of two boxes divided by their combined area)
  of at least 0.95.
  - Small images are placed on the canvas at their own size rather than stretched, and read again
    at up to 2× when their boxes are tiny.
  - Pages longer than 2:1, such as till receipts, are read in overlapping tiles.
- *Alternative:* the larger ResNet-50 DBNet: better precision, about 2.2× slower (published
  figure).
- *Gained:* word-level boxes, which is what the JSON needs, at low cost.
- *Cost:* about a third of its boxes on receipts are not ground-truth words. Small print on large
  pages is read at a scale where it can be missed (section 13).

**Reading each box** (`recognizer.py`, step 3).
- *Choice:* docTR's CRNN (a convolutional and recurrent network) with a MobileNetV3 backbone
  (4.5M parameters). Its CTC decoding reads a word without needing a box per character.
  - Each box is cut out with a little padding and fitted into 32×128 pixels, keeping its aspect
    ratio and padding the right and bottom with black.
  - Crops wider than 8:1 are read in overlapping 6:1 pieces and the readings merged, as docTR
    does.
  - The 126-character vocabulary keeps punctuation such as `. , $ / -`.
  - A word's confidence is that of its weakest character, as docTR defines it.
- *Alternatives:* docTR's vgg16 CRNN (15.8M parameters) or PARSeq (23.8M, an attention decoder).
- *Gained:* speed. The whole page takes 0.92 s against 1.97 s with vgg16 (section 10).
- *Cost:* about 5 points of word accuracy against either alternative (section 8).

**Writing the JSON** (`engine.py`, `cli.py`, step 4).
- *Choice:* a word goes into the JSON only when its confidence is at least **τ = 0.9**. τ is the
  value that gave the best end-to-end F1 on the CORD dev photos; I froze it before the one CORD
  test run.
- *Alternative:* write every reading.
- *Gained:* precision. Without the cut, dev F1 is 69.8%, because most extra boxes read as junk
  with low confidence; with it, 84.6%. On IIIT-5K test, with each image read whole and no
  detector, 75.4% of the reads reach τ, and 97.4% of those are right.
- *Cost:* recall. Word recall at τ on IIIT-5K test is 73.5%, and 14 of the 50 examples in
  `samples/` have an empty JSON, although the recognizer reads 12 of those 14 correctly from the
  whole image.

**Removing the text** (`redact.py`, `engine.py`, steps 5 to 8).
- *Choice:* removal takes the detector's boxes at lower thresholds than reading uses (a pixel score
  of 0.2 and a box score of 0.05, instead of 0.3 and 0.1), so it covers more. It ignores τ.
  - Each box is grown by 20% of its height. Inside it, the strokes are masked: Otsu's threshold
    splits ink from background, and the border colour decides which is which.
  - OpenCV's Navier–Stokes inpainting fills every masked pixel from its surroundings. All boxes
    are masked before any is filled.
  - The engine then finds and reads its own output again. A region that still reads as text is
    inpainted again as a whole box, at most twice, and as a last resort painted with the median
    colour of a ring around it.
- *Alternatives:* black boxes (not inpainting); blur or pixelation (which can be reversed); learned
  inpainting such as LaMa or MI-GAN (slow on a CPU, or another dependency).
- *Gained:* clean fills, and an independent check finds no readable word left on receipts
  (section 9).
- *Cost:* time, since inpainting is the largest stage on dense pages. Single-word scene photos are
  harder than documents.

**Interfaces** (`cli.py`, `api.py`).
- *The CLI* takes one or more images, writes `<stem>_text.json` and `<stem>_redacted.png` next to
  each, or into `--out-dir`, and exits with 0, 1 or 2. If one of the two writes fails, it removes
  both.
- *The API* has `POST /v1/ocr` (JSON), `POST /v1/redact` (PNG) and `GET /health`.
  - A page at `GET /` shows a PNG beside the same image with each word's box. Through
    `POST /v1/steps` it also lists every box the detector found that some recognizer reads as
    text, with each recognizer's read and
    confidence there, so an empty JSON explains itself. Its comparison table puts each recognizer's
    IIIT-5K test scores (section 8) next to what it reads on the chosen image: `OCR_COMPARE` loads
    extra recognizers, which read the same boxes. The page also shows the server's CPU and memory
    during the run (`GET /v1/usage`).
  - Each process loads one engine and serves one request at a time behind a lock, so ONNX
    Runtime's threads are never oversubscribed. `/health` still answers while a long page holds
    the lock.
  - Bodies over 10 MiB get 413, and files that are not PNG get 415.
- *Separation:* the engine never imports the CLI, the API or torch. `tests/test_engine.py` fails if
  it does. `docs/ARCHITECTURE.md` has the diagrams.

## 7. Training on IIIT-5K

**Setup.**
- *Split:* I split IIIT-5K's 2,000 training words by photo, and by look-alike cluster, into 1,600
  for training and 400 for validation, then checked that length, case, polarity and aspect ratio
  are distributed alike in both.
- *Script and settings:* training forks docTR's recognition script, starting from docTR's
  pretrained weights:
  - learning rate 1e-4 (docTR's default divided by 10);
  - early stop on validation loss (patience 5);
  - the checkpoint chosen by validation character error rate.
- *Replay data:* extra words mixed in so the model would not forget what IIIT-5K lacks. Every
  epoch takes each IIIT-5K training word once and as many replay words drawn at random. The pool
  holds 12,000 synthetic words (amounts, dates, IDs) rendered in OFL fonts and 18,119 word crops from
  CORD-v2 training receipts. None is a look-alike of an IIIT-5K test image under the
  perceptual-hash rule that defines the test views (`results/replay_leak.json`).
- *Candidates:* three seeds of the mobilenet CRNN and one of the vgg16 CRNN.

**Two fixes to the training recipe.** The recipe as first written made validation worse and lost
too much punctuation recall. Changing one setting at a time found two causes, and both fixes are
now training defaults:

| Change | Before | After |
|---|---|---|
| Keep the pretrained BatchNorm statistics (`--freeze-bn`) | validation CER 3.37% (scored inside training, where the pretrained model scores 3.17%; the engine's path, which splits wide crops, gives it 2.66%) | 2.97% |
| Give IIIT labels back the punctuation the image shows (`--restore-punct`; 154 training and 37 validation labels) | CORD punctuation recall 91.6% | 95.0% |

**The ship rule, written before training** (`training/ship_rule.py`):
1. A fine-tune is eligible only if its validation CER beats its own pretrained model, with a paired
   95% interval that excludes 0, and its punctuation recall on CORD dev drops by at most 2 points.
2. Among eligible models, vgg16 wins only if it beats the mobilenet seeds' mean by more than their
   spread, again with an interval that excludes 0.

**Result: no fine-tune was eligible, so the pretrained mobilenet ships.** Fine-tuning moved
validation CER by −0.05 to +0.72 points, every interval including 0.

**Why I kept the rule.** With 400 validation words the paired intervals reach about ±1 point, so
the rule could only have detected a fine-tune that removed about a third of the pretrained
model's errors. Loosening it after seeing the numbers would have made it meaningless. Two biases also pull
in opposite directions:
- The same validation set chose the recipe and the checkpoints, which flatters the fine-tunes.
- Validation comes from IIIT-5K's training photos, which docTR's undisclosed pretraining may
  include, which flatters the pretrained model: every pretrained model reads 9 to 12 points better
  on validation than on test.

The test views T2 and T3 carry neither bias. There the mobilenet fine-tunes are within a point of
the shipped model either way, and every interval for the difference includes 0. The test split,
opened only after the decision, agrees with it.

**A licence-clean variant.** IIIT-5K states no licence, so I also trained three mobilenets on the
synthetic words and CORD crops alone, with no IIIT-5K image. A second rule written before training
(`training/d_rule.py`) let them replace the shipped model only if every seed met four conditions:
1. lower CER on CORD dev crops, with an interval below 0;
2. no more than 0.5 points worse on IIIT-5K validation CER, judged by the upper bound of the
   interval;
3. higher end-to-end F1 on CORD dev pages, with an interval above 0;
4. at most 2 points of punctuation recall lost.

All three seeds were clearly better on receipts (end-to-end F1 +2.65 to +3.12 points, every
interval above 0) but failed condition 2: their upper bounds on IIIT-5K were +1.64 to +2.28 points.
With 400 validation words, even an equally good model could not have shown the 0.5-point margin.
I set that margin without checking what 400 words can resolve, which was my mistake; I still kept
the rule as written rather than loosen it after seeing the numbers (`results/d_rule.json`).

**What training did improve.** On CORD receipt crops the mobilenet fine-tunes cut the character error
rate from 0.94% to 0.68–0.69%, every interval below 0. On whole CORD dev pages, where each model's
τ was also tuned, the licence-clean models gained about 3 points of F1. A larger validation set is what would settle whether they can
ship.

## 8. Evaluation and model comparison

**Metrics.**
- *Word accuracy:* the share of words read exactly, case and punctuation ignored. IIIT-5K labels
  carry no punctuation, so punctuation cannot be scored.
- *CER, the character error rate:* edits needed to turn the reading into the label, divided by the
  label's length, summed over all words.
- *Character precision and recall:* matching characters over the characters read, and over the
  characters in the labels.
- *Mean edit distance:* the average Levenshtein distance per word.
- *Intervals:* 95% intervals come from 10,000 bootstrap resamples of whole photos (952 on IIIT-5K
  test), because the words of one photo tend to succeed or fail together.
- *McNemar's test* compares two models on the same words. I report it (the fine-tuned mobilenets
  against the shipped model: p 0.28 to 0.93) and never used it to choose.

**Test protocol.**
- Before the test run, 37 doubtful test labels were reviewed, each against its image, by an AI
  coding assistant at my request. The candidates came from signals that do not involve the shipped
  model: label-rule flags, and words where two models I neither trained nor ship agreed against the
  label. The review kept 24, relabelled 11 and dropped 2 as unreadable.
- The reviewed file was frozen by its hash before the run, and every test run logs that hash.
- Each model was then scored once, on 25 December. The original labels are the primary result; the
  reviewed labels move every model up by 0.3 to 0.4 points.

**All seven recognizers on IIIT-5K test** (`results/test_report_test.json`, case-insensitive;
Figure 4 plots the same accuracies):

| Model | Parameters (docTR) | Accuracy, all 3,000 (T0) [95% CI] | Accuracy, new photo and word (T3, 531) | CER | Char. precision / recall | Mean edit distance |
|---|---|---|---|---|---|---|
| **mobilenet, pretrained (shipped)** | 4.5M | **82.4** [79.5, 84.8] | **66.9** | 7.43 | 94.3 / 93.2 | 0.38 |
| mobilenet, fine-tuned, seed 0 | 4.5M | 81.9 [79.0, 84.4] | 66.1 | 7.64 | 94.2 / 93.0 | 0.39 |
| mobilenet, fine-tuned, seed 1 | 4.5M | 82.2 [79.2, 84.7] | 67.2 | 7.51 | 94.4 / 93.0 | 0.38 |
| mobilenet, fine-tuned, seed 2 | 4.5M | 82.3 [79.4, 84.8] | 67.6 | 7.73 | 94.1 / 92.9 | 0.39 |
| vgg16, pretrained | 15.8M | 87.0 [84.4, 89.1] | 75.3 | 4.98 | 96.4 / 95.4 | 0.25 |
| vgg16, fine-tuned | 15.8M | 87.1 [84.4, 89.2] | 75.1 | 4.95 | 96.8 / 95.3 | 0.25 |
| PARSeq, pretrained | 23.8M | 88.0 [85.4, 90.1] | 77.0 | 4.41 | 96.5 / 96.1 | 0.22 |

![All seven recognizers' word accuracy with 95% intervals, on all test images and on new photos of new words](model_comparison.png)

**Figure 4. Every recognizer, scored once on the test split.** *How to read it:* one row per
model; the dot is word accuracy and the line its 95% interval over photos. Left: all 3,000 test
images (T0). Right: the 531 with a new photo and a new word (T3). The shipped model is in blue,
with a vertical line at its accuracy. *What it shows:* fine-tuning moved neither architecture.
Each fine-tuned mobilenet lands on the shipped model's line, and fine-tuned vgg16 on pretrained
vgg16. vgg16 and PARSeq read about 5 points more words on T0 and 8 to 10 more on T3; vgg16 missed
the speed budget (section 10), and PARSeq, a slower attention model run in PyTorch, was scored for
comparison only.

The test split is much harder than validation (82.4% against 94.3% for the same model), and it
gets harder as the views remove what training has seen: 82.4% on T0, 82.1% on T1, 71.4% on T2 and
66.9% on T3. Figures 5 and 6 show where the errors are.

![Dot plot: the shipped recognizer's test accuracy by slice, with 95% intervals](../results/eda/F16_slices.png)

**Figure 5. Where the shipped recognizer fails.** *How to read it:* each row is a slice of the
3,000 test words, with its accuracy, 95% interval and size on the right; grey marks a slice under
30 words. *What it shows:*
- Long words are hardest: 70% at 10 or more characters, against 92% at 1–2.
- Upper-case words (79%) do worse than lower-case words (89%) and digits (95%), and glyphs of
  32 px or more (79%) worse than smaller ones (85%).
- Words that also occur in my 1,600-word training split are read at 88%, others at 78%; part of
  that gap is the memory effect the test views remove.

**Tilted and curved words.** IIIT-5K gives a box for every letter, so the line through the letter
centres tells how tilted a word is, and how far the letters stray from that line tells how curved
it is. Splitting the same single test run that way (`results/experiments/tilt_slice.json`):

| Word shape | Words | Read right |
|---|---|---|
| Straight, tilt under 5° | 2,012 | 85.7% |
| Straight, tilt 5–15° | 380 | 80.0% |
| Straight, tilt 15–30° | 65 | 49.2% |
| Straight, tilt 30° or more | 35 | 2.9% |
| Curved: a letter at least half a letter-height off the line | 74 | 13.5% |
| 1–2 letters, no angle | 434 | 91.9% |
| All | 3,000 | 82.4% |

The cause is in the design: the recognizer reads each crop as a straight strip 32 px high, so
nothing turns or straightens a word before it is read (in the engine, the detector's boxes are
upright too). Every model I compared reads the crop as it is, without turning it first. The 174 words tilted 15° or more or curved are 5.8% of the test set but hold 131 of
its 529 errors; read right, they would lift accuracy from 82.4% to at most 86.7%. Both tilted
"THE" photos among the 50 examples (2020_1, 2523_9) are in the 30°-or-more group. Turned 45° counter-clockwise, 2523_9
is read as "THE" at 0.964 and kept in the JSON, which suggests that turning the crop first can help.
The same probe shows the catch: 2020_1, turned other ways, gives wrong reads at higher confidence
than its right one, so the angle cannot be chosen by confidence alone (section 13).

![Bar chart: the 20 most common character substitutions on IIIT-5K test](../results/eda/F17_confusions.png)

**Figure 6. The commonest character mistakes.** *How to read it:* the 20 substitutions the shipped
recognizer makes most often on the test split, case kept, with their counts. *What it shows:* the
mistakes are look-alike shapes (C and G, r and n, a and e) and case (O read as o). 182 of the 955
substitutions only change the case of a letter, which case-insensitive scoring forgives.

Figure 7 shows what the whole system does with eight of the 50 test images in `samples/`.

*Figure not included in the public copy: it shows IIIT-5K test images, which state no licence.*

**Figure 7. Eight test images and what the system makes of them.** *How to read it:* each row is
one of the first 8 of the 50 test images in `samples/`, picked at random. Left: the photo, with a
blue box for each word the CLI's JSON keeps and those words under it. Middle: the image with its
text removed. Right: IIIT's label and three recognizers' readings of the whole image, marked right
or wrong. *What it shows:* the JSON can be empty while the whole-image reading is right, because the CLI
reads the detector's boxes and keeps a word only at τ = 0.9 or above: "there." was read at
confidence 0.698, and the detector split "77" into pieces read as "a" and "-". Removal ignores τ,
so the arched "THE" is removed although every reading of it was too unsure for the JSON; the fill
also darkened the white corner beside the sign. The "77" was not fully removed (section 9).

`samples/README.md` shows all 50 images with every model's reading. On those 50 the shipped model
is right 45 times, and vgg16 and PARSeq 41 times each: the opposite order to the full test set.
Fifty images are too few to rank models; one image is worth 2 points.

**Whole pages.** On CORD-v2 receipts a word counts when it overlaps one ground-truth word at IoU ≥
0.5 and has the exact text. On the 100 test photos (2,356 words), scored once, precision is 86.4%,
recall 78.5% and F1 82.3% [79.0, 85.3]. The detector finds 94.4% of the words, but only words read
with confidence ≥ τ reach the JSON. A ground-truth word with a space in it, such as "SUB TOTAL", can
never match one detected word, so recall cannot reach 100%.

## 9. Text removal

**Why inpainting.** The brief asks for it, and it is also the safer choice: blur and pixelation can
be undone (McPherson, Shokri and Shmatikov, 2016, recovered obfuscated content with neural
networks), while inpainting replaces the pixels with an estimate of the background.

**What changed on the way.**
- *Navier–Stokes instead of TELEA.* I started with OpenCV's TELEA inpainting. It carried the
  masked text's own colour into the fill, so white text on a red banner came back as a faint ghost,
  readable at high contrast. The measure is the colour difference between a filled word and its
  local background: for the worst word, the 95th percentile over its glyph pixels of the summed
  blue, green and red difference, on a 0 to 765 scale. On the banner it was 9.75.
- *One shared mask.* With TELEA filling one box at a time, a word could also borrow ink from its
  still-unmasked neighbour, and the typical page reached 107. Navier–Stokes with every box masked
  before any is filled brought both pages to 0, and typical-page inpainting from 268 ms to 218 ms.

**How it is checked.**
- *By the engine itself:* after removal it finds and reads the result again, and anything still
  readable is removed again (section 6). On the golden test pages (pages whose expected output
  the tests check: two invoices, one of them with a white-on-red banner, plus light text on
  dark, small text and a rotated page) it re-reads no word of 3 or more letters or digits.
- *By another engine:* Tesseract 5.4 read the 100 CORD test receipts before and after removal. Of
  the 990 ground-truth words of 3 or more characters it reads on the originals, it reads none
  afterwards. That puts the share left readable below about 0.3%, at 95% confidence, treating words as
  independent.
- *The reach of that check:* Tesseract reads only 990 of the 1,914 such words even on the
  originals, so the check speaks for those 990.

**Where it fails.** I looked at every output in `samples/`:
- On 5 of the 50 scene photos, letters can still be read afterwards: the "77", "USE" and part of
  the "O" of "HOUSE", the first "A" of "AVATAR", "De" of "Dennis", and a faint "FANDOM". The mask
  did not cover the whole word, and the check did not recognize what was left as a word.
- Inpainting can change the picture around a word: on `samples/2020_1.png` the white corner beside
  the black sign came out dark and the sign's edge wavy.
- Text cut off at the image edge is not detected: above "EXPENDABLES" (`samples/70_2.png`) a
  half-cut line of names stays readable when enlarged.
- When a word fills the whole crop, the last-resort fill can repaint all of it in one colour
  (`samples/outputs/683_5_redacted.png` is white).
- Small print on large pages can survive (section 13).

## 10. Speed on CPU

The brief names no speed target, so I set one before measuring: on a typical 1700×2200 invoice page,
reading and removing the text must take at most 1.0 s at the 95th percentile, and at most 1 GB of
memory. Each measurement is 200 timed runs after 10 warm-up runs, on an Intel i7-13700HX with nothing
else running, FP32, ONNX Runtime 1.32 (`results/bench.csv`).

| Recognizer | Median | 95th percentile | Peak memory | Budget |
|---|---|---|---|---|
| **mobilenet (shipped)** | 0.69 s | **0.92 s** | 831 MB | met |
| vgg16 | 1.81 s | 1.97 s | 1,071 MB | missed |

What made it fast enough, each measured before and after:

| Change | Before | After |
|---|---|---|
| ONNX Runtime's idle-thread spinning turned off; the two models run back to back, and a spinning pool took the other's cores | 870 ms (small invoice), 2.15 s (dense page) | 404 ms, 1.56 s |
| Navier–Stokes inpainting with one shared mask | 268 ms of inpainting | 218 ms |

Two more choices save time but were not measured on their own: reading and removal share one
detector pass, and inference runs without torch. ONNX Runtime was never timed against docTR's
PyTorch predictor under the same conditions.

What did not help:
- **Thread counts.** 4, 8 and 16 threads were all slower than ONNX Runtime's default (12 runs each
  on a busy machine), so the default stays.
- **INT8.** I quantized both models (static, per-channel, with the recognizer's LSTM kept in FP32)
  and gated them on agreement with FP32. The recognizer agreed on 96.2% of 5,088 crops against a
  gate of 99%, and the detector kept 47% of its boxes at IoU 0.9 against 99%. INT8 failed before it
  was ever timed, so only FP32 ships; the option remains for anyone who builds the models.

The speed budget is also why vgg16 did not ship. Its validation error was half the mobilenet's, so
I wrote a third rule after the ship rule failed, before its page latency was measured: vgg16 replaces the mobilenet if
it meets the budget on a quiet machine. It took 1.97 s and 1,071 MB.

Two cautions. Speed was measured on one fast 24-thread laptop CPU; with 4 threads the same page
took 1.08 s at the 95th percentile (12 runs on a busy machine). Dense pages are slower: inpainting
is then the largest stage, and the synthetic A4 pages of section 13 took 2 to 25 s each (single
runs, not a benchmark).

## 11. Engineering and reproducibility

**Input checks.** Every input is checked where it enters:
- *The engine:* format, size before decoding, transparency.
- *The API:* body size, PNG only.
- *The CLI:* it refuses to overwrite an input with an output.

**Tests.**
- *The shipped tests* (`tests/`): the JSON contract, golden pages, text removal, the CLI, the API,
  packaging, and the documents, including that every path they name exists and their key numbers
  equal `results/`.
- *Where they run:* on this machine, and again from the unzipped package in a fresh environment.
  A `python:3.12-slim` Docker image is also built from the package, and the CLI runs inside it.
- *The training checks* (`training/`): the data gates, the metrics against hand-counted cases, and
  parity with docTR's own preprocessing and box post-processing.

**Packaging** (`scripts/make_zip.py`).
- *Allowlist:* the ZIP is built from an explicit list of paths.
- *Second check:* every collected file is checked again. The build refuses:
  - private folders;
  - any IIIT-5K image found by its content hash, except the 50 examples in `samples/`;
  - files that hold IIIT-5K labels for the whole test set;
  - files that contain this machine's paths.
- *Completeness:* `samples/` must be complete.
- *Reproducible hash:* two builds give the same bytes except for the ledger, which records the build
  itself.

**Provenance.** Every measurement is a row in `results/ledger.jsonl` that names its source file, and
every derived dataset records the hashes of what it was built from. The README's "Reproduce" section
lists the commands. The IIIT-5K and CORD test runs refuse to run twice on the same model.

## 12. Trade-offs at a glance

| Decision | Chose | Gave up | Why | Would revisit when |
|---|---|---|---|---|
| Recognizer | Pretrained docTR mobilenet | About 5 points of accuracy (vgg16, PARSeq) | Met the speed budget; Apache-2.0 weights; no fine-tune beat it under the rule | The budget allows 2 s a page, or the server has more cores |
| Fine-tuning | A rule fixed before training, kept after | Receipt gains of the fine-tunes (CER 0.94% → 0.68–0.69%) | The gain on IIIT-5K could not be shown; IIIT-5K has no licence | A larger validation set, or licensed in-domain data |
| JSON cut | τ = 0.9 | Recall: 73.5% of IIIT-5K test words at τ | Precision on documents (CORD dev F1 69.8% → 84.6%) | The use needs every word, not clean output |
| Text removal | Inpainting with a check loop, covering more than the words | Time; some clean pixels repainted | The brief asks for inpainting; a missed word is worse than a repainted margin | A learned inpainter runs fast enough on a CPU |
| Page scale | Whole page shrunk to 1024 px (tiles only beyond 2:1) | Small print on large pages | Found after the one CORD test run; tiling changes the engine on 15 of those 100 pages, so it needs a fresh test, which I did not have time to build | The next model version, with a fresh test |
| Precision of the models | FP32 only | INT8's possible speed (unmeasured) | INT8 failed its agreement checks against FP32 | Quantization-aware training |
| Preprocessing | Grayscale and sharpening available, off by default | A possible +0.8 points F1 on receipts | The gain's interval includes 0, on the pages τ was tuned on | More pages to test it on |
| Licences | Apache-2.0, MIT, BSD only for code and models (OFL fonts, 50 IIIT-5K examples) | An estimated 1 to 3 points from Union14M | Commercial use | The licence terms change |

## 13. Limitations and next steps

**Limitations** (the README lists them in full):
- *Small print on large pages can survive removal.* A page up to 2:1 is shrunk whole to 1024 px, so
  an A4 scan at 300 dpi is read at 0.29×. On synthetic A4 pages with ordinary spacing, at most 0.2%
  of words with 8 to 12 px capitals kept more than half their ink. Dense fine print fared worse: 99%
  of words did at 8 px and 13 to 23% at 10 to 14 px. From 16 px capitals none did
  (`results/experiments/large_page_limit.json`).
- *Single-word scene photos are harder to clean than documents:* 5 of the 50 examples (section 9).
- *Not recognized:* handwriting, non-Latin scripts and rotated pages. Their text is still found and
  removed when the detector sees it, but the JSON has junk words.
- *Speed:* measured on one fast laptop CPU.
- *Validation is small* (400 words), so differences under about 2 points are within noise.
- *Unseen scene text is read less well:* 66.9% on T3, against 82.4% overall.
- *Words tilted 15° or more, and curved words, are mostly misread:* 49.2% at 15–30°, 2.9% at 30° or
  more, 13.5% when curved (section 8). Removal's first pass does not depend on reading, but its
  re-read check is as blind to tilted leftovers as the recognizer.

**Next steps, in order of value:**
1. **Read large pages in tiles**, as long pages already are, to close the small-print gap; then score
   the new engine on a fresh test split.
2. **A larger validation set**, so that a fine-tune's gain on IIIT-5K can be shown or ruled out; the
   licence-clean models of section 7 are the first candidates.
3. **Quantization-aware training**, so INT8 can pass its agreement checks and then be timed.
4. **Page orientation**: detect a rotated page and turn it before reading.
5. **Tilted and curved words**: cut each word along its own angle (a rotated box instead of an
   upright one) and let a small classifier, not the recognizer's confidence, decide whether the
   crop is upside down, as docTR does when pages are not assumed straight. Curved words need a recognizer that
   straightens its input or attends in two dimensions, trained on curved text; the public curved
   sets (Total-Text, ArT) are non-commercial, so that means synthetic curved words. Any of these
   changes the engine, so the test split would need a fresh, unseen part to score it.

## Appendix A: Where to find everything

| Document or folder | What it holds |
|---|---|
| `README.md` | The assignment checklist, setup and usage, the results in brief |
| `docs/RESULTS.md` | Every number, with the file it comes from |
| `docs/MODEL_SELECTION.md` | The options considered and a record of each decision |
| `docs/ARCHITECTURE.md` | Diagrams of the components and of one request |
| `docs/DATA_CARD.md` | The data, its licences, the label review |
| `docs/EDA.md` | The data analysis, figure by figure |
| `samples/README.md` | 50 test images with every model's reading and the CLI's outputs |
| `src/ocr_engine/` | The engine |
| `src/textrecognizer/` | The CLI, the API and its demo page |
| `training/` | Data checks, training, evaluation, export, benchmark |
| `results/` | The measured results and the ledger |
| `scripts/` | Packaging, the examples and the figures |

## Appendix B: Glossary

| Term | Meaning |
|---|---|
| τ (tau) | The confidence cut for the JSON: a word is kept when its confidence is at least 0.9 |
| Confidence | The probability of a word's least certain character, as docTR computes it; a score, not a calibrated probability |
| CER | Character error rate: edits needed to correct the readings, divided by the number of label characters |
| Edit distance | Levenshtein distance: the fewest insertions, deletions and substitutions that turn one string into another |
| T0, T1, T2, T3 | Nested IIIT-5K test views: all 3,000; without near-duplicates of training; also without shared photos and same-word look-alikes; also without words seen in training |
| 95% CI | A 95% confidence interval, here from 10,000 bootstrap resamples of whole photos |
| McNemar's test | A test of whether two models differ on the same words, counting only the words where they disagree |
| IoU | Intersection over union: the overlap of two boxes divided by their combined area |
| DBNet | The word detector: it predicts, per pixel, whether the pixel is inside a word |
| CRNN, CTC | The recognizer: a convolutional network with a recurrent layer, trained and decoded with connectionist temporal classification, which reads a word without per-character boxes |
| Replay data | Extra training words (synthetic and receipts) mixed in so the model keeps skills IIIT-5K does not teach |
| Inpainting | Filling a masked area of an image from the pixels around it |
| CORD-v2 | A public dataset of 1,000 receipt photos with word boxes and text (CC BY 4.0); its train split gave training crops, its dev and test splits whole-page evaluation |
| Gate | A pass or fail threshold, fixed before the measurement it judges |
| ONNX Runtime | Microsoft's engine for running exported neural networks on the CPU, without the training framework |
