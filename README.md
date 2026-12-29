# textrecognizer: OCR and Text Removal on CPU

> **Public copy.** This copy leaves out `samples/` (50 IIIT-5K test images, picked at random, with
> the CLI's outputs for each) and the two figures drawn from them, because IIIT-5K states no
> licence. Text that mentions them describes the full submission. Every number in the documents
> comes from the files in `results/`, which are all here.

Start here. This page is for anyone checking or running the submission: what it does, where each
requirement is answered, how to run it, and the results in brief. `docs/REPORT.md` tells the whole
story of the work, with the reasons and trade-offs.

Give the CLI a PNG and it writes, next to the input:

- `<stem>_text.json`: the words it read with confidence ≥ τ = 0.9, each with its box in integer
  pixels. Lower-confidence words are left out of the JSON but still removed from the image.
- `<stem>_redacted.png`: the same image with the text removed by inpainting.

**What ships, and what was trained.** The bundled models are docTR's pretrained Apache-2.0 detector
(`db_mobilenet_v3_large`) and recognizer (`crnn_mobilenet_v3_large`), run as FP32 ONNX on the CPU.
The recognizer was fine-tuned on IIIT-5K as the task asks (3 mobilenet seeds and one vgg16, with
synthetic and CORD receipt words mixed in, "replayed", so it keeps punctuation), but a rule fixed before training
let a fine-tune ship only if it beat its pretrained model on validation CER (character error
rate), with a paired 95% CI
excluding 0. None did: on IIIT-5K test the fine-tuned mobilenets read 81.9–82.3% against 82.4%. The
shipped models read **82.4%** of IIIT-5K test words (66.9% of those from photos and words never seen
in training), reach **82.3%** end-to-end F1 on CORD receipts, leave **0 of 990** words readable to
Tesseract (the 990 it reads on the original receipts), and take **0.92 s** per typical page at p95 (95% of runs are faster).

*Figure not included in the public copy: it shows IIIT-5K test images, which state no licence.*

**Figure 1. Eight test images and what the system makes of them.** *How to read it:* each row is one
of the first 8 of the 50 IIIT-5K test images in `samples/`, picked at random. Left: the photo, with a
blue box for each word the CLI's JSON keeps and those words under it. Middle: the CLI's second
output, the same image with its text removed. Right: IIIT's label, then what three recognizers read
from the whole image, marked right or wrong with case and punctuation ignored. *What it shows:* the
JSON can be empty while a read is right ("there.", "77"), because the CLI reads the box its detector
finds and keeps a word only at confidence ≥ τ = 0.9. Text removal does not depend on τ: the arched
"THE" is removed although every read of it was too unsure for the JSON (the fill also darkened the
white corner beside the sign). The "77" was not fully removed (see Limitations).

## Assignment checklist

| Asked for | Answer | Where |
|---|---|---|
| Train on IIIT-5K; report accuracy, precision, recall and edit distance | Four candidate recognizers were fine-tuned on IIIT-5K (3 mobilenet seeds and one vgg16) and scored on validation and test. None beat its pretrained model under the rule fixed before training, so the pretrained mobilenet ships (pretrained vgg16 reads better but missed the speed budget). All four metrics are reported; the intervals for all of them are in `results/test_report_test.json` | [Results](#results); `docs/RESULTS.md` (metric definitions, then §1 for every model); `training/train.py`, `training/evaluate.py`, `training/metrics.py` |
| CPU-specific optimization | FP32 ONNX Runtime with full graph optimization, no torch at inference, idle-thread spinning off, one shared inpainting mask; 0.92 s per typical page at p95 | CPU optimizations, below; `docs/RESULTS.md` §4; `results/bench.csv` |
| Engine library: scaling, grayscale, sharpening, OCR, inpainting-based text removal | One package with no interface code in it | `src/ocr_engine/` (`preprocess.py`, `detector.py`, `recognizer.py`, `redact.py`, `engine.py`) |
| CLI: `./textrecognizer image.png` writes `image_text.json` and `image_redacted.png` | Works as written on Linux and macOS; on Windows, `python textrecognizer image.png`. In the full submission, `samples/` holds 50 IIIT-5K test images picked at random, with the CLI's two outputs and an answer image for each in `samples/outputs/`, every model's read in `samples/answers.csv`, and a gallery page, so they can be checked without installing anything | [Quickstart](#quickstart); `samples/README.md`; `src/textrecognizer/cli.py` |
| FastAPI service | `POST /v1/ocr`, `POST /v1/redact`, `GET /health`, and a browser page that draws each word's box | [API](#api); `src/textrecognizer/api.py` |
| Engine separate from the CLI and the API | The engine never imports them, or torch; a test fails if it does | `docs/ARCHITECTURE.md`; `tests/test_engine.py` |
| Documentation | Setup and usage here; the account of the work, with its reasons and trade-offs, in `docs/REPORT.md`; architecture, data, model choice and every number in the other `docs/` files | [Documents](#documents) |
| Python version and requirements | Tested on Python 3.12 (the package allows 3.12 to 3.14). `pip install .` installs the runtime; `requirements.txt` pins the full training environment | [Quickstart](#quickstart); `requirements.txt`, `pyproject.toml` |

## Documents

| Document | Read it for |
|---|---|
| `README.md` | Start here: the checklist, how to run it, the results in brief |
| `docs/REPORT.md` | The story of the work: what I did, how, why, and the trade-offs |
| `docs/RESULTS.md` | Every number, with the file it comes from |
| `docs/MODEL_SELECTION.md` | The options considered, and a record of each decision |
| `docs/ARCHITECTURE.md` | How the parts fit together, as diagrams |
| `docs/DATA_CARD.md` | The data, its licences and the label review |
| `docs/EDA.md` | The data analysis, figure by figure |
| `samples/README.md` | 50 test images with every model's answer |

## Quickstart

Tested on Python 3.12; the package allows 3.12 to 3.14. onnxruntime publishes wheels for Windows and
Linux (x86-64 and arm64) and for macOS 14+ on Apple silicon; elsewhere, use Docker (below).

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install .
textrecognizer tests/pages/synthetic_invoice.png
```

This writes `synthetic_invoice_text.json` next to the input, starting:

```json
[
  {
    "word": "INVOICE",
    "bounding_box": [
      57,
      62,
      92,
      243
    ]
  }
  ...
]
```

and `synthetic_invoice_redacted.png`. Without installing, from the project folder,
`python textrecognizer image.png` does the same (it needs numpy, onnxruntime and
opencv-python-headless); on Linux and macOS `./textrecognizer image.png` works too.
`python -m textrecognizer` works after `pip install .`. Several images can be given at once; one bad
image does not stop the others. Exit codes: 0 all done, 1 at least one image failed or the models
could not be loaded, 2 bad arguments.

In the full submission, `samples/` holds 50 IIIT-5K test images picked at random (`scripts/make_examples.py`, seed 0). For
each one, `samples/outputs/` has the CLI's two files and an answer image, `<name>_answer.png`: the
photo with the JSON's boxes and words, and the reason when the JSON is empty. `samples/README.md`
shows all 50 with every model's read. `samples/answers.csv` has the same in one table: IIIT's label
(upper case); each of the 7 recognizers' read of the whole image, as scored in Results, and whether
the shipped one is right with case and punctuation ignored (right on 45 of these 50; 82.4% over all
3,000); the CLI's own reads of the boxes it found, with their confidence; and the words its JSON
keeps, those at ≥ τ = 0.9. On 14 of the 50 the JSON is empty: on 13 every read fell below τ, and on
1 no word was found. Every image still goes through text removal. On 5 of the 50, letters can still
be read afterwards (see Limitations).

`bounding_box` is `[top, left, bottom, right]` in pixels, with top < bottom and left < right. Bottom
and right are exclusive: the word is `img[top:bottom, left:right]`, so bottom can equal the image
height. This follows the written spec; the spec's second example box has bottom < top, so it cannot
be one of these boxes as given.

## Results

All numbers come from files in `results/`. Intervals, where shown, are 95% bootstrap CIs that
resample whole photos, because the words of one photo succeed or fail together
(`docs/RESULTS.md` defines every metric and lists the few intervals that resample words).

**Recognition, IIIT-5K test** (3,000 words, scored once per model, after the label review was
frozen; `docs/RESULTS.md` has every model and the validation split).

| Test, 3,000 words | Shipped (docTR `crnn_mobilenet_v3_large`) | docTR `crnn_vgg16_bn` |
|---|---|---|
| Word accuracy, case-insensitive | **82.4%** [79.5, 84.8] | 87.0% [84.4, 89.1] |
| Word accuracy, case-sensitive | 79.9% [77.1, 82.3] | 84.6% [82.1, 86.8] |
| Character error rate | 7.43% [6.00, 9.37] | 4.98% [3.94, 6.39] |
| Character precision / recall | 94.3% / 93.2% | 96.4% / 95.4% |
| Mean edit distance (Levenshtein, per word) | 0.38 | 0.25 |
| Word precision / recall at the JSON cut (τ = 0.9) | 97.4% / 73.5% | 97.9% / 79.8% |
| View T3: no near-duplicate, scene or word shared with training (531 words) | 66.9% | 75.3% |

On the 400-word validation split the same model reads 94.3% [91.3, 96.7]. Validation comes from
IIIT-5K's training photos, and docTR does not disclose its pretraining data, so the test views
T2 and T3, which share no photo with IIIT-5K's training split (T3 also no word), are the fair
numbers for unseen text; they cannot rule out that docTR's own pretraining saw IIIT-5K test images.
Per-word predictions ship only for the 50 test images in `samples/answers.csv`, because IIIT-5K has
no licence. `python -m training.evaluate` writes all 3,000 locally; the slices and the most common
character confusions ship in `results/test_report_test.json` and `results/eda/F17_confusions.png`.

**Training on IIIT-5K: done and measured, not shipped.** The recognizer was fine-tuned with IIIT-5K,
synthetic invoice words and CORD receipt crops: 3 mobilenet seeds and one vgg16. A rule fixed before
training let a fine-tune ship only if it beat its pretrained model on validation CER, with a paired
95% CI excluding 0. None did, so the pretrained docTR weights ship (Apache-2.0). Test agrees: the
mobilenet seeds read 81.9–82.3% (McNemar's test on the words each model gets right, p 0.28–0.93 against the shipped model), and on the
views with no photo or word shared with training they are within a point of it either way. On
receipt crops the fine-tunes were better (CER 0.94% → 0.68–0.69%), but IIIT-5K has no licence, so
weights trained on it are for evaluation only. A variant trained without IIIT images also failed its
own rule, fixed before training (`docs/RESULTS.md` §1.3).

![All seven recognizers' word accuracy with 95% intervals, on all test images and on new photos of new words](docs/model_comparison.png)

**Figure 2. Every recognizer, scored once on the test split.** *How to read it:* one row per model;
the dot is word accuracy (case and punctuation ignored) and the line its 95% interval over photos.
Left: all 3,000 test images (T0). Right: the 531 whose photo and word appear nowhere in training
(T3). The shipped model is in blue, with a vertical line at its accuracy. *What it shows:*
fine-tuning moved neither architecture. Each fine-tuned mobilenet lands on the shipped model's line,
and fine-tuned vgg16 on pretrained vgg16. vgg16 and PARSeq read about 5 points more words on T0 and
8 to 10 more on T3, but vgg16 missed the speed budget (Speed, below) and PARSeq, a slower attention
model run in PyTorch, was scored for comparison only.

**Whole pages, CORD-v2 receipts** (`python -m training.cord_eval`). A word counts when it matches one
ground-truth word at IoU ≥ 0.5 (the boxes' overlap divided by their union).

| Precision / recall / F1 | CORD test: 100 photos, 2,356 words, scored once | CORD dev: 98 photos, 2,132 words |
|---|---|---|
| Detection, every box read as text (text removal covers these and more) | 65.5% / 94.4% / 77.3% | 64.4% / 95.1% / 76.8% |
| Detection, JSON words | 90.7% / 82.4% / 86.3% | 90.4% / 86.4% / 88.4% |
| End to end: JSON words with the exact text | 86.4% / 78.5% / **82.3%** [79.0, 85.3] | 86.6% / 82.7% / 84.6% |
| End to end, case-insensitive | 86.6% / 78.8% / 82.5% | 86.6% / 82.8% / 84.7% |

τ was tuned on the dev photos, so the test split is the unbiased number (`results/cord_test.json`).
A ground-truth word that holds a space, such as "SUB TOTAL", can never match one detected word, so
recall cannot reach 100%.

**Text removal.** Tesseract 5.4, a different OCR engine, was run on the 100 CORD test receipts. Of
the 990 ground-truth words (3+ characters) it reads on the originals, it reads **0** on the pages
after text removal (`results/redaction_residual.json`); that puts the residual below about 0.3% at
95%. It reads only 990 of the 1,914 such words even on the originals, so this is the check's reach.

**Speed.** On a generated invoice page, `tests/pages/typical_invoice.png` (1700×2200, made by `training/benchmark.py`; 235 printed words, 231 in its JSON; `results/bench.csv` names its earlier place in `samples/`), with FP32 and ONNX Runtime's
default threads, one call to read the page and remove its text takes **0.92 s at p95** (median 0.69 s) over 200 runs
after 10 warm-up runs. Peak memory is 831 MB. This was measured on an i7-13700HX with nothing else
running (`results/bench.csv`, window `quiet`). docTR's vgg16 recognizer (the right-hand column
above) took 1.97 s and needed 1,071 MB in the same run, over the 1.0 s and 1 GB budget set
before measuring (the assignment names no number), so the mobilenet ships. To measure your machine,
in the full environment (below): `python -m training.benchmark --page tests/pages/typical_invoice.png
--out my_bench.csv` (it also refreshes `results/ledger.jsonl`).

**CPU optimizations**, measured before and after where a number is given (`docs/RESULTS.md` §4):
- Both models run as FP32 ONNX Runtime graphs with full graph optimization; there is no torch at
  inference, and one detector pass is shared by reading and text removal.
- ONNX Runtime's idle-thread spinning is off. The detector and recognizer sessions run back to back,
  and a spinning pool stole the cores: 28-word invoice 870 → 404 ms, dense page 2.15 → 1.56 s.
- Inpainting uses Navier–Stokes with one shared mask: typical-page inpainting 268 → 218 ms.
- Thread count is left to the runtime: 4, 8 and 16 threads were slower in a 12-run check on a busy
  machine. INT8 models were built and gated, but not made the default (see Options).
- ONNX Runtime against docTR's PyTorch predictor was not benchmarked under controlled conditions.

## How it works

*Figure not included in the public copy: it shows IIIT-5K test images, which state no licence.*

**Figure 3. One test image through the engine.** *How to read it:* the IIIT-5K test image
`samples/529_3.png` run through the shipped engine; each panel is the real output of one step, with
its source file under it. The detector finds two boxes: UNIVERSITY, read at 0.999 and kept, and a
small second box read as "-" at 0.275, which τ = 0.9 keeps out of the JSON. The CLI calls `OCREngine.process()`, which runs both rows
from one detector pass. *What it shows:* reading and text removal share the detector. Removal takes
its boxes at lower thresholds, ignores τ, and then checks its own result by finding and reading
again.

1. **Detect** words with docTR's DBNet (`db_mobilenet_v3_large`) on a 1024 px canvas. Pages longer
   than 2:1, such as till receipts, are read in overlapping 1024 px tiles, so their text does not
   shrink to a few pixels.
2. **Recognize** each word crop (32×128, aspect kept) with docTR's CRNN and CTC decoding. Crops wider
   than 8:1 are read in overlapping pieces.
3. **Keep** a word in the JSON when its confidence is at least τ = 0.9. Confidence is the lowest
   probability among the word's characters, as docTR computes it; it is a score, not a calibrated
   probability. τ maximized word F1 on CORD dev. `EngineConfig(tau=0.0)` keeps every read.
4. **Remove the text** in every box the detector finds at a lower threshold than the OCR uses,
   including words below τ, so removal over-covers rather than misses. The text in those boxes is masked and
   inpainted (OpenCV Navier–Stokes). Then detection and recognition run again on the result. A word
   that can still be read is inpainted again with its whole box masked, up to twice, and as a last
   resort it is filled with the colour of the ring around it. Blur and pixelation are never used,
   because they can be reversed.

Both models run in ONNX Runtime on the CPU; torch is used only for training. Preprocessing scales
every page, and grayscale and sharpening are available as options (`--grayscale --sharpen`). They
stay off by default: on CORD dev pages together they changed word F1 by +0.8 points [−0.1, +1.7], and
on IIIT word crops by nothing measurable (`results/experiments/preproc_ablation.json`). `docs/ARCHITECTURE.md` has the component and sequence diagrams.

## API

```bash
uvicorn textrecognizer.api:app --workers 1          # http://127.0.0.1:8000, after pip install .
```

| Method and path | Input | Output |
|---|---|---|
| `POST /v1/ocr` | multipart field `file`, a PNG | the JSON above |
| `POST /v1/redact` | multipart field `file`, a PNG | the PNG with its text removed (`image/png`) |
| `POST /v1/steps` | multipart field `file`, a PNG | the step before the JSON: every box the detector found that some recognizer reads as text and, for each loaded recognizer, what it reads there and its confidence (cut to 3 decimals). The server's own recognizer comes first; its reads at confidence ≥ τ = 0.9 are exactly the JSON |
| `GET /health` | | `200 {"status": "ok"}`, even while a long page holds the engine |
| `GET /v1/usage` | | CPU seconds, wall seconds, logical cores, and memory now and at peak (MB) of the server process |
| `GET /` | | a page that shows the PNG beside the same image with each word's box: yellow for the words in the JSON, dashed for reads below τ. It also shows the text read, a table of every recognizer's IIIT-5K test scores with what each loaded one reads on this image, the server's CPU and memory during the run, and the time of each step |
| `GET /docs` | | the OpenAPI (Swagger) UI; the browser loads its scripts from a CDN |

Every `POST` answer carries a `Server-Timing: engine;dur=<ms>, cpu;dur=<ms>` header: the wall time
and the process CPU time of the engine call, measured inside the lock, so waiting is left out.
`/v1/ocr` is the assignment's contract; `/v1/steps` only shows how the JSON was chosen.

```bash
curl -F file=@tests/pages/synthetic_invoice.png http://127.0.0.1:8000/v1/ocr
curl -F file=@tests/pages/synthetic_invoice.png http://127.0.0.1:8000/v1/redact -o text_removed.png
```

Errors: `415` not a PNG, `413` body over 10 MiB, `400` unreadable PNG or more than 50 megapixels,
`422` no `file` field. Each process loads one engine and serves one request at a time, so ONNX
Runtime's threads are not oversubscribed. To scale, run more processes, each with `--workers 1`;
on one machine, set `OCR_THREADS` to the number of cores divided by the number of processes.

## Options

| Setting | Effect |
|---|---|
| `--out-dir DIR` | write the outputs elsewhere |
| `--grayscale`, `--sharpen` | the spec's preprocessing steps, off by default |
| `--max-side N` | longest side before detection (default 4096; long pages are capped by width) |
| `OCR_THREADS` or `--threads N` | ONNX Runtime intra-op threads (default: the runtime's choice, fastest in a 12-run check on a busy machine) |
| `OCR_MODELS` | a folder holding `det.onnx` and `rec.onnx` (API; the CLI takes `--models`) |
| `OCR_COMPARE` | folders holding a `rec.onnx` each, separated by `;` on Windows and `:` elsewhere. The API loads them for `/v1/steps` only, so the page can compare recognizers on the same boxes; `/v1/ocr` and `/v1/redact` are unchanged. The trained recognizers are not in this ZIP, so here this compares only what you export yourself |
| `OCR_PRECISION=int8` or `--precision int8` | INT8 models, not bundled: build them with `python -m training.quantize` (full environment), then pass `--models data/models/int8` (or set `OCR_MODELS`). They failed their agreement checks against FP32 and their speed was not measured (`results/int8_report.json`) |

## Docker

```bash
docker build -t textrecognizer .
docker run --rm -v "$PWD/tests/pages:/data" textrecognizer /data/synthetic_invoice.png
docker run --rm -p 8000:8000 --entrypoint uvicorn textrecognizer \
    textrecognizer.api:app --host 0.0.0.0 --port 8000 --workers 1
```

The image is `python:3.12-slim` with the runtime install only, with no torch.

## Reproduce training and evaluation

These steps need the full environment and IIIT-5K in `../data`: the CSV files (`traindata.csv`,
`testdata.csv`, `trainCharBound.csv`, `testCharBound.csv`) there, the images under `IIIT5K-Word_V3.0/IIIT5K/`. Training
also runs on the CPU, only slower than on the GPU used here. On a machine
without a GPU, install torch from `https://download.pytorch.org/whl/cpu` first. On headless Linux the
full environment's `opencv-python` (a docTR dependency) may need `apt-get install libgl1 libglib2.0-0`.

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
uv pip install --no-deps -e .

python -m training.data            # IIIT-5K: manifest, labels, quality flags, photo-grouped split
python -m pytest training          # data gates and metric checks
python -m training.synth           # synthetic invoice words, OFL fonts
hf download naver-clova-ix/cord-v2 --repo-type dataset --local-dir data/cord_raw \
    --revision 7f0115a4b758a71d6473b8d085751692da2fef98
echo 7f0115a4b758a71d6473b8d085751692da2fef98 > data/cord_raw.revision
python -m training.cord            # CORD-v2 word crops: train for replay, dev for the punctuation gate
python -m training.pack iiit       # IIIT train/val memmaps
python -m training.export          # docTR's pretrained det + rec -> src/ocr_engine/models (the shipped files)

python -m training.train crnn_mobilenet_v3_large --replay synth,cord_train --punct-val cord_dev \
    --seed 0 --name s2_mbv3_s0
python -m training.export --rec-ckpt runs/s2_mbv3_s0/best.pt --out data/models/s2_mbv3_s0
python -m training.evaluate --model onnx:data/models/s2_mbv3_s0/rec.onnx    # validation
python -m training.ship_rule       # applies the pre-declared rule -> results/selection.json
python -m training.train crnn_mobilenet_v3_large --no-iiit --replay synth,cord_train \
    --punct-val cord_dev --seed 0 --name d_mbv3_s0        # seeds 0-2: rule D, no IIIT images
python -m training.d_rule          # rule D for those seeds -> results/d_rule.json
python -m training.evaluate --model onnx:src/ocr_engine/models/rec.onnx --split test   # once per model
python -m training.test_report --split test   # slices, McNemar, audited labels -> results/test_report_test.json
python -m training.eda && python -m training.eda --results   # figures in results/eda/

python -m training.tau             # τ on CORD dev -> results/tau.json
python -m training.cord_eval --split dev
python -m training.residual        # needs Tesseract on the PATH
python -m training.quantize        # INT8 variants and their gates -> data/models/int8 (not bundled)
python -m training.benchmark --page tests/pages/typical_invoice.png   # CPU latency and memory
python scripts/make_examples.py   # samples/ and docs/before_after.png; needs ../data and the test predictions (not shipped)
python scripts/make_doc_figures.py # docs/model_comparison.png and docs/pipeline.png, from the shipped results/ and engine only
python -m pytest                   # engine, CLI, API and packaging tests
```

`training.evaluate --split test` and `training.cord_eval --split test` refuse to score the same model
or engine twice, so on this copy they refuse the shipped models, whose single runs are logged in
`results/test_runs.log` and `results/cord_test_runs.log`. Scoring IIIT-5K test also needs the label review,
which is not included because it shows IIIT-5K labels. `docs/RESULTS.md` has every number with its source, `docs/EDA.md` covers the data analysis, `docs/DATA_CARD.md` the data, its licences
and limits, and `docs/MODEL_SELECTION.md` the models and ideas compared and why this stack won.

## Limitations

- **Handwriting** is not recognized. The detector finds much of it, so it is usually removed, but
  this is not measured.
- **Non-Latin scripts** come out as junk words in the JSON. The detector still finds them, and
  they are removed.
- **Rotated pages** are not corrected: a page turned 90° gives junk words. Text removal still
  covers the detected boxes.
- **Words tilted 15° or more, and curved words,** are mostly misread, because words are cut as upright boxes and read
  as straight strips. On IIIT-5K test: 85.7% of straight words tilted under 5° are read right,
  49.2% at 15–30°, 2.9% at 30° or more and 13.5% of curved ones
  (`results/experiments/tilt_slice.json`). The 174 words tilted 15° or more or curved hold 131 of the
  529 errors. Text removal's first pass does not need the word read, so it still covers them.
- **Small print on large pages can survive text removal.** A page up to 2:1 is shrunk whole to the
  1024 px canvas, so an A4 scan at 300 dpi is read at 0.29×. On such pages, measured with synthetic
  text (`results/experiments/large_page_limit.json`): with ordinary spacing, at most 0.2% of words
  with 8–12 px capitals kept more than half their ink; with dense 1 px-stroke fine print, 99% at
  8 px and 13–23% at 10–14 px did; from 16 px capitals (about 1/220 of the page's long side, roughly
  5.5-pt type) none did. At the 1700×2200 benchmark size, dense 8 px print kept 10% and 12 px none.
  Cutting the page in half before running it removes the 12 px case and leaves 6% at 8 px. Reading
  such pages in tiles, as pages longer than 2:1 already are, would fix it; it was not done because
  tiling every page read below 0.35× would change 15 of the 100 CORD test pages, which were scored
  once. These A4 pages took 2–25 s each in that experiment (single runs, not a benchmark).
- **Single-word scene photos are harder to clean than documents.** On the 50 IIIT-5K test examples,
  letters can still be read after text removal on 5: the "77", "USE" and part of the "O" of "HOUSE",
  the first "A" of "AVATAR", "De" of "Dennis" and, faintly, "FANDOM". Small fragments that spell nothing remain on
  "BILLBOARD" and "UNIVERSITY". The removal mask did not cover the whole word, and the engine's check after
  removal did not recognize what was left as the word, so it did not try again. When a word fills the whole image,
  the last-resort fill can repaint all of it in one colour (`samples/outputs/683_5_redacted.png` is
  white). Inpainting can also change the picture around a word: on `samples/2020_1.png` the white
  corner beside the black sign came out dark. Text cut off at the image's edge is not detected and stays: above "EXPENDABLES"
  (`samples/70_2.png`) the half-cut line of names can still be read when enlarged. On whole receipt
  pages, Tesseract re-read 0 of 990 words (Results).
- **Faint marks** such as light watermarks, stamps and signatures can be missed by the detector,
  and then they are not removed. "No visible text" is measured (above), not proven.
- **Speed was measured on one fast 24-thread CPU.** With 4 threads the typical page took 1.08 s at
  p95 (12 runs, busy machine), over the 1.0 s budget.
- **Text removal covers more than the words.** About a third of the detected boxes match no
  ground-truth word at IoU 0.5 (detection precision 64% on CORD dev): unannotated marks, and words
  boxed differently from the annotation. Removal covers them all, on purpose.
- **IIIT-5K has no licence.** 50 of its test images are included in `samples/` as examples, by the
  author's choice; no other IIIT-5K image is in this package.
- **Validation is small** (400 words from 147 photos), so differences under about 2 points are
  within noise, and it comes from IIIT-5K's training photos, which docTR's undisclosed pretraining
  data may include. The test views T2 and T3 avoid that, as far as IIIT-5K's own split goes; they
  cannot rule out that the pretraining saw IIIT-5K test images.
- **Scene text the model has not seen is read less well**: 66.9% of IIIT-5K test words that share
  no photo or word with training (view T3), against 82.4% overall.

## Layout

| Path | Role |
|---|---|
| `src/ocr_engine/` | Core library: preprocessing, detection, recognition, text removal. Depends only on numpy, onnxruntime and OpenCV. |
| `src/textrecognizer/` | Interfaces: CLI (`cli.py`), API (`api.py`) and its demo page. They import the engine; the engine never imports them. |
| `training/` | Offline data pipeline, EDA, training, evaluation, ONNX export and the CPU benchmark (torch + docTR). |
| `tests/` | Engine, CLI, API and packaging tests, with their two generated invoice pages in `tests/pages/`: `python -m pytest`. |
| `results/` | The metrics, selection and benchmark files quoted above. |
| `samples/` | 50 IIIT-5K test images picked at random, the CLI's outputs and an answer image for each (`samples/outputs/`), every model's read (`samples/answers.csv`) and a gallery (`samples/README.md`). |
| `docs/` | The report, the reference documents and the figures in them. |
| `scripts/` | `make_zip.py` builds this ZIP from an allowlist and checks that it installs; `make_examples.py` builds `samples/` and `docs/before_after.png`; `make_doc_figures.py` draws `docs/model_comparison.png` and `docs/pipeline.png`. |

## Licences

Code dependencies are Apache-2.0, MIT or BSD. The bundled models are docTR's pretrained weights
(Apache-2.0); see `src/ocr_engine/NOTICE`. CORD-v2 (CC BY 4.0) is used for evaluation and replay
training; the synthetic words are rendered with OFL fonts (`training/fonts/`).
