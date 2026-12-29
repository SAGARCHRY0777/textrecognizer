# Architecture

For engineers who will run, change or extend the code: how the parts fit together and which way
the dependencies point.

Two installable packages and one offline folder. The diagrams are Mermaid; GitHub, VS Code and most
Markdown viewers render them.

| Part | Path | Depends on | Ships in `pip install .` |
|---|---|---|---|
| Engine (core library) | `src/ocr_engine/` | numpy, onnxruntime, OpenCV | yes, with `det.onnx` + `rec.onnx` |
| Interfaces | `src/textrecognizer/` | the engine; FastAPI + uvicorn for the API | yes |
| Offline ML | `training/` | torch, docTR, scikit-learn, rapidfuzz | no (full environment only) |

## Who uses what

```mermaid
flowchart LR
  user([CLI user]) --> cli["textrecognizer image.png"]
  client([API client]) --> ocr["POST /v1/ocr → JSON"]
  client --> red["POST /v1/redact → PNG"]
  ops([Operator]) --> health["GET /health · Docker"]
  reviewer([Reviewer in a browser]) --> demo["GET / page: words and boxes, recognizers compared, via /v1/ocr, /v1/steps, /v1/usage · /docs"]
  dev([ML developer]) --> train["python -m training.* : data, train, evaluate, export, benchmark"]
  cli & ocr & red & demo --> engine[[ocr_engine]]
  train -- "writes det.onnx, rec.onnx" --> engine
```

## Components and the dependency rule

Interfaces import the engine; the engine never imports an interface, torch, FastAPI or argparse
(`tests/test_engine.py` checks this). Training reuses the engine's own
preprocessing functions, so a training crop and an inference crop are made by the same code.

```mermaid
flowchart TB
  subgraph Interfaces["src/textrecognizer"]
    CLI["cli.py · argparse"]
    API["api.py · FastAPI"]
    DEMO["demo.html"]
  end
  subgraph Engine["src/ocr_engine"]
    ENG["engine.py · OCREngine"]
    IO["image_io.py · decode, encode_png"]
    PRE["preprocess.py"]
    DET["detector.py · DBNet ONNX + DB post-processing"]
    REC["recognizer.py · CRNN ONNX + CTC"]
    RED["redact.py · stroke mask, inpaint, fill"]
    M[("models/det.onnx, rec.onnx")]
  end
  subgraph Offline["training (torch + docTR)"]
    DATA["data.py, synth.py, cord.py, pack.py"]
    TR["train.py"]
    EV["evaluate.py, metrics.py, ship_rule.py"]
    EX["export.py"]
    BE["benchmark.py"]
  end
  CLI --> ENG
  CLI --> IO
  API --> ENG
  API --> IO
  API -.serves.-> DEMO
  ENG --> PRE & DET & REC & RED
  DET & REC -.load.-> M
  DATA -.uses crop, fit_pad.-> PRE
  DATA --> TR --> EV --> EX --> M
  BE --> ENG
```

## Engine classes

One implementation of each; no plug-in interfaces. `Word.confidence` stays inside the engine: the
JSON holds only `word` and `bounding_box`.

```mermaid
classDiagram
  class OCREngine {
    +load(model_dir, config) OCREngine
    +run(rgb) list~Word~
    +redact(rgb) ndarray
    +process(rgb) tuple
  }
  class EngineConfig {
    grayscale, sharpen, max_side
    bin_thresh, box_thresh
    redact_bin_thresh, redact_box_thresh
    tau, crop_pad, verify_passes
    threads, precision
  }
  class Word {
    word: str
    bounding_box: top, left, bottom, right
    confidence: float
    +to_json() dict
  }
  class Detector {
    +prob_map(rgb, max_scale) ProbMap
    +boxes(pm, bin_thresh, box_thresh) ndarray
  }
  class Recognizer {
    +logits(crops) ndarray
    +recognize(crops) list
  }
  OCREngine --> EngineConfig
  OCREngine --> Detector
  OCREngine --> Recognizer
  OCREngine ..> Word : returns
  OCREngine ..> redact : inpaint_regions, fill_regions
  OCREngine ..> preprocess : scale, to_grayscale, sharpen, crop
```

| Module | Public functions |
|---|---|
| `image_io.py` | `decode(bytes)`: PNG or JPEG only; rejects more than 50 MP from the header before decoding; alpha composited on white (on black when the text-sized ink is light: white text on transparency); 16-bit shifted to 8. `encode_png(rgb)`. |
| `preprocess.py` | `scale`, `to_grayscale`, `sharpen` (the spec's steps; grayscale and sharpen are off by default and switchable), `crop`, `fit_pad`, `resize_pad` (32×128, aspect kept, pad right/bottom), `normalize`. |
| `detector.py` | DBNet `db_mobilenet_v3_large`. Pages larger than the 1024 canvas are fitted as docTR does, except pages longer than 2:1 (receipts, strips), which are read in overlapping canvas-size tiles stitched into one probability map (at most 16 tiles); smaller images are centred at native size and read again at up to 2× if the text found is tiny. Box post-processing follows docTR's (threshold, 3×3 opening, contours, unclip). |
| `recognizer.py` | CRNN `crnn_mobilenet_v3_large`, crops batched in reading order. Crops wider than 8:1 are split into overlapping 6:1 pieces and the reads merged (`split_wide`, `merge_strings`). `ctc_greedy` decodes; the CTC blank is the last index. |
| `redact.py` | `stroke_mask` (Otsu, polarity from the border), `inpaint_regions` (OpenCV Navier–Stokes inpainting per box region, every box masked before any is filled), `fill_regions` (median-ring fill, last resort), `grow`. |
| `engine.py` | `OCREngine`, `EngineConfig`, `Word`. ONNX Runtime sessions use full graph optimization at load time and no thread spinning; `OCR_THREADS` sets intra-op threads. |

## CLI: `textrecognizer image.png`

```mermaid
sequenceDiagram
  actor U as User
  participant CLI as cli.py
  participant E as OCREngine
  participant D as Detector
  participant R as Recognizer
  participant X as redact.py
  U->>CLI: textrecognizer image.png
  CLI->>E: OCREngine.load() (det.onnx + rec.onnx, once)
  CLI->>CLI: decode(bytes) → RGB
  CLI->>E: process(rgb)
  E->>D: prob_map(page), one pass shared by OCR and text removal
  E->>D: boxes(OCR thresholds)
  E->>R: recognize(crops in reading order)
  E->>D: boxes(lower text-removal thresholds)
  E->>X: inpaint_regions(boxes)
  loop verify, at most 2 passes
    E->>D: detect again on the cleaned image
    E->>R: re-read what was found
    E->>X: inpaint again, whole box, where text is still readable
  end
  E->>X: fill_regions(anything still readable)
  E-->>CLI: words, image with its text removed
  CLI->>U: image_text.json, image_redacted.png
```

## API: one engine per process, one request at a time

```mermaid
sequenceDiagram
  actor C as Client
  participant F as FastAPI (thread pool)
  participant L as threading.Lock
  participant E as OCREngine
  Note over F,E: lifespan loads the engine once, before uvicorn serves any request
  C->>F: POST /v1/ocr (multipart field "file")
  F->>F: body over 10 MiB → 413 · not a PNG → 415 · unreadable → 400
  F->>L: acquire
  L->>E: run(rgb)
  E-->>F: words
  F->>L: release
  F-->>C: 200 [{"word", "bounding_box"}]
  C->>F: GET /health (async, never waits for the lock)
  F-->>C: 200 {"status": "ok"}
```

The lock keeps ONNX Runtime's thread pool from being oversubscribed by parallel requests. Scale by
running more processes or containers, each with `--workers 1`.

## Offline pipeline (not shipped in the runtime install)

Everything under `training/` runs with `python -m training.<module>` in the full environment
(torch + docTR). Data flows top to bottom; `docs/RESULTS.md` quotes the files in the last column.

| Module | What it does | What it writes |
|---|---|---|
| `data.py` | IIIT-5K ingest, schema and label checks, quality flags, photo-grouped validation split | `data/` (manifest, labels, splits, test views, shuffled lexicons) |
| `check_data.py` | The data gates (stages a–i and k below; augmentation, j, is docTR's reference set and has no gate), run by `pytest training` | none |
| `synth.py`, `cord.py` | Replay words: OFL-font synthetic invoice words; CORD-v2 word crops (train for replay, dev for the punctuation gate; test never cut) | `data/packed/` |
| `pack.py` | 32×128 memmaps built with the engine's own `fit_pad` | `data/packed/` |
| `train.py` | Fine-tunes a docTR CRNN on IIIT-5K plus replay (`--no-iiit`: replay only, for rule D) | `runs/<name>/` |
| `export.py` | ONNX export with parity checks; without a checkpoint it exports the shipped pretrained models | `src/ocr_engine/models/` (or `--out`) |
| `evaluate.py` | Scores a recognizer on validation, or on test once per model | `results/eval/` |
| `ship_rule.py`, `d_rule.py` | The rules fixed before training (rules 1–2, rule D) | `results/selection.json`, `results/d_rule.json` |
| `test_report.py` | Test views T0–T3, slices, McNemar, audited labels, photo-clustered CIs | `results/test_report_{val,test}.json` |
| `label_audit.py` | Candidates for the test-label review | `results/eda/private/` (not shipped: IIIT crops) |
| `tau.py`, `cord_eval.py` | τ sweep on CORD dev; page-level CORD scoring (test once per engine) | `results/tau.json`, `results/cord_{dev,test}.json` |
| `residual.py` | Tesseract check that removed text cannot be re-read | `results/redaction_residual.json` |
| `quantize.py` | INT8 variants and their agreement checks against FP32 | `data/models/int8/`, `results/int8_report.json` |
| `benchmark.py` | CPU latency and peak memory of the whole CLI path | `results/bench.csv` (or `--out`) |
| `metrics.py` | CER, character precision/recall, edit distance, bootstrap CIs, McNemar, CTC lexicon scores | none |
| `eda.py` | Data-analysis figures | `results/eda/` |
| `ledger.py` | Collects every result file into one append-only log | `results/ledger.jsonl` |

The ship rule applied to the trained recognizers kept the pretrained docTR model: no fine-tune beat
it on validation with a paired-bootstrap 95% CI that excludes 0 (see `results/selection.json`).

## Deployment

```mermaid
flowchart LR
  subgraph Local["Local install (Windows, Linux, macOS 14+ arm64)"]
    venv["pip install ."] --> c1["textrecognizer CLI"]
    venv --> u1["uvicorn textrecognizer.api:app --workers 1"]
  end
  subgraph Container["Docker: python:3.12-slim"]
    img["Dockerfile: pip install ."] --> c2["entrypoint: textrecognizer"]
    img --> u2["--entrypoint uvicorn … --host 0.0.0.0"]
  end
  lb["load balancer"] --> u2
```

No network access at runtime: the models are package data, and the tests run with sockets disabled
(`tests/conftest.py`).

## Terms used in code comments and the ledger

| Term | Meaning |
|---|---|
| audit N, `fix/auditN-k` | Internal review round N, finding k. Each fix has a `fix/…` row in `results/ledger.jsonl` naming its regression test. |
| stages a–k | The data-pipeline stages (ingest, schema, labels, quality, leakage, split, synthetic, CORD crops, packing, augmentation, loader). `training/check_data.py` gates all but j, augmentation, which uses docTR's reference set. |
| S0, S2 | Pretrained (zero-shot) and fine-tuned recognizers. |
| rule 1, rule 2, rule D | The ship rules fixed before training (`docs/RESULTS.md` §1.3). |
| `gate/…`, `exp/…`, `eval/…`, `bench/…` | Ledger ids: a pass/fail check, a measured design decision, a model score, a benchmark row. |
| plan §…; `check.py`, `report.py`, `tests.json`, `zip_report.json` | The working plan and local status tools (a terminal board, a dashboard and their records), kept out of the submission. The plan's decisions are in `docs/MODEL_SELECTION.md` and `docs/RESULTS.md`; `gate/tests` and `gate/zip` rows record what those tools found. |
