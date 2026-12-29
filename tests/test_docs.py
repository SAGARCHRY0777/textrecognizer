"""The README and docs point at files that exist, and their key numbers equal results/."""

import csv
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from tests.conftest import EXAMPLES, needs_examples
from training.metrics import adapt, pct

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
DOCS += [ROOT / "samples" / "README.md"] if EXAMPLES else []
TOP = ("src/", "tests/", "training/", "samples/", "scripts/", "docs/", "results/")
# derived or private folders: documented as such, never shipped
NOT_SHIPPED = ("data/", "audit/", "runs/", "dist/", "results/eda/private/", "docs/private/")
# the IIIT-5K examples and the two figures drawn from them, absent from a copy without them
IIIT = ("samples/", "docs/before_after.png", "docs/pipeline.png")
PATH = re.compile(r"`([\w./-]+)`")
LINK = re.compile(r"\]\(([^)\s]+)\)|<img src=\"([^\"]+)\"")
# as in scripts/make_examples.py MODELS (which needs PIL, absent from the lean install):
# gallery column, the name REPORT and the gallery give the model, its test run
MODELS = (
    ("shipped", "mobilenet, pretrained (shipped)", "onnx_rec_2cf89289"),
    ("vgg16", "vgg16, pretrained", "onnx_rec_d564ac30"),
    ("parseq", "PARSeq, pretrained", "doctr_parseq_77771ef9"),
    ("ft_mobilenet_s0", "mobilenet, fine-tuned, seed 0", "onnx_rec_40295b8b"),
    ("ft_mobilenet_s1", "mobilenet, fine-tuned, seed 1", "onnx_rec_2ab0cd11"),
    ("ft_mobilenet_s2", "mobilenet, fine-tuned, seed 2", "onnx_rec_18812f4a"),
    ("ft_vgg16", "vgg16, fine-tuned", "onnx_rec_64fed2f8"),
)


def named_paths(text: str) -> set[str]:
    out = set()
    for m in PATH.findall(text):
        if (
            m.startswith(TOP)
            and not m.startswith(NOT_SHIPPED)
            and (EXAMPLES or not m.startswith(IIIT))
        ):
            out.add(m.rstrip("/."))
    return out


def test_every_path_named_in_readme_and_docs_exists():
    missing = {
        f"{d.name}: {p}"
        for d in DOCS
        for p in named_paths(d.read_text(encoding="utf-8"))
        if not (ROOT / p).exists()
    }
    assert not missing, sorted(missing)


def test_the_path_finder_sees_paths_and_skips_the_rest():
    text = "`src/ocr_engine/` `data/manifest.csv` `results/eval/*.json` `textrecognizer` `docs/EDA.md`."
    assert named_paths(text) == {"src/ocr_engine", "docs/EDA.md"}


def test_every_link_and_image_resolves_from_its_document():
    missing = []
    for d in DOCS:
        for a, b in LINK.findall(d.read_text(encoding="utf-8")):
            target = (a or b).split("#")[0]
            web = target.startswith(("http://", "https://", "mailto:"))
            rel = (
                (d.parent / target).resolve().relative_to(ROOT).as_posix()
                if target and not web
                else ""
            )
            if rel and not (ROOT / rel).exists() and (EXAMPLES or not rel.startswith(IIIT)):
                missing.append(f"{d.relative_to(ROOT)}: {target}")
    assert not missing, missing


def fixed(x: float, nd: int = 2) -> str:
    """A plain value rounded half-up, like pct() but without the x100."""
    return str(Decimal(str(float(x))).quantize(Decimal(1).scaleb(-nd), ROUND_HALF_UP))


def test_fixed_rounds_half_up():
    assert [fixed(0.175), fixed(0.9239), fixed(0.385)] == ["0.18", "0.92", "0.39"]


def _json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _models() -> dict:
    return _json("test_report_test.json")["models"]


def _rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))


def _flat(doc: str) -> str:
    """The document on one line, bold removed, so a wrapped sentence still matches."""
    return " ".join((ROOT / doc).read_text(encoding="utf-8").replace("**", "").split())


def test_model_rows_in_report_and_results_equal_the_test_report():
    """Each model's row names it and has its T0 accuracy with CI, CER, character P/R and mean edit
    distance; REPORT's row also has T3."""
    models = _models()
    for doc in ("docs/REPORT.md", "docs/RESULTS.md"):
        lines = (ROOT / doc).read_text(encoding="utf-8").replace("**", "").splitlines()
        for _, name, run in MODELS:
            m = models[f"test_{run}"]
            ci = m["views"]["T0"]["original"]["ci"]
            p, lo, hi = ci["acc"]
            t0 = f"{pct(p)} [{pct(lo)}, {pct(hi)}]"
            row = [ln for ln in lines if ln.startswith("|") and t0 in ln]
            assert len(row) == 1, (doc, run, t0, len(row))
            cells = [pct(ci["cer"][0], 2), f"{pct(ci['char_p'][0])} / {pct(ci['char_r'][0])}"]
            cells.append(fixed(ci["mean_lev"][0]))
            if doc == "docs/REPORT.md":
                cells += [f"| {name} |", pct(m["views"]["T3"]["original"]["ci"]["acc"][0])]
            else:
                cells.append(f"@{run[-8:]}")
            assert all(c in row[0] for c in cells), (doc, run, cells, row[0])


def test_demo_page_scores_equal_the_test_report():
    """The browser page's comparison table: each scored model's name, T0 with CI, T3 and CER."""
    page = (ROOT / "src" / "textrecognizer" / "demo.html").read_text(encoding="utf-8")
    models = _models()
    for _, name, run in MODELS:
        ci = models[f"test_{run}"]["views"]["T0"]["original"]["ci"]
        p, lo, hi = ci["acc"]
        t3 = models[f"test_{run}"]["views"]["T3"]["original"]["ci"]["acc"][0]
        row = [ln for ln in page.splitlines() if f'rec: "{run[-8:]}"' in ln]
        assert len(row) == 1, run
        cells = [f'name: "{name}"', f't0: "{pct(p)} [{pct(lo)}, {pct(hi)}]"', f't3: "{pct(t3)}"']
        cells.append(f'cer: "{pct(ci["cer"][0], 2)}"')
        assert all(c in row[0] for c in cells), (run, cells, row[0])


@needs_examples
def test_gallery_scores_equal_the_answers_csv_and_the_test_report():
    rows = _rows(ROOT / "samples" / "answers.csv")
    text = (ROOT / "samples" / "README.md").read_text(encoding="utf-8")
    models = _models()
    for col, name, run in MODELS:
        n = sum(adapt(r[f"read_{col}"], False) == adapt(r["label"], False) for r in rows)
        p, lo, hi = models[f"test_{run}"]["views"]["T0"]["original"]["ci"]["acc"]
        assert f"| {name} | {n} of {len(rows)} | {pct(p)}% [{pct(lo)}, {pct(hi)}] |" in text, col


@needs_examples
def test_counts_quoted_from_the_50_examples_equal_the_answers_csv():
    rows = _rows(ROOT / "samples" / "answers.csv")
    n = len(rows)
    right = sum(r["correct_shipped"] == "yes" for r in rows)
    empty = [r for r in rows if not r["cli_json_words"]]
    none = sum(not r["cli_reads"] for r in empty)
    right_empty = sum(r["correct_shipped"] == "yes" for r in empty)
    expected = {
        "samples/README.md": [
            f"The JSON is empty for {len(empty)} of the {n} images. On {len(empty) - none} of them",
            f"on {none} the detector found no word at all",
        ],
        "README.md": [
            f"right on {right} of these {n}",
            f"On {len(empty)} of the {n} the JSON is empty: on {len(empty) - none} every read fell "
            f"below τ, and on {none} no word was found",
        ],
        "docs/REPORT.md": [
            f"{len(empty)} of the {n} examples in `samples/` have an empty JSON, although the "
            f"recognizer reads {right_empty} of those {len(empty)} correctly",
            f"On those {n} the shipped model is right {right} times",
        ],
    }
    for doc, strings in expected.items():
        text = _flat(doc)
        assert all(s in text for s in strings), (doc, [s for s in strings if s not in text])


def test_headline_numbers_equal_their_sources():
    shipped = _models()["test_onnx_rec_2cf89289"]["views"]
    cord = _json("cord_test.json")["rows"]["e2e_exact"]["f1"]
    left = _json("redaction_residual.json")["cord_test"]
    bench = _rows(RESULTS / "bench.csv")
    quiet = [r for r in bench if r["window"] == "quiet" and r["rec"].startswith("crnn_mobile")][-1]
    expected = [
        f"{pct(shipped['T0']['original']['ci']['acc'][0])}%",
        f"{pct(shipped['T3']['original']['ci']['acc'][0])}%",
        f"{pct(cord[0])}%",
        f"{left['left']} of {left['tesseract_read']:,}",
        f"{fixed(quiet['p95_s'])} s",
    ]
    for doc in ("README.md", "docs/REPORT.md"):
        text = _flat(doc)
        assert all(s in text for s in expected), (doc, [s for s in expected if s not in text])
