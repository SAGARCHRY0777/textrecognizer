"""Build the submission ZIP from an allowlist and refuse anything private or IIIT-derived, except
the chosen IIIT-5K test examples in samples/ (scripts/make_examples.py) and what is drawn from them.

    python scripts/make_zip.py                          # dist/textrecognizer_<date>.zip + SHA-256
    python scripts/make_zip.py --install-test           # + unzip, fresh venv, `uv pip install .`, CLI, shipped tests
    python scripts/make_zip.py --install-test --docker  # + build the Dockerfile and run the CLI inside it

Two locks on the door: only allowlisted paths are collected, and every collected file is checked
again (private folders, IIIT pixels by content hash, prediction files that hold IIIT labels, size),
and samples/ must be complete: every example has its row in samples/answers.csv, its EXAMPLE_FILES
in samples/outputs/, and the page that shows them, samples/README.md, exists.
Writes results/zip_report.json, which the ledger turns into gate/zip. Exit 1 if anything is refused
or a check fails.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "textrecognizer"  # folder inside the ZIP
INCLUDE = [
    "README.md", "pyproject.toml", "requirements.txt", ".python-version", "textrecognizer",
    "Dockerfile", ".dockerignore",
    "src/ocr_engine/**/*", "src/textrecognizer/**/*", "tests/*.py", "tests/golden/*", "tests/pages/*.png",
    "samples/*.png", "samples/answers.csv", "samples/README.md", "samples/outputs/*_text.json",
    "samples/outputs/*_redacted.png", "samples/outputs/*_answer.png",
    "training/*.py", "training/fonts/**/*", "docs/*.md", "docs/*.png",
    "results/selection.json", "results/export_parity.json", "results/bench.csv", "results/ledger.jsonl",
    "results/tau.json", "results/int8_report.json", "results/replay_leak.json", "results/redaction_residual.json", "results/cord_*.json",
    "results/test_report_*.json", "results/d_rule.json", "results/test_runs.log", "results/cord_test_runs.log",
    "results/experiments/*.json", "results/experiments/*.csv", "results/experiments/*.txt",
    "results/experiments/scripts/*.py",
    "results/eval/*.json", "results/eda/*.png", "results/eda/summary.json", "scripts/*.py",
]  # fmt: skip
FORBIDDEN = (
    "data/",
    "audit/",
    "runs/",
    ".venv/",
    "dist/",
    "results/eda/private/",
    "docs/private/",
)
# local status tools (a dashboard, a terminal board and its test record), kept out of the submission
PRIVATE = (
    "training/report.py",
    "training/check.py",
    "training/test_status.py",
    "results/tests.json",
)
NOT_CONTENT = {"__pycache__", ".pytest_cache", ".ruff_cache"}
IMAGES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MAX_FILE = 100 * 2**20
EXECUTABLE = {"textrecognizer"}  # the ./textrecognizer launcher keeps its +x bit
CLI_OUTPUTS = (
    "_redacted.png",
    "_text.json",
)  # written next to an input: a sample run is not content (samples/outputs/ holds the shipped examples)
# per example in samples/outputs/: the CLI's two outputs and the answer drawn on the photo
EXAMPLE_FILES = (*CLI_OUTPUTS, "_answer.png")
TEXT = {".py", ".md", ".json", ".jsonl", ".csv", ".txt", ".toml", ".html", ".cfg", ""}
FIXED_TIME = (2026, 1, 1, 0, 0, 0)  # same bytes in, same SHA-256 out, whatever the file mtimes


def machine_paths() -> list[str]:
    """This machine's absolute paths (repo, its parent, home), as text, JSON-escaped and with '/'."""
    roots = [ROOT, Path.home()] + ([ROOT.parent] if ROOT.parent != Path(ROOT.anchor) else [])
    return sorted(
        {
            f(str(r).lower())
            for r in roots
            for f in (str, lambda s: s.replace("\\", "\\\\"), lambda s: s.replace("\\", "/"))
        }
    )


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def collect(root: Path) -> list[Path]:
    """Allowlisted files under root, without caches."""
    found = {p for pat in INCLUDE for p in root.glob(pat) if p.is_file()}
    found -= {root / rel for rel in PRIVATE}  # left out by design, so the build is not refused
    return sorted(
        p
        for p in found
        if not NOT_CONTENT & set(p.relative_to(root).parts)
        and p.suffix != ".pyc"
        and not (p.name.endswith(CLI_OUTPUTS) and p.parent != root / "samples" / "outputs")
    )


def iiit_hashes(root: Path) -> dict[str, str]:
    """{content hash: manifest name, e.g. test/1002_1.png} for all 5000 IIIT-5K images
    (data/manifest.csv). No manifest, no build: without it no file can be shown not to be an IIIT image."""
    with (root / "data" / "manifest.csv").open(encoding="utf-8") as f:
        hashes = {r["sha256"]: r["name"] for r in csv.DictReader(f)}
    if len(hashes) < 5000:
        raise SystemExit(f"data/manifest.csv lists {len(hashes)} IIIT images, expected 5000")
    return hashes


def examples(root: Path) -> set[str]:
    """File names of the IIIT-5K test examples listed in samples/answers.csv."""
    path = root / "samples" / "answers.csv"
    if not path.is_file():
        return set()
    with path.open(encoding="utf-8") as f:
        return {r["image"] for r in csv.DictReader(f)}


def samples_incomplete(root: Path) -> list[tuple[str, str]]:
    """samples/ ships as a set: every example has its row in answers.csv and its EXAMPLE_FILES, the
    gallery samples/README.md exists, and samples/outputs/ holds nothing else. CLI outputs written
    next to a sample (the Quickstart) never ship."""
    listed = examples(root)
    pngs = {p.name for p in (root / "samples").glob("*.png") if not p.name.endswith(CLI_OUTPUTS)}
    out = [(f"samples/{n}", "no row in samples/answers.csv") for n in sorted(pngs - listed)]
    out += [
        (f"samples/{n}", "listed in samples/answers.csv but missing") for n in sorted(listed - pngs)
    ]
    for n in sorted(pngs & listed):
        for end in EXAMPLE_FILES:
            rel = f"samples/outputs/{Path(n).stem}{end}"
            if not (root / rel).is_file():
                out.append((rel, "missing output of a shipped example"))
    stems = {Path(n).stem for n in listed}
    for p in sorted((root / "samples" / "outputs").glob("*")):
        if p.name.endswith(EXAMPLE_FILES) and p.name.rsplit("_", 1)[0] not in stems:
            out.append(
                (f"samples/outputs/{p.name}", "output of an image not in samples/answers.csv")
            )
    if listed and not (root / "samples" / "README.md").is_file():
        out.append(("samples/README.md", "missing: the gallery of the examples"))
    return out


def refusals(root: Path, files: list[Path], iiit: dict[str, str]) -> list[tuple[str, str]]:
    """(path, reason) for every file that must not ship."""
    out, here, shown = [], machine_paths(), examples(root)
    for p in files:
        rel = p.relative_to(root).as_posix()
        if rel.startswith(FORBIDDEN):
            out.append((rel, "private or derived-data path"))
        elif rel in PRIVATE:
            out.append((rel, "local status tool, not part of the submission"))
        elif rel.endswith("_preds.jsonl"):
            out.append((rel, "per-image predictions with IIIT labels"))
        elif (
            p.suffix.lower() in IMAGES
            and (src := iiit.get(sha256(p)))
            and not (p.parent == root / "samples" and src == f"test/{p.name}" and p.name in shown)
        ):  # only the chosen test examples in samples/ (scripts/make_examples.py) may ship
            out.append((rel, "an IIIT-5K image (content hash)"))
        elif p.stat().st_size > MAX_FILE:
            out.append((rel, f"larger than {MAX_FILE >> 20} MB"))
        elif p.suffix.lower() in TEXT and any(
            h in p.read_text(encoding="utf-8", errors="replace").lower() for h in here
        ):
            out.append((rel, "contains an absolute path of this machine (user name, folders)"))
    return out


def write_zip(root: Path, files: list[Path], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            rel = p.relative_to(root).as_posix()
            info = zipfile.ZipInfo(f"{NAME}/{rel}", FIXED_TIME)
            info.create_system = (
                3  # Unix: unzip and tar honour the mode bits only from a Unix entry
            )
            info.external_attr = (0o100755 if rel in EXECUTABLE else 0o100644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes())


def run(cmd: list[str], **kw) -> None:
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def install_test(zip_path: Path, docker: bool) -> dict:
    """Unzip into an empty folder, install the lean way into a fresh venv, run the CLI
    on the sample and the shipped tests."""
    tmp = Path(tempfile.mkdtemp(prefix="tr_zipcheck_"))
    try:
        zipfile.ZipFile(zip_path).extractall(tmp)
        app, out = tmp / NAME, tmp / "out"
        bin_ = app / ".venv" / ("Scripts" if sys.platform == "win32" else "bin")
        t = time.perf_counter()
        run(["uv", "venv", "--python", "3.12", app / ".venv"])
        run(
            ["uv", "pip", "install", "--python", app / ".venv", app]
        )  # the venv folder: works on every OS
        run(
            [
                bin_ / "textrecognizer",
                app / "tests" / "pages" / "synthetic_invoice.png",
                "--out-dir",
                out,
            ]
        )
        words = json.loads((out / "synthetic_invoice_text.json").read_text(encoding="utf-8"))
        assert words and all(set(w) == {"word", "bounding_box"} for w in words), "bad JSON"
        assert (out / "synthetic_invoice_redacted.png").stat().st_size > 0, "no redacted PNG"
        probe = (
            "import importlib.util as u, importlib.resources as r; "
            "assert u.find_spec('torch') is None, 'lean install pulled torch'; "
            "from textrecognizer.api import app; "
            "assert r.files('textrecognizer').joinpath('demo.html').is_file()"
        )
        run([bin_ / "python", "-c", probe])
        # the shipped tests, from the unzipped folder, against the installed package
        run(["uv", "pip", "install", "--python", app / ".venv", "pytest==9.2.0", "httpx==0.29.0"])
        tests = subprocess.run(
            [bin_ / "python", "-m", "pytest", "tests", "-p", "no:cacheprovider"],
            cwd=app, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )  # fmt: skip
        summary = (tests.stdout.strip().splitlines() or ["no output"])[-1]
        print("  shipped tests:", summary)
        if tests.returncode:
            print(tests.stdout[-3000:])  # printed, not stored: it holds this machine's paths
        assert tests.returncode == 0, f"shipped tests failed: {summary}"
        res = {
            "venv": f"ok: {len(words)} words, {time.perf_counter() - t:.0f} s, no torch, API imports",
            "tests": f"ok: {summary}",
        }
        if docker:
            run(["docker", "build", "-t", "textrecognizer-zipcheck", app])
            dout = tmp / "dout"
            dout.mkdir()
            shutil.copy(app / "tests" / "pages" / "synthetic_invoice.png", dout)
            run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "-v",
                    f"{dout}:/data",
                    "textrecognizer-zipcheck",
                    "/data/synthetic_invoice.png",
                ]
            )
            assert (dout / "synthetic_invoice_text.json").exists(), "docker run wrote no JSON"
            res["docker"] = "ok: python:3.12-slim image builds and the CLI runs"
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument(
        "--out", type=Path, default=ROOT / "dist" / f"{NAME}_{time.strftime('%Y%m%d')}.zip"
    )
    a.add_argument(
        "--install-test", action="store_true", help="fresh-venv install + CLI run from the ZIP"
    )
    a.add_argument(
        "--docker",
        action="store_true",
        help="with --install-test: also build and run the Dockerfile",
    )
    args = a.parse_args(argv)

    built = time.time()
    files = collect(ROOT)
    bad = refusals(ROOT, files, iiit_hashes(ROOT)) + samples_incomplete(ROOT)
    print(f"collected {len(files)} allowlisted files")
    groups: dict[str, int] = {}
    for p in files:
        top = p.relative_to(ROOT).parts[0]
        groups[top] = groups.get(top, 0) + 1
    for top, n in sorted(groups.items()):
        print(f"  {top:<20} {n:>4} files")
    report = {"built": built, "files": len(files), "refused": bad}
    if bad:
        print("REFUSED (nothing written):")
        for rel, why in bad:
            print(f"  ✗ {rel}: {why}")
    else:
        write_zip(ROOT, files, args.out)
        digest = sha256(args.out)
        mb = args.out.stat().st_size / 2**20
        report |= {"zip": args.out.name, "bytes": args.out.stat().st_size, "sha256": digest}
        print(f"wrote {args.out} ({mb:.1f} MB)\nSHA-256 {digest}")
        if args.install_test:
            try:
                report["install"] = install_test(args.out, args.docker)
            except Exception as e:  # any failure must replace an older pass in zip_report.json
                report["install"] = {"error": f"{type(e).__name__}: {e}"}
            print("install check:", report["install"])
    (ROOT / "results" / "zip_report.json").write_text(json.dumps(report, indent=2))
    ok = not bad and "error" not in report.get("install", {})
    print(
        "gate/zip:",
        "fail"
        if not ok
        else "built; install not tested"
        if "install" not in report
        else "pass"
        if "docker" in report["install"]
        else "venv pass; Docker not checked (gate pending)",
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
