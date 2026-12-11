"""Regression coverage for benchmark measurements, scoring and executable identity."""

import hashlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import compare_engines
import read_with_tesseract
import vulkan_vs_cpu
from scoring import score_lines


@pytest.fixture
def case_dir(tmp_path):
    source = ROOT / "samples/corpus"
    cases = json.loads((source / "ground-truth.json").read_text())["cases"]
    case = next(case for case in cases if case["lines"] == [])
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / case["image"]).write_bytes((source / case["image"]).read_bytes())
    (corpus / "ground-truth.json").write_text(json.dumps({"schema_version": 4, "cases": [case]}))
    return corpus, case


def compare(corpus, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["compare", str(corpus.parent), str(corpus)])
    return compare_engines.main()


def write_result(corpus, case, observation=(), **override):
    row = {
        "id": case["id"],
        "variant": case["variant"],
        "truth_lines": case["lines"],
        "observed_lines": list(observation),
        "ms": 20,
        "selection": {"model": "other-tier"},
        "image_sha256": hashlib.sha256((corpus / case["image"]).read_bytes()).hexdigest(),
        **score_lines(case["lines"], observation),
        **override,
    }
    path = corpus.parent / "results-engine.json"
    path.write_text(json.dumps({"engine": "test", "device": "cpu", "rows": [row]}))
    return path


@pytest.mark.parametrize("observation", [[], ["noise"]])
def test_negative_only_comparison(case_dir, monkeypatch, capsys, observation):
    """VOCR-0154"""
    corpus, case = case_dir
    write_result(corpus, case, observation)
    assert compare(corpus, monkeypatch) == 0
    report = capsys.readouterr().out
    assert "n/a" in report and ("100%" if not observation else " 0%") in report


def test_empty_result_directory_is_a_refusal(case_dir, monkeypatch, capsys):
    """VOCR-0157"""
    corpus, _ = case_dir
    assert compare(corpus, monkeypatch) == 2
    assert "no result" in capsys.readouterr().err


@pytest.mark.parametrize(
    "field,value",
    [
        ("truth_lines", ["stale"]),
        ("exact", False),
        ("word_distance", True),
        ("char_length", 20),
        ("ms", float("nan")),
        ("ms", -1),
        ("ms", None),
        ("ms", True),
        ("image_sha256", "wrong"),
    ],
)
def test_invalid_result_is_named_before_printing(case_dir, monkeypatch, capsys, field, value):
    """VOCR-0137, VOCR-0155, VOCR-0161"""
    corpus, case = case_dir
    path = write_result(corpus, case, **{field: value})
    if value is None:
        doc = json.loads(path.read_text())
        del doc["rows"][0][field]
        path.write_text(json.dumps(doc))
    assert compare(corpus, monkeypatch) == 2
    capture = capsys.readouterr()
    assert not capture.out
    assert path.name in capture.err and case["id"] in capture.err


@pytest.mark.parametrize("issue", ["duplicate", "missing-size"])
def test_runner_rejects_bad_manifest_before_ocr(case_dir, monkeypatch, issue):
    """VOCR-0156"""
    corpus, case = case_dir
    path = corpus / "ground-truth.json"
    if issue == "missing-size":
        del case["size"]
    path.write_text(
        json.dumps({"schema_version": 4, "cases": [case, case] if issue == "duplicate" else [case]})
    )
    monkeypatch.setattr(sys, "argv", ["tess", str(corpus)])
    monkeypatch.setattr(
        read_with_tesseract.subprocess, "run", lambda *a, **k: pytest.fail("ran OCR")
    )
    with pytest.raises(ValueError, match="manifest"):
        read_with_tesseract.main()


@pytest.mark.parametrize("failed_call", [0, 1, 2, None])
def test_tesseract_status_and_version(case_dir, monkeypatch, capsys, failed_call):
    """VOCR-0136, VOCR-0158. Version, warm and timed calls fail independently."""
    import subprocess

    corpus, case = case_dir
    calls = []

    def invoke(args, **kwargs):
        index = 0 if "--version" in args else len(calls) + 1
        if "--version" not in args:
            calls.append(index)
        output = "tesseract 9.1.2\n" if "--version" in args else ""
        return subprocess.CompletedProcess(
            args, 1 if index == failed_call else 0, output, "native error"
        )

    monkeypatch.setattr(sys, "argv", ["tess", str(corpus)])
    monkeypatch.setattr(read_with_tesseract.subprocess, "run", invoke)
    result = read_with_tesseract.main()
    path = corpus.parent / "results-tesseract-psm6.json"
    if failed_call is None:
        document = json.loads(path.read_text())
        assert result == 0 and "9.1.2" in document["engine"]
        assert document["rows"][0]["exact"]
    else:
        assert result != 0 and not path.exists()
        message = capsys.readouterr().err
        assert "native error" in message
        assert ("version" if failed_call == 0 else case["id"]) in message


def test_backend_benchmark_refuses_different_text_at_equal_count(monkeypatch, capsys):
    """VOCR-0164"""
    import scoring

    import vulkanocr.engine

    def engine(*args, options=None):
        line = SimpleNamespace(text="CPU" if options else "GPU")
        return nullcontext(SimpleNamespace(read=lambda rgb: SimpleNamespace(lines=[line])))

    monkeypatch.setattr(sys, "argv", ["compare", "page"])
    monkeypatch.setattr(scoring, "load_rgb", lambda path: None)
    monkeypatch.setattr(vulkanocr.engine, "OcrEngine", engine)
    assert vulkan_vs_cpu.main() != 0
    assert "text" in capsys.readouterr().err


def test_comparison_accepts_same_truth_for_another_tier(case_dir, monkeypatch, capsys):
    corpus, case = case_dir
    case["lines"] = ["page"]
    (corpus / "ground-truth.json").write_text(json.dumps({"schema_version": 4, "cases": [case]}))
    write_result(corpus, case, ["page"])
    assert compare(corpus, monkeypatch) == 0
    assert "0.0000" in capsys.readouterr().out


def test_tesseract_refuses_missing_version_text(monkeypatch):
    monkeypatch.setattr(read_with_tesseract, "_execute", lambda *_args: "")
    with pytest.raises(RuntimeError, match="version"):
        read_with_tesseract._version()
