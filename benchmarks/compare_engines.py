"""Aggregate every engine's results into one comparison."""

from __future__ import annotations

import json
import math
import pathlib
import statistics
import sys

from corpus_schema import image_sha256, load_cases
from scoring import score_lines


def _manifest_path(path: pathlib.Path) -> pathlib.Path:
    return path / "ground-truth.json" if path.is_dir() else path


def validate_result_rows(engine: str, rows: list[dict], expected: dict[str, str]) -> None:
    ids = [row["id"] for row in rows]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    actual = {row["id"]: row["variant"] for row in rows}
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    mismatched = sorted(
        case_id for case_id in set(expected) & set(actual) if expected[case_id] != actual[case_id]
    )
    problems = []
    if duplicates:
        problems.append(f"duplicate ids {duplicates}")
    if missing:
        problems.append(f"missing ids {missing}")
    if extra:
        problems.append(f"extra ids {extra}")
    if mismatched:
        problems.append(f"wrong variants {mismatched}")
    if problems:
        raise ValueError(f"{engine}: result cases differ from the manifest: {'; '.join(problems)}")


def _check_observation(row: dict, case: dict, corpus: pathlib.Path) -> None:
    observed = row["observed_lines"]
    if not isinstance(observed, list) or not all(isinstance(text, str) for text in observed):
        raise ValueError("invalid observed_lines")
    if row["truth_lines"] != case["lines"]:
        raise ValueError("ground truth differs from manifest")
    if row["image_sha256"] != image_sha256(corpus / case["image"]):
        raise ValueError("image checksum differs")
    for field, score in score_lines(case["lines"], observed).items():
        if type(row[field]) is not type(score) or row[field] != score:
            raise ValueError(f"incorrect {field}")


def _check_timing(value) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("ms must be a finite nonnegative number")


def _load_result(path: pathlib.Path, cases: dict, corpus: pathlib.Path) -> dict:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not all(isinstance(doc[key], str) and doc[key] for key in ("engine", "device")):
            raise ValueError("invalid engine or device")
        rows = doc["rows"]
        validate_result_rows(doc["engine"], rows, {key: c["variant"] for key, c in cases.items()})
        for row in rows:
            try:
                _check_timing(row["ms"])
                _check_observation(row, cases[row["id"]], corpus)
            except (ValueError, KeyError, TypeError, OverflowError) as error:
                raise ValueError(f"{row['id']}: {error}") from error
    except (ValueError, KeyError, TypeError, OSError) as error:
        raise ValueError(f"{path}: {error}") from error
    return doc


def _rate(rows: list[dict], unit: str, digits: int) -> str:
    length = sum(row[f"{unit}_length"] for row in rows)
    if not length:
        return "n/a"
    distance = sum(row[f"{unit}_distance"] for row in rows)
    return f"{distance / length:.{digits}f}"


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: compare_engines.py RESULTS_ROOT CORPUS_OR_MANIFEST", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1])
    try:
        manifest = _manifest_path(pathlib.Path(sys.argv[2]))
        cases = {case["id"]: case for case in load_cases(manifest)}
        if not cases:
            raise ValueError("empty corpus")
        documents = [
            _load_result(path, cases, manifest.parent)
            for path in sorted(root.glob("results-*.json"))
        ]
        if not documents:
            raise ValueError(f"no result files in {root}")
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"comparison refused: {error}", file=sys.stderr)
        return 2
    print(
        f"{'engine':34} {'CER':>7} {'WER':>7} {'exact':>7} "
        f"{'ms p50':>8} {'ms p95':>8} {'total s':>8}"
    )
    print("-" * 86)
    summaries = []
    for doc in documents:
        rows = doc["rows"]
        cer, wer = _rate(rows, "char", 4), _rate(rows, "word", 4)
        exact = sum(1 for r in rows if r["exact"]) / len(rows)
        times = sorted(r["ms"] for r in rows)
        p50 = statistics.median(times)
        # The nearest-rank definition: ceil(0.95 * n) as a 1-based rank. The
        # previous expression was one rank low — int(55 * 0.95) - 1 indexed
        # the 52nd of 55 (p92.7), quietly flattering every engine's tail.
        p95 = times[math.ceil(len(times) * 0.95) - 1]
        total = sum(times) / 1000
        summaries.append((doc["engine"], doc["device"], cer, wer, exact, p50, p95, total, rows))
        print(
            f"{doc['engine']:34} {cer:>7} {wer:>7} {exact:6.0%} "
            f"{p50:8.1f} {p95:8.1f} {total:8.1f}"
        )

    print()
    variants = sorted({case["variant"] for case in cases.values()})
    header = f"{'variant':20}" + "".join(
        f"{name.split('/')[-1][:13]:>15}" for name, *_ in summaries
    )
    print(header)
    print("-" * len(header))
    for variant in variants:
        line = f"{variant:20}"
        for *_meta, rows in summaries:
            subset = [r for r in rows if r["variant"] == variant]
            line += f"{_rate(subset, 'char', 3):>15}"
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
