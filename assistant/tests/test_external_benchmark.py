"""Tests for independently authored benchmark-question preparation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from assistant.benchmark.external import parse_source_spec, prepare_external_questions


def _write_questions(path: Path, rows: list[tuple[str, str]]) -> None:
    """Write a compact external-author fixture.

    Args:
        path: CSV fixture path.
        rows: Source identifiers and natural questions.
    """
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("question_id", "question"))
        writer.writerows(rows)


def test_prepare_external_questions_is_blind_and_deduplicated(tmp_path: Path) -> None:
    """Remove exact duplicates while hiding author identity from adjudicators."""
    author_a = tmp_path / "author-a.csv"
    author_b = tmp_path / "author-b.csv"
    _write_questions(
        author_a,
        [
            ("A001", "What nutrients are found in eru?"),
            ("A002", "Where is keleng keleng consumed?"),
        ],
    )
    _write_questions(
        author_b,
        [
            ("B001", "What nutrients are found in eru"),
            ("B002", "Does cassava contain vitamin C?"),
        ],
    )

    manifest = prepare_external_questions(
        sources=(("author-a", author_a), ("author-b", author_b)),
        output_dir=tmp_path / "output",
        release={"release_version": "v2.1.0", "sha256": "abc"},
    )

    assert manifest["counts"]["retained_questions"] == 3
    assert manifest["counts"]["exact_duplicates_removed"] == 1
    annotation = (tmp_path / "output/external-gold-annotation.csv").read_text()
    assert "author_code" not in annotation.splitlines()[0]
    assert "status" in annotation.splitlines()[0]
    records = [
        json.loads(line)
        for line in (tmp_path / "output/external-questions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert {record["author_code"] for record in records} == {
        "author-a",
        "author-b",
    }


def test_prepare_external_questions_flags_but_keeps_technical_wording(
    tmp_path: Path,
) -> None:
    """Report possible contamination without silently rewriting submissions."""
    source = tmp_path / "questions.csv"
    _write_questions(source, [("1", "What does TSOTSAGraph say about cassava?")])

    manifest = prepare_external_questions(
        sources=(("author-a", source),),
        output_dir=tmp_path / "output",
        release={},
    )

    assert manifest["counts"]["retained_questions"] == 1
    assert any(
        warning["issue"] == "technical_marker:tsotsagraph"
        for warning in manifest["quality_warnings"]
    )


def test_prepare_external_questions_accepts_case_insensitive_header(
    tmp_path: Path,
) -> None:
    """Preserve received CSV files whose question header uses title case."""
    source = tmp_path / "questions.csv"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Number", "Question"))
        writer.writerow(("1", "Which nutrients are present in eru?"))

    manifest = prepare_external_questions(
        sources=(("author-b", source),),
        output_dir=tmp_path / "output",
        release={},
    )

    assert manifest["counts"]["retained_questions"] == 1
    assert manifest["inputs"][0]["question_column"] == "Question"
    assert manifest["inputs"][0]["question_id_column"] == "Number"
    record = json.loads(
        (tmp_path / "output/external-questions.jsonl")
        .read_text(encoding="utf-8")
        .strip()
    )
    assert record["source_question_id"] == "1"


def test_parse_source_spec_rejects_missing_author_code() -> None:
    """Reject source specifications that cannot preserve author provenance."""
    with pytest.raises(ValueError, match="AUTHOR_CODE=CSV_PATH"):
        parse_source_spec("questions.csv")
