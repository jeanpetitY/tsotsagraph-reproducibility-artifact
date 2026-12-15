"""Preparation utilities for independently authored nutrition questions."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Sequence

from assistant.benchmark.integrity import sha256_file


QUESTION_COLUMNS = ("question", "question_text")
QUESTION_ID_COLUMNS = ("question_id", "id", "number")
LANGUAGE_COLUMNS = ("language", "lang")
TECHNICAL_MARKERS = (
    "tsotsagraph",
    "sparql",
    "orkg",
    "fruitveg81",
    "food101",
    "uecfood256",
)


def parse_source_spec(value: str) -> tuple[str, Path]:
    """Parse an ``AUTHOR_CODE=CSV_PATH`` command-line value.

    Args:
        value: Source specification containing a pseudonymous author code and
            the path to that author's completed CSV form.

    Returns:
        Normalized author code and source file path.

    Raises:
        ValueError: If the specification is malformed or the author code is
            not suitable for a reproducible identifier.
    """
    author_code, separator, raw_path = value.partition("=")
    author_code = author_code.strip().lower()
    if not separator or not author_code or not raw_path.strip():
        raise ValueError(f"Expected AUTHOR_CODE=CSV_PATH, received: {value}")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", author_code):
        raise ValueError(
            "Author codes must contain only lowercase letters, digits, "
            f"underscores, or hyphens: {author_code}"
        )
    return author_code, Path(raw_path.strip())


def prepare_external_questions(
    sources: Sequence[tuple[str, Path]],
    output_dir: Path,
    release: dict[str, Any],
    near_duplicate_threshold: float = 0.92,
) -> dict[str, Any]:
    """Freeze independently authored questions and create a blind gold sheet.

    The function never reads the knowledge graph. It preserves original
    question wording, removes only exact normalized duplicates, flags possible
    near duplicates for later review, and binds the resulting package to the
    already verified release metadata.

    Args:
        sources: Pseudonymous author codes paired with completed CSV files.
        output_dir: Directory receiving JSONL, annotation, duplicate, and
            manifest artifacts.
        release: Verified immutable graph-release metadata recorded for later
            adjudication without exposing graph content to question authors.
        near_duplicate_threshold: Sequence similarity in ``[0, 1]`` above
            which two retained questions are flagged but not removed.

    Returns:
        JSON-compatible manifest describing inputs, outputs, counts, and
        quality warnings.

    Raises:
        FileNotFoundError: If an author file does not exist.
        ValueError: If author codes repeat, an input schema is invalid, no
            usable question remains, or the threshold is outside ``[0, 1]``.
    """
    if not 0 <= near_duplicate_threshold <= 1:
        raise ValueError("near_duplicate_threshold must be between 0 and 1.")
    author_codes = [author_code for author_code, _ in sources]
    if not sources:
        raise ValueError("At least one external question source is required.")
    if len(author_codes) != len(set(author_codes)):
        raise ValueError("Each external question source needs a unique author code.")

    retained: list[dict[str, Any]] = []
    exact_duplicates: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    input_metadata: list[dict[str, Any]] = []

    for author_code, source_file in sources:
        rows, question_column = _read_author_file(source_file)
        fields = tuple(rows[0]) if rows else ()
        question_id_column = _resolve_column(fields, QUESTION_ID_COLUMNS)
        language_column = _resolve_column(fields, LANGUAGE_COLUMNS)
        input_metadata.append(
            {
                "author_code": author_code,
                "file": source_file.name,
                "sha256": sha256_file(source_file),
                "submitted_rows": len(rows),
                "question_column": question_column,
                "question_id_column": question_id_column,
            }
        )
        for row_number, row in enumerate(rows, start=2):
            question = _clean_question(row.get(question_column, ""))
            source_question_id = str(row.get(question_id_column or "", "")).strip()
            language = str(row.get(language_column or "", "en")).strip() or "en"
            if not question:
                issues.append(
                    {
                        "author_code": author_code,
                        "source_row": row_number,
                        "issue": "empty_question",
                    }
                )
                continue
            normalized = _normalize_question(question)
            if normalized in seen:
                exact_duplicates.append(
                    {
                        "kind": "exact_normalized",
                        "question_id_a": seen[normalized]["id"],
                        "question_id_b": "",
                        "similarity": "1.0000",
                        "question_a": seen[normalized]["question"],
                        "question_b": question,
                        "duplicate_author_code": author_code,
                        "duplicate_source_row": row_number,
                    }
                )
                continue

            question_id = f"external.{hashlib.sha256(normalized.encode()).hexdigest()[:16]}"
            record = {
                "id": question_id,
                "author_code": author_code,
                "source_question_id": source_question_id,
                "question": question,
                "language": language,
                "source_file": source_file.name,
                "source_row": row_number,
            }
            retained.append(record)
            seen[normalized] = record
            issues.extend(_question_issues(record))

    if not retained:
        raise ValueError("No usable external question was found.")

    near_duplicates = _near_duplicates(retained, near_duplicate_threshold)
    output_dir.mkdir(parents=True, exist_ok=True)
    questions_file = output_dir / "external-questions.jsonl"
    annotation_file = output_dir / "external-gold-annotation.csv"
    duplicates_file = output_dir / "external-duplicates.csv"
    manifest_file = output_dir / "external-benchmark.manifest.json"

    _write_questions(retained, questions_file)
    _write_annotation_sheet(retained, annotation_file)
    _write_duplicates(exact_duplicates + near_duplicates, duplicates_file)

    by_author = {
        author_code: sum(row["author_code"] == author_code for row in retained)
        for author_code in author_codes
    }
    manifest = {
        "protocol": "independent-external-question-authoring-v1",
        "release": release,
        "inputs": input_metadata,
        "counts": {
            "retained_questions": len(retained),
            "retained_by_author": by_author,
            "exact_duplicates_removed": len(exact_duplicates),
            "near_duplicates_flagged": len(near_duplicates),
            "quality_warnings": len(issues),
        },
        "quality_warnings": issues,
        "near_duplicate_threshold": near_duplicate_threshold,
        "outputs": {
            "questions": _file_metadata(questions_file),
            "gold_annotation": _file_metadata(annotation_file),
            "duplicates": _file_metadata(duplicates_file),
        },
    }
    manifest_file.write_text(
        f"{json.dumps(manifest, indent=2, ensure_ascii=False)}\n",
        encoding="utf-8",
    )
    return {**manifest, "manifest_file": manifest_file.as_posix()}


def _read_author_file(path: Path) -> tuple[list[dict[str, str]], str]:
    """Read one UTF-8 CSV authoring form and resolve its question column.

    Args:
        path: Completed external-author CSV file.

    Returns:
        Parsed rows and the recognized question column name.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the CSV has no header or supported question column.
    """
    if not path.is_file():
        raise FileNotFoundError(f"External question file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = tuple(reader.fieldnames or ())
        question_column = _resolve_column(fields, QUESTION_COLUMNS)
        if question_column is None:
            raise ValueError(
                f"{path} must contain one of these columns: {QUESTION_COLUMNS}"
            )
        return [dict(row) for row in reader], question_column


def _resolve_column(fields: Sequence[str], candidates: Sequence[str]) -> str | None:
    """Resolve a CSV column without changing the submitted header spelling.

    Args:
        fields: Column names read from the submitted CSV header.
        candidates: Accepted normalized names in preference order.

    Returns:
        The original matching column name, or ``None`` when no candidate is
        present.
    """
    normalized_fields = {column.strip().casefold(): column for column in fields}
    return next(
        (normalized_fields[column] for column in candidates if column in normalized_fields),
        None,
    )


def _clean_question(value: Any) -> str:
    """Normalize Unicode and whitespace without rewriting author wording.

    Args:
        value: Raw CSV cell containing a question.

    Returns:
        NFC-normalized question with repeated whitespace collapsed.
    """
    return " ".join(unicodedata.normalize("NFC", str(value or "")).split())


def _normalize_question(question: str) -> str:
    """Create a punctuation-insensitive key for exact deduplication.

    Args:
        question: Preserved external question text.

    Returns:
        Case-folded alphanumeric token sequence.
    """
    return " ".join(re.findall(r"\w+", question.casefold(), flags=re.UNICODE))


def _question_issues(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Detect quality concerns without modifying or excluding a question.

    Args:
        record: Retained external question record.

    Returns:
        Warning dictionaries suitable for the package manifest.
    """
    question = record["question"]
    normalized = _normalize_question(question)
    issue_names: list[str] = []
    if len(normalized.split()) < 4:
        issue_names.append("very_short_question")
    if not question.rstrip().endswith("?"):
        issue_names.append("missing_question_mark")
    for marker in TECHNICAL_MARKERS:
        if marker in normalized:
            issue_names.append(f"technical_marker:{marker}")
    return [
        {
            "question_id": record["id"],
            "author_code": record["author_code"],
            "source_row": record["source_row"],
            "issue": issue,
        }
        for issue in issue_names
    ]


def _near_duplicates(
    records: Sequence[dict[str, Any]], threshold: float
) -> list[dict[str, Any]]:
    """Flag similar retained questions while preserving both for review.

    Args:
        records: Deduplicated external question records.
        threshold: Minimum normalized sequence similarity to flag.

    Returns:
        Pairwise possible-duplicate rows sorted by input order.
    """
    normalized = [_normalize_question(row["question"]) for row in records]
    flagged: list[dict[str, Any]] = []
    for left_index, left in enumerate(records):
        for right_index in range(left_index + 1, len(records)):
            score = SequenceMatcher(
                None, normalized[left_index], normalized[right_index]
            ).ratio()
            if score < threshold:
                continue
            right = records[right_index]
            flagged.append(
                {
                    "kind": "near_duplicate",
                    "question_id_a": left["id"],
                    "question_id_b": right["id"],
                    "similarity": f"{score:.4f}",
                    "question_a": left["question"],
                    "question_b": right["question"],
                    "duplicate_author_code": "",
                    "duplicate_source_row": "",
                }
            )
    return flagged


def _write_questions(records: Sequence[dict[str, Any]], path: Path) -> None:
    """Write preserved external questions as deterministic JSON Lines.

    Args:
        records: Retained records in source order.
        path: JSONL output path.
    """
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            stream.write("\n")


def _write_annotation_sheet(records: Sequence[dict[str, Any]], path: Path) -> None:
    """Create a blind sheet for graph-grounded gold adjudication.

    Args:
        records: Retained external questions.
        path: CSV output path that intentionally omits author identity.
    """
    fields = (
        "question_id",
        "question_text",
        "language",
        "status",
        "discovered_question_family",
        "difficulty",
        "canonical_answer",
        "answer_unit",
        "answer_entity_iris",
        "food_mentions",
        "food_iris",
        "evidence_triples",
        "source_iris",
        "adjudicator_note",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "question_id": record["id"],
                    "question_text": record["question"],
                    "language": record["language"],
                    "status": "pending",
                }
            )


def _write_duplicates(rows: Sequence[dict[str, Any]], path: Path) -> None:
    """Write exact and possible duplicate pairs for transparent review.

    Args:
        rows: Duplicate diagnostics produced during preparation.
        path: CSV output path.
    """
    fields = (
        "kind",
        "question_id_a",
        "question_id_b",
        "similarity",
        "question_a",
        "question_b",
        "duplicate_author_code",
        "duplicate_source_row",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _file_metadata(path: Path) -> dict[str, Any]:
    """Describe one generated artifact for the reproducibility manifest.

    Args:
        path: Generated file whose identity must be frozen.

    Returns:
        Relative filename, byte size, and SHA-256 checksum.
    """
    return {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
