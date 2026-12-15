"""Validation and freezing of independently authored QA gold annotations."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from rdflib import Graph, URIRef

from assistant.benchmark.integrity import sha256_file


ALLOWED_STATUSES = {
    "answerable",
    "partially_answerable",
    "unsupported",
    "ambiguous",
    "excluded",
}
ALLOWED_DIFFICULTIES = {"simple", "moderate", "complex"}
ANSWERABLE_STATUSES = {"answerable", "partially_answerable"}
ABSTENTION_STATUSES = {"unsupported", "ambiguous"}


def validate_external_gold(
    graph: Graph,
    questions_file: Path,
    annotations_file: Path,
    output_dir: Path,
    release: dict[str, Any],
    development_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate external gold annotations and freeze leakage-safe partitions.

    Args:
        graph: Parsed immutable TSOTSAGraph release used to verify evidence.
        questions_file: Prepared external-question JSONL retaining authorship
            provenance but no graph-derived answers.
        annotations_file: Completed blind gold-adjudication CSV.
        output_dir: Directory receiving validation, benchmark, split, excluded,
            and manifest artifacts.
        release: Verified release identity recorded in the final manifest.
        development_ratio: Desired fraction of retained questions assigned to
            development while keeping shared food entities in one partition.
        seed: Deterministic seed incorporated into group ordering.

    Returns:
        Validation report and output metadata. Final benchmark files are only
        written when every retained annotation is valid and non-pending.

    Raises:
        ValueError: If the development ratio is invalid or an input file has a
            malformed schema or duplicate identifier.
    """
    if not 0 < development_ratio < 1:
        raise ValueError("development_ratio must be strictly between 0 and 1.")
    questions = _read_questions(questions_file)
    annotations = _read_annotations(annotations_file)
    issues: list[dict[str, str]] = []
    expected_ids = set(questions)
    annotation_ids = set(annotations)
    for question_id in sorted(expected_ids - annotation_ids):
        issues.append({"question_id": question_id, "issue": "missing_annotation"})
    for question_id in sorted(annotation_ids - expected_ids):
        issues.append({"question_id": question_id, "issue": "unknown_annotation"})

    records: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for question_id, question in questions.items():
        annotation = annotations.get(question_id)
        if annotation is None:
            continue
        item_issues, record = _validate_annotation(graph, question, annotation)
        issues.extend(
            {"question_id": question_id, "issue": issue} for issue in item_issues
        )
        if record is None:
            continue
        if record["status"] == "excluded":
            excluded.append(record)
        else:
            records.append(record)

    output_dir.mkdir(parents=True, exist_ok=True)
    report_file = output_dir / "external-validation-report.json"
    report: dict[str, Any] = {
        "questions_file": questions_file.name,
        "questions_sha256": sha256_file(questions_file),
        "annotations_file": annotations_file.name,
        "annotations_sha256": sha256_file(annotations_file),
        "submitted_question_count": len(questions),
        "retained_question_count": len(records),
        "excluded_question_count": len(excluded),
        "status_counts": dict(sorted(Counter(row["status"] for row in records).items())),
        "category_counts": dict(
            sorted(Counter(row["category"] for row in records).items())
        ),
        "issue_count": len(issues),
        "valid": not issues,
        "issues": issues,
    }
    report_file.write_text(
        f"{json.dumps(report, indent=2, ensure_ascii=False)}\n",
        encoding="utf-8",
    )
    if issues:
        return {**report, "validation_report": report_file.as_posix()}

    split_by_id = _assign_splits(records, development_ratio, seed)
    for record in records:
        record["split"] = split_by_id[record["id"]]
    benchmark_file = output_dir / "external-benchmark.jsonl"
    development_file = output_dir / "external-benchmark.development.jsonl"
    test_file = output_dir / "external-benchmark.test.jsonl"
    excluded_file = output_dir / "external-excluded.csv"
    manifest_file = output_dir / "external-benchmark.manifest.json"
    _write_jsonl(records, benchmark_file)
    _write_jsonl(
        [row for row in records if row["split"] == "development"],
        development_file,
    )
    _write_jsonl([row for row in records if row["split"] == "test"], test_file)
    _write_excluded(excluded, excluded_file)
    split_counts = Counter(row["split"] for row in records)
    author_counts = Counter(row["author_code"] for row in records)
    manifest = {
        "protocol": "independent-external-qa-gold-v1",
        "release": release,
        "seed": seed,
        "development_ratio": development_ratio,
        "question_count": len(records),
        "split_counts": dict(sorted(split_counts.items())),
        "status_counts": report["status_counts"],
        "category_counts": report["category_counts"],
        "author_counts": dict(sorted(author_counts.items())),
        "inputs": {
            "questions": _file_metadata(questions_file),
            "annotations": _file_metadata(annotations_file),
        },
        "outputs": {
            "benchmark": _file_metadata(benchmark_file),
            "development": _file_metadata(development_file),
            "test": _file_metadata(test_file),
            "excluded": _file_metadata(excluded_file),
            "validation_report": _file_metadata(report_file),
        },
    }
    manifest_file.write_text(
        f"{json.dumps(manifest, indent=2, ensure_ascii=False)}\n",
        encoding="utf-8",
    )
    return {
        **report,
        "split_counts": dict(sorted(split_counts.items())),
        "manifest_file": manifest_file.as_posix(),
        "artifacts": [
            benchmark_file.as_posix(),
            development_file.as_posix(),
            test_file.as_posix(),
            excluded_file.as_posix(),
            report_file.as_posix(),
            manifest_file.as_posix(),
        ],
    }


def _read_questions(path: Path) -> dict[str, dict[str, Any]]:
    """Read prepared questions and enforce unique stable identifiers.

    Args:
        path: JSONL produced by ``benchmark-external-prepare``.

    Returns:
        Question records keyed by stable identifier.

    Raises:
        FileNotFoundError: If the prepared file is absent.
        ValueError: If JSON is malformed or an identifier is missing/repeated.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Prepared external questions not found: {path}")
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
            question_id = str(record.get("id", "")).strip()
            if not question_id or question_id in records:
                raise ValueError(f"Missing or duplicate question id: {question_id}")
            records[question_id] = record
    if not records:
        raise ValueError(f"Prepared external questions are empty: {path}")
    return records


def _read_annotations(path: Path) -> dict[str, dict[str, str]]:
    """Read the completed blind adjudication sheet by question identifier.

    Args:
        path: Gold-adjudication CSV completed against the frozen graph.

    Returns:
        Annotation rows keyed by question identifier.

    Raises:
        FileNotFoundError: If the annotation file is absent.
        ValueError: If required columns or unique identifiers are missing.
    """
    if not path.is_file():
        raise FileNotFoundError(f"External gold annotations not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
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
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        records: dict[str, dict[str, str]] = {}
        for row in reader:
            question_id = row.get("question_id", "").strip()
            if not question_id or question_id in records:
                raise ValueError(f"Missing or duplicate annotation id: {question_id}")
            records[question_id] = dict(row)
    return records


def _validate_annotation(
    graph: Graph,
    question: dict[str, Any],
    annotation: dict[str, str],
) -> tuple[list[str], dict[str, Any] | None]:
    """Validate one adjudication row and construct its frozen record.

    Args:
        graph: Immutable graph used for evidence membership checks.
        question: Preserved external-author question record.
        annotation: Completed gold-adjudication CSV row.

    Returns:
        Validation issue messages and the normalized benchmark record when the
        row can be parsed.
    """
    issues: list[str] = []
    if annotation["question_text"].strip() != str(question["question"]):
        issues.append("immutable_question_text_changed")
    if annotation["language"].strip() != str(question.get("language", "en")):
        issues.append("immutable_language_changed")
    status = annotation["status"].strip().lower()
    if status == "pending" or not status:
        issues.append("pending_status")
    elif status not in ALLOWED_STATUSES:
        issues.append(f"invalid_status:{status}")
    category = _slug(annotation["discovered_question_family"])
    difficulty = annotation["difficulty"].strip().lower()
    food_mentions, mention_error = _parse_list(annotation["food_mentions"])
    food_iris, food_error = _parse_list(annotation["food_iris"])
    answer_entity_iris, answer_error = _parse_list(annotation["answer_entity_iris"])
    evidence_triples, evidence_error = _parse_list(annotation["evidence_triples"])
    source_iris, source_error = _parse_list(annotation["source_iris"])
    for field, error in (
        ("food_mentions", mention_error),
        ("food_iris", food_error),
        ("answer_entity_iris", answer_error),
        ("evidence_triples", evidence_error),
        ("source_iris", source_error),
    ):
        if error:
            issues.append(f"invalid_json_list:{field}")
    note = annotation["adjudicator_note"].strip()
    canonical_raw = annotation["canonical_answer"].strip()
    canonical = _parse_answer(canonical_raw)
    if status != "excluded" and not category:
        issues.append("missing_question_family")
    if status != "excluded" and difficulty not in ALLOWED_DIFFICULTIES:
        issues.append(f"invalid_difficulty:{difficulty}")
    if status in ANSWERABLE_STATUSES:
        if not canonical_raw:
            issues.append("missing_canonical_answer")
        if not evidence_triples:
            issues.append("missing_evidence_triples")
        if not source_iris:
            issues.append("missing_source_iris")
        issues.extend(_validate_evidence(graph, evidence_triples, source_iris))
        if status == "partially_answerable" and not note:
            issues.append("partial_answer_requires_note")
    elif status in ABSTENTION_STATUSES:
        if canonical_raw or evidence_triples:
            issues.append("abstention_must_not_define_gold_answer")
        if not note:
            issues.append("abstention_requires_note")
    elif status == "excluded" and not note:
        issues.append("exclusion_requires_note")

    for field, iris in (
        ("food_iris", food_iris),
        ("answer_entity_iris", answer_entity_iris),
        ("source_iris", source_iris),
    ):
        for iri in iris:
            if not _iri_occurs(graph, iri):
                issues.append(f"unknown_graph_iri:{field}:{iri}")
    record = {
        "id": question["id"],
        "question": question["question"],
        "language": question.get("language", "en"),
        "origin": "independent-human-authored",
        "author_code": question["author_code"],
        "status": status,
        "expected_behavior": (
            "answer"
            if status == "answerable"
            else "partial_answer"
            if status == "partially_answerable"
            else "clarify"
            if status == "ambiguous"
            else "abstain"
            if status == "unsupported"
            else "exclude"
        ),
        "category": category,
        "difficulty": difficulty,
        "answer": {
            "canonical": canonical,
            "unit": annotation["answer_unit"].strip() or None,
            "entity_iris": answer_entity_iris,
        },
        "food_mentions": food_mentions,
        "food_iris": food_iris,
        "supporting_triples": evidence_triples,
        "source_iris": source_iris,
        "adjudicator_note": note,
    }
    return issues, record


def _parse_list(value: str) -> tuple[list[str], bool]:
    """Parse a JSON-array CSV cell containing strings.

    Args:
        value: Raw annotation cell; blank represents an empty list.

    Returns:
        Parsed string values and whether parsing or type validation failed.
    """
    if not value.strip():
        return [], False
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return [], True
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        return [], True
    return list(dict.fromkeys(item.strip() for item in parsed if item.strip())), False


def _parse_answer(value: str) -> Any:
    """Parse structured canonical answers while accepting plain text.

    Args:
        value: Raw canonical-answer cell.

    Returns:
        JSON scalar/list when valid JSON, otherwise the original text, or
        ``None`` for an empty cell.
    """
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _validate_evidence(
    graph: Graph,
    lines: Sequence[str],
    source_iris: Sequence[str],
) -> list[str]:
    """Verify RDF evidence and provenance membership in the frozen graph.

    Args:
        graph: Immutable TSOTSAGraph release.
        lines: N-Triples statements entered by the adjudicator.
        source_iris: Provenance IRIs expected to occur in the evidence.

    Returns:
        Evidence parsing, membership, or provenance issue messages.
    """
    evidence = Graph()
    try:
        evidence.parse(data="\n".join(lines), format="nt")
    except Exception as error:
        return [f"invalid_evidence:{error}"]
    missing = [triple for triple in evidence if triple not in graph]
    issues = [f"missing_evidence_triples:{len(missing)}"] if missing else []
    evidence_iris = {
        str(term)
        for triple in evidence
        for term in (triple[0], triple[2])
        if isinstance(term, URIRef)
    }
    absent_sources = sorted(set(source_iris) - evidence_iris)
    if absent_sources:
        issues.append(f"sources_absent_from_evidence:{absent_sources}")
    return issues


def _iri_occurs(graph: Graph, iri: str) -> bool:
    """Check whether an IRI occurs as a subject, predicate, or object.

    Args:
        graph: Immutable RDF graph.
        iri: Candidate graph identifier.

    Returns:
        Whether the identifier occurs in at least one graph position.
    """
    term = URIRef(iri)
    return any(graph.triples((term, None, None))) or any(
        graph.triples((None, None, term))
    ) or any(graph.triples((None, term, None)))


def _assign_splits(
    records: Sequence[dict[str, Any]],
    development_ratio: float,
    seed: int,
) -> dict[str, str]:
    """Assign leakage-safe deterministic splits using shared food identities.

    Questions connected by a food IRI or normalized food mention form one
    component and therefore cannot cross development and test.

    Args:
        records: Validated non-excluded benchmark records.
        development_ratio: Desired development fraction.
        seed: Seed used to rank connected components reproducibly.

    Returns:
        Mapping from question identifier to ``development`` or ``test``.
    """
    if len(records) < 2:
        raise ValueError("At least two retained questions are required for splitting.")
    parent = {str(record["id"]): str(record["id"]) for record in records}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    owners: dict[str, str] = {}
    for record in records:
        question_id = str(record["id"])
        keys = [f"iri:{iri}" for iri in record["food_iris"]]
        keys.extend(f"mention:{_slug(name)}" for name in record["food_mentions"])
        for key in set(keys):
            if key in owners:
                union(question_id, owners[key])
            else:
                owners[key] = question_id
    groups: dict[str, list[str]] = defaultdict(list)
    for question_id in parent:
        groups[find(question_id)].append(question_id)
    ordered = sorted(
        groups.values(),
        key=lambda group: hashlib.sha256(
            f"{seed}|{'|'.join(sorted(group))}".encode()
        ).hexdigest(),
    )
    target = max(1, min(len(records) - 1, round(len(records) * development_ratio)))
    selected: list[list[str]] = []
    count = 0
    for group in ordered:
        if count >= target:
            break
        without = abs(target - count)
        with_group = abs(target - (count + len(group)))
        if with_group <= without or not selected:
            selected.append(group)
            count += len(group)
    development_ids = {question_id for group in selected for question_id in group}
    if not development_ids or len(development_ids) == len(records):
        raise ValueError("Could not create two non-empty leakage-safe partitions.")
    return {
        str(record["id"]): (
            "development" if record["id"] in development_ids else "test"
        )
        for record in records
    }


def _slug(value: str) -> str:
    """Normalize a free-text category or mention to a stable lowercase slug.

    Args:
        value: Human-entered category or food mention.

    Returns:
        Lowercase underscore-separated identifier.
    """
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", value.casefold())).strip("_")


def _write_jsonl(records: Sequence[dict[str, Any]], path: Path) -> None:
    """Write deterministic JSON Lines records.

    Args:
        records: Benchmark records in preserved question order.
        path: Output JSONL path.
    """
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            stream.write("\n")


def _write_excluded(records: Sequence[dict[str, Any]], path: Path) -> None:
    """Write excluded questions to a transparent audit CSV.

    Args:
        records: Valid excluded records with mandatory reasons.
        path: Exclusion audit destination.
    """
    fields = ("question_id", "question", "author_code", "adjudicator_note")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "question_id": record["id"],
                    "question": record["question"],
                    "author_code": record["author_code"],
                    "adjudicator_note": record["adjudicator_note"],
                }
            )


def _file_metadata(path: Path) -> dict[str, Any]:
    """Return filename, byte size, and checksum for one artifact.

    Args:
        path: Input or generated artifact.

    Returns:
        JSON-compatible immutable file identity.
    """
    return {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
