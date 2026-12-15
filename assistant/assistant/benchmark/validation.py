"""Validation of grounded QA candidates against the frozen RDF release."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable

from rdflib import Graph, Literal, RDFS, URIRef

from assistant.benchmark.generator import clean_display_label
from assistant.benchmark.integrity import sha256_file
from assistant.models.schemas import BenchmarkQuestion, QuestionCategory


def read_benchmark_questions(input_file: Path) -> list[BenchmarkQuestion]:
    """Read and schema-validate benchmark questions from JSONL.

    Args:
        input_file: JSONL candidate or reviewed benchmark file.

    Returns:
        Pydantic-validated benchmark questions in file order.
    """
    questions: list[BenchmarkQuestion] = []
    with input_file.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                questions.append(BenchmarkQuestion.model_validate_json(line))
            except Exception as error:
                raise ValueError(
                    f"Invalid benchmark record at {input_file}:{line_number}: {error}"
                ) from error
    return questions


def _clean(value: object) -> str:
    """Normalize a query result for comparison with a display-label gold value."""
    return clean_display_label(str(value)).casefold()


def _decimal(value: object) -> Decimal | None:
    """Parse a finite decimal from a SPARQL result value."""
    try:
        parsed = Decimal(str(value))
    except InvalidOperation:
        return None
    return parsed if parsed.is_finite() else None


def _readable(graph: Graph, value: object) -> str:
    """Resolve an RDF term to a readable value for gold validation."""
    if isinstance(value, Literal):
        return str(value)
    if isinstance(value, URIRef):
        label = graph.value(value, RDFS.label)
        return str(label) if isinstance(label, Literal) else str(value)
    return str(value)


def _validate_query_answer(
    graph: Graph,
    question: BenchmarkQuestion,
) -> list[str]:
    """Execute one stored SPARQL query and compare its result with the gold answer."""
    try:
        results = list(graph.query(question.sparql))
    except Exception as error:
        return [f"sparql_error: {error}"]
    if not results:
        return ["sparql_empty_result"]

    if question.category == QuestionCategory.NUTRIENT_LOOKUP:
        expected = _decimal(question.answer.canonical)
        actual = _decimal(results[0].value)
        if expected is None or actual != expected:
            return [f"gold_value_mismatch: expected={expected}, actual={actual}"]
        actual_unit = _clean(_readable(graph, results[0].unit))
        if actual_unit != _clean(question.answer.unit or ""):
            return [
                f"gold_unit_mismatch: expected={question.answer.unit}, actual={actual_unit}"
            ]
        return []

    if question.category == QuestionCategory.NUTRIENT_COMPARISON:
        winner = str(results[0].food)
        if winner not in question.answer.entity_iris:
            return [
                "gold_winner_mismatch: "
                f"expected={question.answer.entity_iris}, actual={winner}"
            ]
        return []

    variable = "name" if question.category == QuestionCategory.FOOD_COMPOSITION else "answer"
    actual_values = {_clean(row.asdict()[variable]) for row in results}
    canonical = question.answer.canonical
    expected_values = {
        _clean(value)
        for value in (canonical if isinstance(canonical, list) else [canonical])
    }
    if actual_values != expected_values:
        return [
            "gold_set_mismatch: "
            f"expected={sorted(expected_values)}, actual={sorted(actual_values)}"
        ]
    return []


def _validate_evidence(graph: Graph, question: BenchmarkQuestion) -> list[str]:
    """Check that every supporting N-Triples assertion exists in the release."""
    evidence = Graph()
    try:
        evidence.parse(data="\n".join(question.supporting_triples), format="nt")
    except Exception as error:
        return [f"invalid_supporting_triples: {error}"]
    missing = [triple for triple in evidence if triple not in graph]
    if missing:
        return [f"missing_supporting_triples: {len(missing)}"]
    evidence_iris = {
        str(term)
        for triple in evidence
        for term in (triple[0], triple[2])
        if isinstance(term, URIRef)
    }
    absent_sources = [source for source in question.source_iris if source not in evidence_iris]
    return [f"sources_absent_from_evidence: {absent_sources}"] if absent_sources else []


def validate_benchmark_candidates(
    graph: Graph,
    questions: list[BenchmarkQuestion],
    input_file: Path,
    manifest_file: Path | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Validate schema, SPARQL gold, evidence, provenance, and split isolation.

    Args:
        graph: Parsed immutable TSOTSAGraph release.
        questions: Schema-validated benchmark records.
        input_file: Candidate file whose checksum is reported and verified.
        manifest_file: Optional generation manifest declaring the candidate hash.
        progress: Optional callback receiving completed and total question counts.

    Returns:
        Machine-readable validation report with all question-level issues.
    """
    issues: list[dict[str, str]] = []
    checksum = sha256_file(input_file)
    if manifest_file:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        expected_checksum = manifest.get(
            "benchmark_file_sha256", manifest.get("candidate_file_sha256")
        )
        if expected_checksum is None and isinstance(manifest.get("benchmark"), dict):
            expected_checksum = manifest["benchmark"].get("sha256")
        if checksum != expected_checksum:
            issues.append(
                {
                    "question_id": "[file]",
                    "issue": (
                        f"candidate_checksum_mismatch: expected={expected_checksum}, "
                        f"actual={checksum}"
                    ),
                }
            )

    id_counts = Counter(question.id for question in questions)
    for question_id, count in id_counts.items():
        if count > 1:
            issues.append(
                {"question_id": question_id, "issue": f"duplicate_id: count={count}"}
            )

    food_splits: dict[str, set[str]] = defaultdict(set)
    total = len(questions)
    for index, question in enumerate(questions, start=1):
        for food_iri in question.food_iris:
            food_splits[food_iri].add(question.split)
        for issue in _validate_query_answer(graph, question):
            issues.append({"question_id": question.id, "issue": issue})
        for issue in _validate_evidence(graph, question):
            issues.append({"question_id": question.id, "issue": issue})
        if progress and (index == 1 or index % 25 == 0 or index == total):
            progress(index, total)
    for food_iri, splits in food_splits.items():
        if len(splits) > 1:
            issues.append(
                {
                    "question_id": "[split]",
                    "issue": f"food_split_leakage: food={food_iri}, splits={sorted(splits)}",
                }
            )

    return {
        "input_file": input_file.name,
        "input_sha256": checksum,
        "question_count": len(questions),
        "category_counts": dict(Counter(item.category.value for item in questions)),
        "split_counts": dict(Counter(item.split for item in questions)),
        "unique_food_count": len(food_splits),
        "issue_count": len(issues),
        "valid": not issues,
        "issues": issues,
    }
