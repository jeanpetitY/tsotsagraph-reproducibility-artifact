"""Tests for graph-grounded validation of externally authored questions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from rdflib import Graph, PROV, URIRef

from assistant.benchmark.external_validation import validate_external_gold


FIELDS = (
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


def _write_questions(path: Path, rows: list[dict[str, str]]) -> None:
    """Write prepared-question JSONL fixtures.

    Args:
        path: Fixture destination.
        rows: Prepared external-question records.
    """
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_annotations(path: Path, rows: list[dict[str, str]]) -> None:
    """Write completed or pending external gold fixtures.

    Args:
        path: CSV fixture destination.
        rows: Annotation rows using the production schema.
    """
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _question(question_id: str, text: str, author: str = "author-a") -> dict[str, str]:
    """Create one preserved external-question record.

    Args:
        question_id: Stable prepared question identifier.
        text: Natural question text.
        author: Pseudonymous author code.

    Returns:
        Minimal prepared-question mapping.
    """
    return {
        "id": question_id,
        "question": text,
        "language": "en",
        "author_code": author,
    }


def _annotation(
    question: dict[str, str],
    status: str,
    food: URIRef,
    note: str = "",
) -> dict[str, str]:
    """Create one annotation row with shared identity and food metadata.

    Args:
        question: Prepared question record.
        status: Gold answerability decision.
        food: Graph food IRI used for leakage-safe grouping.
        note: Required adjudication explanation for non-answerable cases.

    Returns:
        Complete annotation row with empty answer evidence by default.
    """
    return {
        "question_id": question["id"],
        "question_text": question["question"],
        "language": "en",
        "status": status,
        "discovered_question_family": "nutrition",
        "difficulty": "simple",
        "canonical_answer": "",
        "answer_unit": "",
        "answer_entity_iris": "[]",
        "food_mentions": json.dumps([question["question"].split()[-1].rstrip("?")]),
        "food_iris": json.dumps([str(food)]),
        "evidence_triples": "[]",
        "source_iris": "[]",
        "adjudicator_note": note,
    }


def test_external_gold_validates_evidence_and_prevents_food_leakage(
    tmp_path: Path,
) -> None:
    """Freeze valid mixed-answerability questions without food split leakage."""
    graph = Graph()
    predicate = URIRef("urn:hasNutrient")
    food_a, food_b, food_c = (URIRef(f"urn:food:{name}") for name in "abc")
    answer_a, answer_c = URIRef("urn:nutrient:a"), URIRef("urn:nutrient:c")
    source_a, source_c = URIRef("urn:source:a"), URIRef("urn:source:c")
    for food, answer, source in (
        (food_a, answer_a, source_a),
        (food_c, answer_c, source_c),
    ):
        graph.add((food, predicate, answer))
        graph.add((food, PROV.wasDerivedFrom, source))
    graph.add((food_b, predicate, URIRef("urn:nutrient:b")))
    questions = [
        _question("external.a", "What nutrient is reported for eru?"),
        _question("external.b", "Can eru cure an infection?", "author-b"),
        _question("external.c", "Which form of keleng is intended?"),
        _question("external.d", "What nutrient is reported for cassava?"),
    ]
    questions_file = tmp_path / "questions.jsonl"
    annotations_file = tmp_path / "annotations.csv"
    _write_questions(questions_file, questions)
    rows = [
        _annotation(questions[0], "answerable", food_a),
        _annotation(questions[1], "unsupported", food_a, "No medical claim."),
        _annotation(questions[2], "ambiguous", food_b, "Food form is unclear."),
        _annotation(
            questions[3],
            "partially_answerable",
            food_c,
            "Only one component is represented.",
        ),
    ]
    for row, food, answer, source in (
        (rows[0], food_a, answer_a, source_a),
        (rows[3], food_c, answer_c, source_c),
    ):
        row["canonical_answer"] = str(answer)
        row["answer_entity_iris"] = json.dumps([str(answer)])
        row["source_iris"] = json.dumps([str(source)])
        row["evidence_triples"] = json.dumps(
            [
                f"<{food}> <{predicate}> <{answer}> .",
                f"<{food}> <{PROV.wasDerivedFrom}> <{source}> .",
            ]
        )
    _write_annotations(annotations_file, rows)

    report = validate_external_gold(
        graph=graph,
        questions_file=questions_file,
        annotations_file=annotations_file,
        output_dir=tmp_path / "output",
        release={"release_version": "v2.1.0", "sha256": "abc"},
        development_ratio=0.5,
        seed=42,
    )

    assert report["valid"] is True
    final_rows = [
        json.loads(line)
        for line in (tmp_path / "output/external-benchmark.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    by_id = {row["id"]: row for row in final_rows}
    assert by_id["external.a"]["split"] == by_id["external.b"]["split"]
    assert {row["expected_behavior"] for row in final_rows} == {
        "answer",
        "partial_answer",
        "abstain",
        "clarify",
    }


def test_external_gold_reports_pending_without_writing_final_benchmark(
    tmp_path: Path,
) -> None:
    """Keep incomplete adjudication auditable without freezing invalid gold."""
    graph = Graph()
    food = URIRef("urn:food:a")
    graph.add((food, URIRef("urn:p"), URIRef("urn:o")))
    question = _question("external.a", "What is reported for eru?")
    questions_file = tmp_path / "questions.jsonl"
    annotations_file = tmp_path / "annotations.csv"
    _write_questions(questions_file, [question])
    _write_annotations(annotations_file, [_annotation(question, "pending", food)])

    report = validate_external_gold(
        graph=graph,
        questions_file=questions_file,
        annotations_file=annotations_file,
        output_dir=tmp_path / "output",
        release={},
    )

    assert report["valid"] is False
    assert any(issue["issue"] == "pending_status" for issue in report["issues"])
    assert not (tmp_path / "output/external-benchmark.jsonl").exists()
