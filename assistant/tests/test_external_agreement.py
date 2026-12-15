"""Tests for blind external-QA answerability validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from assistant.benchmark.external_agreement import (
    evaluate_external_agreement,
    prepare_external_agreement_sample,
)


FIELDS = (
    "question_id",
    "question_text",
    "language",
    "status",
    "discovered_question_family",
)


def _write_reference(path: Path) -> None:
    """Write a compact reference containing every answerability stratum."""
    rows = [
        ("q1", "Question 1", "en", "answerable", "nutrient_lookup"),
        ("q2", "Question 2", "en", "partially_answerable", "ingredient_relation"),
        ("q3", "Question 3", "en", "unsupported", "food_group"),
        ("q4", "Question 4", "en", "unsupported", "food_group"),
        ("q5", "Question 5", "en", "ambiguous", "nutrient_comparison"),
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(rows)


def test_prepare_hides_gold_and_includes_all_supported(tmp_path: Path) -> None:
    """Keep every positive while hiding all reference decisions."""
    reference = tmp_path / "gold.csv"
    _write_reference(reference)
    split = tmp_path / "test.jsonl"
    split.write_text(
        "".join(json.dumps({"id": identifier}) + "\n" for identifier in ("q1", "q3", "q5")),
        encoding="utf-8",
    )
    summary = prepare_external_agreement_sample(
        reference,
        tmp_path / "audit",
        release={"version": "test"},
        questions_file=split,
        unsupported_count=1,
        ambiguous_count=1,
    )
    with (tmp_path / "audit" / "external-qa-answerability-blind.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))

    assert len(rows) == 3
    assert {row["question_id"] for row in rows} == {"q1", "q3", "q5"}
    assert all(row["annotator_status"] == "" for row in rows)
    assert "status" not in rows[0]
    assert summary["selection"]["all_positive_labels_included"] is True


def test_evaluate_reports_multiclass_and_binary_agreement(tmp_path: Path) -> None:
    """Measure exact statuses separately from supported-versus-other labels."""
    reference = tmp_path / "gold.csv"
    _write_reference(reference)
    completed = tmp_path / "completed.csv"
    with completed.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("question_id", "annotator_status"),
        )
        writer.writeheader()
        writer.writerows(
            [
                {"question_id": "q1", "annotator_status": "answerable"},
                {"question_id": "q2", "annotator_status": "answerable"},
                {"question_id": "q3", "annotator_status": "unsupported"},
                {"question_id": "q4", "annotator_status": "unsupported"},
                {"question_id": "q5", "annotator_status": "ambiguous"},
            ]
        )

    report = evaluate_external_agreement(
        reference,
        completed,
        tmp_path / "agreement.json",
        bootstrap_samples=100,
    )

    assert report["multiclass"]["observed_agreement"] == 0.8
    assert report["multiclass"]["gwet_ac1"] is not None
    assert report["multiclass"]["by_reference_status"]["answerable"]["count"] == 1
    assert report["supported_vs_other"]["observed_agreement"] == 1.0
    assert (tmp_path / "agreement.json").exists()


def test_evaluate_poststratifies_to_population_status_distribution(tmp_path: Path) -> None:
    """Post-stratification must restore the frozen test distribution."""
    reference = tmp_path / "gold.csv"
    _write_reference(reference)
    completed = tmp_path / "completed.csv"
    with completed.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("question_id", "annotator_status"))
        writer.writeheader()
        writer.writerows(
            [
                {"question_id": "q1", "annotator_status": "answerable"},
                {"question_id": "q2", "annotator_status": "unsupported"},
                {"question_id": "q3", "annotator_status": "unsupported"},
                {"question_id": "q4", "annotator_status": "unsupported"},
                {"question_id": "q5", "annotator_status": "ambiguous"},
            ]
        )
    population = tmp_path / "test.jsonl"
    population.write_text(
        "".join(
            json.dumps({"id": identifier}) + "\n"
            for identifier in ("q1", "q2", "q3", "q4", "q5")
        ),
        encoding="utf-8",
    )

    report = evaluate_external_agreement(
        reference,
        completed,
        tmp_path / "agreement.json",
        population_file=population,
        bootstrap_samples=100,
    )

    assert report["poststratified"]["multiclass_exact"]["observed_agreement"] == 0.8
    assert report["files"]["population"]["count"] == 5
