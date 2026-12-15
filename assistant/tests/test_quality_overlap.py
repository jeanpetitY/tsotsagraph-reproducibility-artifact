"""Tests for QA overlap with known factual graph errors."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from assistant.benchmark.quality_overlap import audit_factual_error_overlap


def test_overlap_uses_adjudication_and_detects_direct_evidence(tmp_path: Path) -> None:
    """Apply final decisions and distinguish direct from food-only overlap."""
    audit = tmp_path / "audit.csv"
    with audit.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "sample_id",
                "observation_iri",
                "food_iri",
                "overall_decision",
            ),
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "sample_id": "a",
                    "observation_iri": "urn:observation:a",
                    "food_iri": "urn:food:a",
                    "overall_decision": "incorrect",
                },
                {
                    "sample_id": "b",
                    "observation_iri": "urn:observation:b",
                    "food_iri": "urn:food:b",
                    "overall_decision": "correct",
                },
            ]
        )
    adjudications = tmp_path / "adjudications.csv"
    with adjudications.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("sample_id", "adjudicated_decision")
        )
        writer.writeheader()
        writer.writerow({"sample_id": "b", "adjudicated_decision": "incorrect"})
    benchmark = tmp_path / "benchmark.jsonl"
    benchmark.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in (
                {
                    "id": "q1",
                    "question": "Direct?",
                    "food_iris": ["urn:food:a"],
                    "supporting_triples": ["<urn:observation:a> <urn:p> 1 ."],
                },
                {
                    "id": "q2",
                    "question": "Same food, different fact?",
                    "food_iris": ["urn:food:b"],
                    "supporting_triples": [],
                },
            )
        ),
        encoding="utf-8",
    )

    report = audit_factual_error_overlap(
        audit, adjudications, (benchmark,), tmp_path / "report.json"
    )

    assert report["incorrect_observation_count"] == 2
    assert report["direct_error_overlap_count"] == 1
    assert report["food_only_overlap_count"] == 1
    assert report["qa_gold_contaminated"] is True
