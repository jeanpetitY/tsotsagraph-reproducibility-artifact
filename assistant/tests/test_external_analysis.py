"""Tests for independent external-QA paired statistical analysis."""

from __future__ import annotations

import json
from pathlib import Path

from assistant.analysis.external import analyze_external_qa_results


def _row(
    question_id: str,
    status: str,
    decision: str,
    correct: bool,
    grounded: bool,
) -> dict[str, object]:
    """Create one compact external prediction row."""
    supported = status in {"answerable", "partially_answerable"}
    ambiguous = status == "ambiguous"
    unsupported = status == "unsupported"
    return {
        "question_id": question_id,
        "question": f"Question {question_id}",
        "gold_status": status,
        "gold_category": "nutrient_composition",
        "prediction": {"answer": "x" if decision == "answer" else None},
        "scores": {
            "decision": decision,
            "behavior_scorable": grounded or not unsupported,
            "behavior_correct": correct,
            "answer_scorable": supported,
            "answer_exact": correct if supported else False,
            "answer_f1": float(correct) if supported else None,
            "correct_grounded_abstention": correct if unsupported and grounded else None,
            "correct_clarification": correct if ambiguous else None,
        },
    }


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    """Write prediction rows as JSON Lines."""
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_external_analysis_separates_answerability_metric_domains(
    tmp_path: Path,
) -> None:
    """Compare aligned systems without scoring graph absence as closed-book error."""
    reference_file = tmp_path / "reference.jsonl"
    comparator_file = tmp_path / "comparator.jsonl"
    reference = [
        _row("q1", "answerable", "answer", True, True),
        _row("q2", "unsupported", "abstain", True, True),
        _row("q3", "ambiguous", "clarify", True, True),
    ]
    comparator = [
        _row("q1", "answerable", "answer", False, False),
        _row("q2", "unsupported", "answer", False, False),
        _row("q3", "ambiguous", "abstain", False, False),
    ]
    _write(reference_file, reference)
    _write(comparator_file, comparator)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "reference_condition": "reference",
                "conditions": [
                    {
                        "id": "reference",
                        "label": "Reference",
                        "grounded": True,
                        "predictions": str(reference_file),
                    },
                    {
                        "id": "comparator",
                        "label": "Comparator",
                        "grounded": False,
                        "predictions": str(comparator_file),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    report = analyze_external_qa_results(
        config_file=config,
        output_dir=tmp_path / "analysis",
        bootstrap_samples=100,
        seed=42,
    )

    comparator_metrics = report["conditions"]["comparator"]
    assert comparator_metrics["behavior_accuracy"]["question_count"] == 2
    comparison = report["pairwise_comparisons"][0]
    assert comparison["metrics"]["grounded_abstention"] is None
    assert comparison["metrics"]["supported_exact"]["difference"] == 1.0
    assert (tmp_path / "analysis/external-qa-results.md").exists()
    markdown = (tmp_path / "analysis/external-qa-results.md").read_text(
        encoding="utf-8"
    )
    assert "2 non-unsupported questions" in markdown
    assert "all 3 questions" in markdown
    assert (tmp_path / "analysis/external-qa-reference-errors.csv").exists()


def test_external_analysis_adds_configured_always_abstain_control(
    tmp_path: Path,
) -> None:
    """Score the trivial control without requiring a prediction artifact."""
    predictions = tmp_path / "hybrid.jsonl"
    rows = [
        _row("q1", "answerable", "answer", True, True),
        _row("q2", "unsupported", "abstain", True, True),
        _row("q3", "ambiguous", "clarify", True, True),
    ]
    predictions.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "reference_condition": "hybrid",
                "conditions": [
                    {
                        "id": "always_abstain",
                        "label": "Always abstain",
                        "grounded": True,
                        "synthetic": "always-abstain",
                    },
                    {
                        "id": "hybrid",
                        "label": "Hybrid",
                        "grounded": True,
                        "predictions": str(predictions),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    report = analyze_external_qa_results(config, tmp_path / "analysis", 100, 42)

    control = report["conditions"]["always_abstain"]
    assert control["behavior_accuracy"]["value"] == 0.333333
    assert control["macro_status_behavior_accuracy"] == 0.333333
    assert control["supported_answer_coverage"]["value"] == 0.0
    assert control["grounded_abstention_accuracy"]["value"] == 1.0
    assert control["clarification_accuracy"]["value"] == 0.0
