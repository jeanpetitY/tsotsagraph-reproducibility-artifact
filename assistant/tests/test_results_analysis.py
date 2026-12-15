"""Tests for paired final QA result analysis."""

from __future__ import annotations

import json
from pathlib import Path

from assistant.analysis.results import analyze_qa_results


def _row(index: int, correct: bool, abstained: bool = False) -> dict[str, object]:
    """Create one minimal aligned prediction row."""
    return {
        "question_id": f"q-{index}",
        "question": f"Question {index}",
        "gold_category": "nutrient_lookup",
        "prediction": {
            "answer": ["answer"] if not abstained else [],
            "abstained": abstained,
            "abstention_reason": "no_graph_answer" if abstained else None,
            "generation_error": None,
        },
        "scores": {
            "answer_exact": correct,
            "answer_f1": float(correct),
            "citation_present": correct,
            "citation_validity": float(correct),
            "retrieval_provenance_complete": correct,
        },
    }


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    """Write test prediction rows as JSONL."""
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_final_analysis_reports_paired_significance_and_errors(tmp_path: Path) -> None:
    """Compare aligned predictions and expose reference failures."""
    reference_file = tmp_path / "reference.jsonl"
    comparator_file = tmp_path / "comparator.jsonl"
    reference_rows = [_row(index, index < 9, abstained=index == 9) for index in range(10)]
    comparator_rows = [_row(index, False) for index in range(10)]
    _write_jsonl(reference_file, reference_rows)
    _write_jsonl(comparator_file, comparator_rows)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "reference_condition": "reference",
                "conditions": [
                    {
                        "id": "reference",
                        "label": "Reference",
                        "predictions": str(reference_file),
                    },
                    {
                        "id": "comparator",
                        "label": "Comparator",
                        "predictions": str(comparator_file),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    report = analyze_qa_results(
        config_file=config,
        output_dir=tmp_path / "analysis",
        bootstrap_samples=200,
        seed=42,
    )

    comparison = report["pairwise_comparisons"][0]
    assert comparison["reference_correct_comparator_wrong"] == 9
    assert comparison["reference_wrong_comparator_correct"] == 0
    assert comparison["significant_at_0_05"] is True
    assert report["reference_error_analysis"]["by_type"] == {"abstention": 1}
    assert (tmp_path / "analysis" / "qa-condition-results.csv").exists()
    assert (tmp_path / "analysis" / "qa-pairwise-tests.csv").exists()
    assert (tmp_path / "analysis" / "qa-results-table.md").exists()
