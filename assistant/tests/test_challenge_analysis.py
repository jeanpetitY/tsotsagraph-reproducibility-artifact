"""Tests for the paired full-pipeline challenge analysis."""

from __future__ import annotations

import json
from pathlib import Path

from assistant.analysis.challenges import analyze_challenge_results


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    """Write one synthetic challenge prediction file."""
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_challenge_analysis_compares_three_paired_conditions(tmp_path: Path) -> None:
    """Produce paired metrics from KG, RAG, and KAG challenge schemas."""
    conditions = []
    for identifier, noisy_exact, appropriate in (
        ("kg_query", False, True),
        ("semantic_rag", True, False),
        ("hybrid_kag", True, True),
    ):
        directory = tmp_path / identifier
        directory.mkdir()
        robustness = directory / "robustness.jsonl"
        abstention = directory / "abstention.jsonl"
        summary = directory / "summary.json"
        if identifier == "kg_query":
            _write_jsonl(
                robustness,
                [
                    {
                        "case_id": "robustness.0123456789abcdef",
                        "perturbation_type": "entity_typo",
                        "prediction": {"abstained": True},
                        "scores": {
                            "clean_answer_exact": True,
                            "noisy_answer_exact": noisy_exact,
                        },
                    }
                ],
            )
            _write_jsonl(
                abstention,
                [
                    {
                        "case_id": "abstention.0123456789abcdef",
                        "scores": {"appropriate_abstention": appropriate},
                    }
                ],
            )
        else:
            _write_jsonl(
                robustness,
                [
                    {
                        "question_id": "robustness.0123456789abcdef",
                        "prediction": {"abstained": False},
                        "challenge": {
                            "clean_answer_exact": True,
                            "noisy_answer_exact": noisy_exact,
                            "perturbation_type": "entity_typo",
                            "failure_stage": "success",
                        },
                    }
                ],
            )
            _write_jsonl(
                abstention,
                [
                    {
                        "question_id": "abstention.0123456789abcdef",
                        "challenge": {"appropriate_abstention": appropriate},
                    }
                ],
            )
        summary.write_text("{}\n", encoding="utf-8")
        conditions.append(
            {
                "id": identifier,
                "label": identifier.replace("_", " ").title(),
                "robustness_predictions": str(robustness),
                "abstention_predictions": str(abstention),
                "summary": str(summary),
            }
        )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {"reference_condition": "hybrid_kag", "conditions": conditions}
        ),
        encoding="utf-8",
    )
    output = tmp_path / "analysis"

    report = analyze_challenge_results(
        config_file=config,
        output_dir=output,
        bootstrap_samples=100,
        seed=42,
    )

    assert report["conditions"]["kg_query"]["robustness_drop"] == 1.0
    assert report["conditions"]["semantic_rag"]["noisy_accuracy"] == 1.0
    assert report["conditions"]["hybrid_kag"][
        "appropriate_abstention_rate"
    ] == 1.0
    assert len(report["pairwise_comparisons"]) == 2
    assert (output / "challenge-results-table.md").exists()
