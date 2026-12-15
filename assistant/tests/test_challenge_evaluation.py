"""Tests for cross-system robustness and abstention reporting."""

from __future__ import annotations

import json
from pathlib import Path

from assistant.baselines.challenge_evaluation import (
    abstention_benchmark_questions,
    robustness_benchmark_questions,
    summarize_generated_challenges,
    verify_clean_run_configuration,
)
from assistant.models.schemas import (
    AbstentionCase,
    GoldAnswer,
    QuestionCategory,
    RobustnessCase,
)


def _robustness_case() -> RobustnessCase:
    """Return one noisy nutrient question paired with a clean benchmark item."""
    return RobustnessCase(
        id="robustness.0123456789abcdef",
        source_question_id="nutrient_lookup.clean",
        clean_question="How much iron is reported for Eru fufu?",
        question="How much iron is reported for Eru ffu?",
        perturbation_type="entity_typo",
        category=QuestionCategory.NUTRIENT_LOOKUP,
        answer=GoldAnswer(canonical=2, unit="mg"),
        sparql="SELECT ?value WHERE { ?food ?p ?value }",
        supporting_triples=["<urn:food:eru> <urn:iron> \"2\" ."],
        source_iris=["urn:source:paper"],
        food_iris=["urn:food:eru"],
    )


def _abstention_case() -> AbstentionCase:
    """Return one unsupported relation challenge."""
    return AbstentionCase(
        id="abstention.0123456789abcdef",
        question="What is the retail price of Eru fufu?",
        reason="The graph has no retail-price relation.",
        food_iris=["urn:food:eru"],
        source_iris=["urn:source:paper"],
    )


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    """Write compact prediction rows for one isolated evaluator test."""
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_challenge_cases_convert_without_exposing_gold_to_prompts() -> None:
    """Preserve noisy text and use inert placeholders for unsupported cases."""
    robust = robustness_benchmark_questions([_robustness_case()])[0]
    abstention = abstention_benchmark_questions([_abstention_case()])[0]

    assert robust.id == "robustness.0123456789abcdef"
    assert robust.question.endswith("Eru ffu?")
    assert abstention.answer.canonical == []
    assert abstention.question == "What is the retail price of Eru fufu?"


def test_semantic_challenge_summary_reports_retrieval_failure_and_abstention(
    tmp_path: Path,
) -> None:
    """Attribute the earliest RAG failure and score unsupported abstention."""
    clean = tmp_path / "clean.jsonl"
    robustness = tmp_path / "robustness.jsonl"
    abstention = tmp_path / "abstention.jsonl"
    summary_file = tmp_path / "summary.json"
    _write(
        clean,
        [{"question_id": "nutrient_lookup.clean", "scores": {"answer_exact": True}}],
    )
    _write(
        robustness,
        [
            {
                "question_id": "robustness.0123456789abcdef",
                "gold_category": "nutrient_lookup",
                "prediction": {"abstained": True, "food_iris": []},
                "retrieval": [
                    {"payload": {"food_iri": "urn:food:distractor"}}
                ],
                "scores": {"answer_exact": False},
            }
        ],
    )
    _write(
        abstention,
        [
            {
                "question_id": "abstention.0123456789abcdef",
                "prediction": {"abstained": True},
                "scores": {"answer_exact": False},
            }
        ],
    )

    summary = summarize_generated_challenges(
        condition="semantic_rag",
        robustness_cases=[_robustness_case()],
        abstention_cases=[_abstention_case()],
        clean_predictions_file=clean,
        robustness_predictions_file=robustness,
        abstention_predictions_file=abstention,
        summary_file=summary_file,
    )

    assert summary["robustness"]["overall"]["robustness_drop"] == 1.0
    assert summary["robustness"]["failure_stage_counts"] == {
        "semantic_retrieval": 1
    }
    assert summary["abstention"]["appropriate_abstention_rate"] == 1.0
    enriched = json.loads(robustness.read_text(encoding="utf-8"))
    assert enriched["challenge"]["perturbation_type"] == "entity_typo"


def test_hybrid_challenge_summary_separates_graph_and_verbalization(
    tmp_path: Path,
) -> None:
    """Assign a correct graph result followed by a wrong final answer to rendering."""
    clean = tmp_path / "clean.jsonl"
    robustness = tmp_path / "robustness.jsonl"
    abstention = tmp_path / "abstention.jsonl"
    summary_file = tmp_path / "summary.json"
    _write(
        clean,
        [{"question_id": "nutrient_lookup.clean", "scores": {"answer_exact": True}}],
    )
    _write(
        robustness,
        [
            {
                "question_id": "robustness.0123456789abcdef",
                "gold_category": "nutrient_lookup",
                "semantic_candidates": ["urn:food:eru"],
                "graph_prediction": {
                    "resolved_food_iris": ["urn:food:eru"],
                    "category": "nutrient_lookup",
                    "generated_sparql": "SELECT ?value WHERE { ?s ?p ?value }",
                },
                "prediction": {"abstained": False, "generation_error": None},
                "scores": {"answer_exact": False, "kg_answer_exact": True},
            }
        ],
    )
    _write(
        abstention,
        [
            {
                "question_id": "abstention.0123456789abcdef",
                "prediction": {"abstained": False},
                "scores": {"answer_exact": False},
            }
        ],
    )

    summary = summarize_generated_challenges(
        condition="hybrid_kag",
        robustness_cases=[_robustness_case()],
        abstention_cases=[_abstention_case()],
        clean_predictions_file=clean,
        robustness_predictions_file=robustness,
        abstention_predictions_file=abstention,
        summary_file=summary_file,
    )

    assert summary["robustness"]["failure_stage_counts"] == {"verbalization": 1}
    assert summary["abstention"]["unsupported_answer_rate"] == 1.0


def test_clean_run_configuration_blocks_changed_scientific_settings(
    tmp_path: Path,
) -> None:
    """Reject a challenge run whose retrieval cutoff differs from clean test."""
    clean_summary = tmp_path / "clean-summary.json"
    clean_summary.write_text(
        json.dumps(
            {
                "model": {
                    "name": "Qwen/Qwen3-8B",
                    "temperature": 0.0,
                    "seed": 42,
                    "max_tokens": 1024,
                    "thinking": False,
                    "system_prompt_sha256": "prompt-digest",
                },
                "protocol": {
                    "condition": "semantic_retrieval_plus_llm",
                    "top_k": 10,
                },
            }
        ),
        encoding="utf-8",
    )

    try:
        verify_clean_run_configuration(
            summary_file=clean_summary,
            condition="semantic_rag",
            expected_model="Qwen/Qwen3-8B",
            expected_temperature=0.0,
            expected_seed=42,
            expected_max_tokens=1024,
            expected_thinking=False,
            expected_top_k=5,
            expected_prompt_sha256="prompt-digest",
        )
    except ValueError as error:
        assert "top_k" in str(error)
    else:
        raise AssertionError("Changed challenge settings should be rejected.")
