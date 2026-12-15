"""Tests for the closed-book LLM evaluation condition."""

from __future__ import annotations

from pathlib import Path

from assistant.baselines.llm_only import evaluate_llm_only
from assistant.models.schemas import BenchmarkQuestion, GoldAnswer, QuestionCategory


class FakeClosedBookClient:
    """Return one structured answer after checking prompt isolation."""

    def complete(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
        """Answer without receiving graph evidence or benchmark metadata."""
        assert user_prompt == "How much iron is reported for Eru fufu?"
        assert "SECRET GOLD QUERY" not in user_prompt
        assert "urn:food:eru" not in user_prompt
        assert "internal knowledge" in system_prompt
        return {
            "answer": ["2"],
            "unit": "mg",
            "food_iris": [],
            "answer_entity_iris": [],
            "evidence_point_ids": [],
            "abstained": False,
            "abstention_reason": None,
        }


def test_llm_only_receives_natural_question_only(tmp_path: Path) -> None:
    """Score closed-book output while keeping gold fields hidden."""
    question = BenchmarkQuestion(
        id="nutrient_lookup.example",
        question="How much iron is reported for Eru fufu?",
        category=QuestionCategory.NUTRIENT_LOOKUP,
        difficulty="simple",
        origin="graph-derived",
        split="development",
        answer=GoldAnswer(canonical=2, unit="mg", entity_iris=[]),
        sparql="SECRET GOLD QUERY",
        supporting_triples=["<urn:food:eru> <urn:has> <urn:component:iron> ."],
        source_iris=["urn:source:paper"],
        food_iris=["urn:food:eru"],
    )

    summary = evaluate_llm_only(
        client=FakeClosedBookClient(),
        questions=[question],
        output_file=tmp_path / "predictions.jsonl",
        summary_file=tmp_path / "summary.json",
    )

    assert summary["overall"]["answer_accuracy"] == 1.0
    assert summary["overall"]["citation_coverage"] == 0.0
    assert summary["overall"]["retrieval_provenance_completeness"] == 0.0
