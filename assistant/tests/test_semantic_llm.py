"""Tests for gold-isolated semantic retrieval plus LLM evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from assistant.baselines.semantic_llm import (
    _aggregate_metrics,
    _generation_error_response,
    _numeric_answer,
    evaluate_semantic_llm,
    rescore_semantic_llm,
)
from main import build_parser
from assistant.models.schemas import BenchmarkQuestion, GoldAnswer, QuestionCategory
from assistant.retrieval.qdrant import SemanticHit


class FakeRetriever:
    """Expose fixed evidence while recording system-visible queries."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def search(
        self,
        question: str,
        top_k: int,
        section_type: str | None = None,
    ) -> list[SemanticHit]:
        """Return one nutrition record for the natural question."""
        self.calls.append(question)
        return [
            SemanticHit(
                point_id="point-1",
                score=0.95,
                payload={
                    "food_iri": "urn:food:eru",
                    "label": "Eru fufu",
                    "rdf_label": "eru_fufu01",
                    "aliases": ["Eru fufu", "eru_fufu01"],
                    "section_type": "nutrition",
                    "text": "Nutritional composition of Eru fufu: Zinc: 2 mg.",
                    "source_iris": ["urn:source:paper"],
                },
            )
        ]


class FakeClient:
    """Return a fixed structured answer and retain the received prompts."""

    def __init__(self) -> None:
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
        """Produce the expected grounded numeric answer."""
        self.prompts.append((system_prompt, user_prompt))
        return {
            "answer": ["2"],
            "unit": "mg",
            "food_iris": ["urn:food:eru"],
            "answer_entity_iris": ["urn:component:zinc"],
            "evidence_point_ids": ["point-1"],
            "abstained": False,
            "abstention_reason": None,
        }


class FailingClient:
    """Fail if a checkpointed prediction is generated again."""

    def complete(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
        """Signal that checkpoint resumption failed to skip generation."""
        raise AssertionError("Checkpointed response should have been reused.")


def _question() -> BenchmarkQuestion:
    """Build one numeric benchmark question for focused tests."""
    return BenchmarkQuestion(
        id="nutrient_lookup.example",
        question="How much zinc is reported for Eru fufu?",
        category=QuestionCategory.NUTRIENT_LOOKUP,
        difficulty="simple",
        origin="graph-derived",
        split="development",
        answer=GoldAnswer(
            canonical=2,
            unit="mg",
            entity_iris=["urn:component:zinc"],
        ),
        sparql="SECRET SPARQL",
        supporting_triples=["<urn:food:eru> <urn:has> <urn:component:zinc> ."],
        source_iris=["urn:source:paper"],
        food_iris=["urn:food:eru"],
    )


def test_semantic_llm_hides_gold_until_scoring(tmp_path: Path) -> None:
    """Ensure retrieval and generation never receive benchmark gold fields."""
    question = _question()
    retriever = FakeRetriever()
    client = FakeClient()
    predictions = tmp_path / "predictions.jsonl"
    summary_file = tmp_path / "summary.json"

    summary = evaluate_semantic_llm(
        retriever=retriever,
        client=client,
        questions=[question],
        output_file=predictions,
        summary_file=summary_file,
    )

    assert retriever.calls == [question.question]
    user_prompt = client.prompts[0][1]
    assert "SECRET SPARQL" not in user_prompt
    assert "urn:component:zinc" not in user_prompt
    assert summary["overall"]["answer_accuracy"] == 1.0
    assert summary["overall"]["citation_validity"] == 1.0
    assert summary["overall"]["retrieval_provenance_completeness"] == 1.0
    row = json.loads(predictions.read_text(encoding="utf-8"))
    assert row["gold_used_only_for_scoring"] is True


def test_semantic_llm_defaults_query_embeddings_to_cpu() -> None:
    """Keep the query encoder off the GPU reserved for the served LLM."""
    args = build_parser().parse_args(["semantic-llm-evaluate"])

    assert args.embedding_device == "cpu"


def test_invalid_generation_is_scored_as_explicit_abstention() -> None:
    """Keep one malformed model output from aborting an evaluation run."""
    raw = _generation_error_response(ValueError("unterminated JSON"))
    row = {
        "prediction": {
            "abstained": raw["abstained"],
            "abstention_reason": raw["abstention_reason"],
            "generation_error": raw["_generation_error"],
        },
        "scores": {
            "answer_exact": False,
            "answer_precision": 0.0,
            "answer_recall": 0.0,
            "answer_f1": 0.0,
            "citation_present": False,
            "citation_validity": 0.0,
            "retrieval_provenance_complete": False,
        },
    }

    summary = _aggregate_metrics([row])

    assert summary["answered_count"] == 0
    assert summary["generation_error_count"] == 1
    assert summary["abstention_reasons"] == {"generation_error": 1}


def test_semantic_llm_resumes_from_generation_checkpoint(tmp_path: Path) -> None:
    """Reuse completed responses and remove the checkpoint after success."""
    question = _question()
    predictions = tmp_path / "predictions.jsonl"
    checkpoint = tmp_path / "predictions.jsonl.partial"
    checkpoint.write_text(
        json.dumps(
            {
                "question_id": question.id,
                "question": question.question,
                "raw": FakeClient().complete("", ""),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = evaluate_semantic_llm(
        retriever=FakeRetriever(),
        client=FailingClient(),
        questions=[question],
        output_file=predictions,
        summary_file=tmp_path / "summary.json",
    )

    assert summary["overall"]["answer_accuracy"] == 1.0
    assert not checkpoint.exists()


def test_numeric_answer_accepts_redundant_matching_unit() -> None:
    """Accept a repeated unit but reject disagreement with the unit field."""
    value, unit = _numeric_answer(["1.8 mg"], "mg")
    wrong_value, wrong_unit = _numeric_answer(["1.8 g"], "mg")

    assert str(value) == "1.8"
    assert unit == "mg"
    assert wrong_value is None
    assert wrong_unit == "mg"


def test_rescore_reuses_frozen_predictions(tmp_path: Path) -> None:
    """Correct answer formatting without calling retrieval or generation again."""
    prediction_file = tmp_path / "input.jsonl"
    output_file = tmp_path / "rescored.jsonl"
    summary_file = tmp_path / "rescored.json"
    row = {
        "question_id": "nutrient_lookup.example",
        "question": "How much zinc is reported for Eru fufu?",
        "gold_category": "nutrient_lookup",
        "prediction": {
            "answer": ["2 mg"],
            "unit": "mg",
            "food_iris": ["urn:food:eru"],
            "answer_entity_iris": ["urn:component:zinc"],
            "evidence_point_ids": ["point-1"],
            "abstained": False,
            "abstention_reason": None,
        },
        "retrieval": [],
        "scores": {
            "answer_exact": False,
            "answer_precision": 0.0,
            "answer_recall": 0.0,
            "answer_f1": 0.0,
            "citation_present": True,
            "citation_validity": 1.0,
            "retrieval_provenance_complete": True,
        },
        "gold_used_only_for_scoring": True,
    }
    prediction_file.write_text(json.dumps(row) + "\n", encoding="utf-8")

    summary = rescore_semantic_llm(
        questions=[_question()],
        input_file=prediction_file,
        output_file=output_file,
        summary_file=summary_file,
    )

    assert summary["overall"]["answer_accuracy"] == 1.0
    assert json.loads(output_file.read_text())["prediction"] == row["prediction"]
