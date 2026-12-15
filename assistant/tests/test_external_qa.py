"""Tests for answerability-aware independently authored QA evaluation."""

from __future__ import annotations

from pathlib import Path

from assistant.baselines.external_qa import (
    _has_competing_food_variants,
    _mark_semantic_ambiguity,
    evaluate_external_qa,
)
from assistant.baselines.kg_query import KGQueryPrediction
from assistant.models.schemas import ExternalBenchmarkQuestion, QuestionCategory


class FakeClient:
    """Return deterministic responses keyed by the natural question."""

    def complete(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
        """Produce one answer and one graph-relative abstention."""
        if "unsupported dish" in user_prompt.casefold():
            return {
                "answer": None,
                "unit": None,
                "decision": "abstain",
                "reason": "No grounded assertion.",
            }
        if "bobolo" in user_prompt.casefold():
            return {
                "answer": "Cassava tubers",
                "unit": None,
                "decision": "answer",
                "reason": None,
            }
        raise AssertionError(f"Unexpected prompt: {user_prompt}")


def _question(
    question_id: str,
    question: str,
    status: str,
    expected_behavior: str,
    canonical: object,
) -> ExternalBenchmarkQuestion:
    """Build one compact valid external benchmark record."""
    return ExternalBenchmarkQuestion.model_validate(
        {
            "id": question_id,
            "question": question,
            "category": "ingredient_composition",
            "difficulty": "simple",
            "origin": "independent-human-authored",
            "split": "development",
            "status": status,
            "expected_behavior": expected_behavior,
            "answer": {"canonical": canonical, "unit": None, "entity_iris": []},
            "supporting_triples": [],
            "source_iris": [],
            "food_iris": [],
            "food_mentions": [],
            "author_code": "author-a",
            "language": "en",
            "adjudicator_note": "",
        }
    )


def test_grounded_external_evaluation_scores_answers_and_abstention(
    tmp_path: Path,
) -> None:
    """Score supported answers and graph-relative abstention separately."""
    questions = [
        _question(
            "external.1111111111111111",
            "What is bobolo made from?",
            "answerable",
            "answer",
            "Cassava tubers",
        ),
        _question(
            "external.2222222222222222",
            "Where is an unsupported dish from?",
            "unsupported",
            "abstain",
            None,
        ),
    ]
    summary = evaluate_external_qa(
        condition="semantic-rag",
        questions=questions,
        output_file=tmp_path / "predictions.jsonl",
        summary_file=tmp_path / "summary.json",
        client=FakeClient(),
        retriever=FakeRetriever(),
    )
    assert summary["overall"]["behavior_accuracy"] == 1.0
    assert summary["overall"]["supported_answer_exact_accuracy"] == 1.0
    assert summary["overall"]["grounded_abstention_accuracy"] == 1.0


def test_closed_book_does_not_score_graph_unsupported_behavior(
    tmp_path: Path,
) -> None:
    """Avoid treating missing graph evidence as closed-book factual gold."""
    question = _question(
        "external.3333333333333333",
        "Where is an unsupported dish from?",
        "unsupported",
        "abstain",
        None,
    )
    summary = evaluate_external_qa(
        condition="llm-only",
        questions=[question],
        output_file=tmp_path / "predictions.jsonl",
        summary_file=tmp_path / "summary.json",
        client=FakeClient(),
    )
    assert summary["overall"]["behavior_scorable_count"] == 0
    assert summary["overall"]["behavior_accuracy"] is None
    assert summary["overall"]["grounded_abstention_accuracy"] is None


class FakeHit:
    """Minimal semantic hit serialized by the external evaluator."""

    point_id = "point-1"
    score = 1.0
    payload = {"food_iri": "urn:food:bobolo", "text": "Cassava tubers"}

    def as_dict(self) -> dict[str, object]:
        """Return the retrieval trace."""
        return {"point_id": self.point_id, "score": self.score, **self.payload}


class FakeRetriever:
    """Return one deterministic semantic record."""

    def search(self, question: str, top_k: int, section_type: str | None = None):
        """Return a bounded fake hit list."""
        return [FakeHit()][:top_k]


class VariantHit:
    """Semantic record for one preparation-specific food variant."""

    def __init__(self, iri: str, label: str) -> None:
        """Store the food identifier and readable aliases."""
        self.point_id = iri
        self.score = 0.8
        self.payload = {"food_iri": iri, "label": label, "aliases": [label]}


def test_semantic_variant_detection_requires_competing_unspecified_foods() -> None:
    """Request clarification for generic food names but not exact variants."""
    hits = [
        VariantHit("urn:food:maize", "Maize ugali stiff porridge"),
        VariantHit("urn:food:rice", "Rice ugali stiff porridge"),
    ]

    assert _has_competing_food_variants("What is ugali made from?", hits)
    assert not _has_competing_food_variants(
        "What is maize ugali stiff porridge made from?",
        hits,
    )


def test_comparison_variant_detection_checks_each_preparation() -> None:
    """Distinguish two resolved preparations from one missing preparation."""
    complete = [
        VariantHit("urn:food:fried-yam", "Yam, fried"),
        VariantHit("urn:food:boiled-yam", "Yam, boiled"),
    ]
    incomplete = [
        VariantHit("urn:food:raw-groundnut", "Groundnut, dried, raw"),
        VariantHit("urn:food:boiled-cowpea", "Cowpea, boiled"),
        VariantHit("urn:food:cowpea-two", "Cowpea, brown, boiled"),
    ]

    assert not _has_competing_food_variants(
        "How does fried yam compare with boiled yam?",
        complete,
    )
    assert _has_competing_food_variants(
        "Which has higher energy: roasted groundnuts or boiled cowpeas?",
        incomplete,
    )


def test_hybrid_marks_unresolved_competing_variants_as_ambiguous() -> None:
    """Expose semantic entity ambiguity to the hybrid decision layer."""
    prediction = KGQueryPrediction(
        question="What is ugali made from?",
        category=QuestionCategory.INGREDIENT_RELATION,
        answer=None,
        unit=None,
        resolved_food_iris=[],
        generated_sparql=None,
        evidence=[],
        source_iris=[],
        abstained=True,
        abstention_reason="no_graph_answer",
    )
    marked = _mark_semantic_ambiguity(
        prediction.question,
        [
            VariantHit("urn:food:maize", "Maize ugali stiff porridge"),
            VariantHit("urn:food:rice", "Rice ugali stiff porridge"),
        ],
        prediction,
    )

    assert marked.abstention_reason == "ambiguous_food_variant"


def test_hybrid_keeps_missing_fact_for_specific_dish_as_abstention() -> None:
    """Do not confuse absent assertions with entity ambiguity."""
    prediction = KGQueryPrediction(
        question="What is the main ingredient in poulet moambe?",
        category=QuestionCategory.INGREDIENT_RELATION,
        answer=None,
        unit=None,
        resolved_food_iris=[],
        generated_sparql=None,
        evidence=[],
        source_iris=[],
        abstained=True,
        abstention_reason="food_entity_not_resolved",
    )
    marked = _mark_semantic_ambiguity(
        prediction.question,
        [
            VariantHit("urn:food:moambe-one", "Poulet moambe source one"),
            VariantHit("urn:food:moambe-two", "Poulet moambe source two"),
        ],
        prediction,
    )

    assert marked.abstention_reason == "food_entity_not_resolved"


def test_hybrid_does_not_relabel_specific_dish_missing_fact() -> None:
    """Keep an unsupported named-dish ingredient request as an abstention."""
    prediction = KGQueryPrediction(
        question="Which ingredients are used to prepare Kwacoco, a cocoyam dish?",
        category=QuestionCategory.INGREDIENT_RELATION,
        answer=None,
        unit=None,
        resolved_food_iris=["urn:food:cocoyam"],
        generated_sparql=None,
        evidence=[],
        source_iris=[],
        abstained=True,
        abstention_reason="no_graph_answer",
    )
    marked = _mark_semantic_ambiguity(
        prediction.question,
        [
            VariantHit("urn:food:cocoyam", "Cocoyam boiled"),
            VariantHit("urn:food:cocoyam-two", "Cocoyam raw"),
        ],
        prediction,
    )

    assert marked.abstention_reason == "no_graph_answer"
