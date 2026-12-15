"""Tests for the hybrid semantic retrieval and graph-query condition."""

from __future__ import annotations

import json
from pathlib import Path

from assistant.baselines.hybrid_kag import _kag_prompt, evaluate_hybrid_kag
from assistant.baselines.kg_query import KGQueryPrediction
from assistant.models.schemas import BenchmarkQuestion, GoldAnswer, QuestionCategory
from assistant.retrieval.qdrant import SemanticHit


class FakeRetriever:
    """Return one ranked food candidate from the natural question."""

    def search(
        self,
        question: str,
        top_k: int,
        section_type: str | None = None,
    ) -> list[SemanticHit]:
        """Return one food candidate without benchmark metadata."""
        return [
            SemanticHit(
                point_id="semantic-1",
                score=0.9,
                payload={"food_iri": "urn:food:eru"},
            )
        ]


class FakeGraphBaseline:
    """Produce one complete structured graph result."""

    def predict_with_candidates(
        self,
        question: str,
        candidate_food_iris: list[str],
    ) -> KGQueryPrediction:
        """Return the graph answer after checking the semantic candidate."""
        assert candidate_food_iris == ["urn:food:eru"]
        return KGQueryPrediction(
            question=question,
            category=QuestionCategory.NUTRIENT_LOOKUP,
            answer="2",
            unit="mg",
            resolved_food_iris=["urn:food:eru"],
            generated_sparql="SELECT ?value WHERE { <urn:food:eru> ?p ?value }",
            evidence=["<urn:quantity:zinc> <urn:value> \"2\" ."],
            source_iris=["urn:source:paper"],
            abstained=False,
            answer_entity_iris=[],
        )

    def predict(self, question: str) -> KGQueryPrediction:
        """Return the same graph result without semantic candidates."""
        return self.predict_with_candidates(question, ["urn:food:eru"])


class FakeClient:
    """Copy the structured graph answer into the fixed response schema."""

    def complete(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
        """Return a cited numeric answer without consulting gold data."""
        assert "urn:component:zinc" not in user_prompt
        return {
            "answer": ["2"],
            "unit": "mg",
            "food_iris": ["urn:food:eru"],
            "answer_entity_iris": [],
            "evidence_point_ids": ["kg-1"],
            "abstained": False,
            "abstention_reason": None,
        }


class FailingClient:
    """Fail if a checkpointed KAG response is generated again."""

    def complete(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
        """Signal that checkpoint resumption failed to skip generation."""
        raise AssertionError("Checkpointed response should have been reused.")


def test_hybrid_kag_reports_graph_and_final_accuracy(tmp_path: Path) -> None:
    """Score the graph stage separately from the final LLM rendering."""
    question = BenchmarkQuestion(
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
        sparql="SECRET GOLD QUERY",
        supporting_triples=["<urn:food:eru> <urn:has> <urn:component:zinc> ."],
        source_iris=["urn:source:paper"],
        food_iris=["urn:food:eru"],
    )

    summary = evaluate_hybrid_kag(
        retriever=FakeRetriever(),
        graph_baseline=FakeGraphBaseline(),  # type: ignore[arg-type]
        client=FakeClient(),
        questions=[question],
        output_file=tmp_path / "predictions.jsonl",
        summary_file=tmp_path / "summary.json",
    )

    assert summary["overall"]["kg_stage_accuracy"] == 1.0
    assert summary["overall"]["answer_accuracy"] == 1.0
    assert summary["overall"]["citation_validity"] == 1.0
    assert summary["protocol"]["max_graph_evidence"] == 12


def test_no_semantic_ablation_does_not_require_retriever(tmp_path: Path) -> None:
    """Run lexical graph querying without initializing semantic retrieval."""
    question = BenchmarkQuestion(
        id="nutrient_lookup.ablation",
        question="How much zinc is reported for Eru fufu?",
        category=QuestionCategory.NUTRIENT_LOOKUP,
        difficulty="simple",
        origin="graph-derived",
        split="development",
        answer=GoldAnswer(canonical=2, unit="mg", entity_iris=[]),
        sparql="SECRET GOLD QUERY",
        supporting_triples=["<urn:food:eru> <urn:has> <urn:component:zinc> ."],
        source_iris=["urn:source:paper"],
        food_iris=["urn:food:eru"],
    )

    summary = evaluate_hybrid_kag(
        retriever=None,
        graph_baseline=FakeGraphBaseline(),  # type: ignore[arg-type]
        client=FakeClient(),
        questions=[question],
        output_file=tmp_path / "predictions.jsonl",
        summary_file=tmp_path / "summary.json",
        ablation="no-semantic",
    )

    assert summary["protocol"]["semantic_retrieval_used"] is False
    assert summary["overall"]["answer_accuracy"] == 1.0


def test_hybrid_kag_resumes_from_generation_checkpoint(tmp_path: Path) -> None:
    """Reuse a completed KAG response and remove its checkpoint on success."""
    question = BenchmarkQuestion(
        id="nutrient_lookup.checkpoint",
        question="How much zinc is reported for Eru fufu?",
        category=QuestionCategory.NUTRIENT_LOOKUP,
        difficulty="simple",
        origin="graph-derived",
        split="test",
        answer=GoldAnswer(canonical=2, unit="mg", entity_iris=[]),
        sparql="SECRET GOLD QUERY",
        supporting_triples=["<urn:food:eru> <urn:has> <urn:component:zinc> ."],
        source_iris=["urn:source:paper"],
        food_iris=["urn:food:eru"],
    )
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

    summary = evaluate_hybrid_kag(
        retriever=FakeRetriever(),
        graph_baseline=FakeGraphBaseline(),  # type: ignore[arg-type]
        client=FailingClient(),
        questions=[question],
        output_file=predictions,
        summary_file=tmp_path / "summary.json",
    )

    assert summary["overall"]["answer_accuracy"] == 1.0
    assert not checkpoint.exists()


def test_kag_prompt_bounds_evidence_without_mutating_prediction() -> None:
    """Expose only the configured evidence prefix and retain the full trace."""
    prediction = KGQueryPrediction(
        question="Which components are reported?",
        category=QuestionCategory.FOOD_COMPOSITION,
        answer=[f"component-{index}" for index in range(20)],
        unit=None,
        resolved_food_iris=["urn:food:eru"],
        generated_sparql="SELECT ?component WHERE { ?food ?p ?component }",
        evidence=[f"<urn:s:{index}> <urn:p> <urn:o> ." for index in range(20)],
        source_iris=["urn:source:paper"],
        abstained=False,
        answer_entity_iris=[],
    )

    payload = json.loads(_kag_prompt("Question", prediction, 12))

    assert payload["graph_evidence_total"] == 20
    assert len(payload["graph_evidence"]) == 12
    assert len(prediction.evidence) == 20


def test_kag_prompt_can_hide_evidence_and_provenance() -> None:
    """Remove ablated context while preserving the graph-stage trace."""
    prediction = KGQueryPrediction(
        question="Where is Eru consumed?",
        category=QuestionCategory.GEOGRAPHIC_PROVENANCE,
        answer=["Cameroon"],
        unit=None,
        resolved_food_iris=["urn:food:eru"],
        generated_sparql="SELECT ?country WHERE { ?food ?p ?country }",
        evidence=["<urn:food:eru> <urn:country> <urn:cameroon> ."],
        source_iris=["urn:source:paper"],
        abstained=False,
        answer_entity_iris=[],
    )

    payload = json.loads(
        _kag_prompt(
            "Question",
            prediction,
            12,
            expose_evidence=False,
            expose_provenance=False,
        )
    )

    assert payload["graph_evidence"] == []
    assert payload["graph_evidence_total"] == 0
    assert payload["graph_result"]["source_iris"] == []
    assert prediction.evidence
    assert prediction.source_iris
