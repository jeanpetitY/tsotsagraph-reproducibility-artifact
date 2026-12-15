"""Tests for gold-isolated semantic retrieval evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from assistant.models.schemas import BenchmarkQuestion, GoldAnswer, QuestionCategory
from assistant.retrieval.evaluation import evaluate_semantic_retrieval
from assistant.retrieval.qdrant import SemanticHit
from main import build_parser


class FakeRetriever:
    """Return a fixed ranking while recording the system-visible inputs."""

    def __init__(self, hits: list[SemanticHit]) -> None:
        """Store deterministic hits for one evaluation question."""
        self.hits = hits
        self.calls: list[tuple[str, int, str | None]] = []

    def search(
        self,
        question: str,
        top_k: int,
        section_type: str | None = None,
    ) -> list[SemanticHit]:
        """Record natural question inputs and return the requested prefix."""
        self.calls.append((question, top_k, section_type))
        return self.hits[:top_k]


def _question() -> BenchmarkQuestion:
    """Create one composition question with two gold component IRIs."""
    return BenchmarkQuestion(
        id="food_composition.example",
        question="Which nutritional components are reported for Eru fufu?",
        category=QuestionCategory.FOOD_COMPOSITION,
        difficulty="simple",
        origin="graph-derived",
        split="development",
        answer=GoldAnswer(
            canonical=["iron", "zinc"],
            entity_iris=["urn:component:iron", "urn:component:zinc"],
        ),
        sparql="SELECT ?component WHERE { ?food ?p ?component }",
        supporting_triples=["<urn:food:eru> <urn:p> <urn:component:iron> ."],
        source_iris=["urn:source:paper"],
        food_iris=["urn:food:eru"],
    )


def test_semantic_retrieval_defaults_query_embeddings_to_cpu() -> None:
    """Keep retrieval embeddings off the GPU reserved for the served LLM."""
    args = build_parser().parse_args(["semantic-retrieval-evaluate"])

    assert args.embedding_device == "cpu"


def test_semantic_evaluation_scores_food_and_evidence_separately(
    tmp_path: Path,
) -> None:
    """Measure partial evidence recall without leaking gold into retrieval."""
    retriever = FakeRetriever(
        [
            SemanticHit(
                point_id="1",
                score=0.9,
                payload={
                    "food_iri": "urn:food:eru",
                    "section_type": "nutrition",
                    "component_iris": ["urn:component:iron"],
                },
            ),
            SemanticHit(
                point_id="2",
                score=0.8,
                payload={
                    "food_iri": "urn:food:other",
                    "section_type": "nutrition",
                    "component_iris": ["urn:component:other"],
                },
            ),
            SemanticHit(
                point_id="3",
                score=0.7,
                payload={
                    "food_iri": "urn:food:eru",
                    "section_type": "nutrition",
                    "component_iris": ["urn:component:zinc"],
                },
            ),
        ]
    )
    predictions = tmp_path / "predictions.jsonl"
    summary_file = tmp_path / "summary.json"

    summary = evaluate_semantic_retrieval(
        retriever=retriever,
        questions=[_question()],
        output_file=predictions,
        summary_file=summary_file,
        top_ks=(1, 3),
    )

    assert retriever.calls == [
        ("Which nutritional components are reported for Eru fufu?", 3, None)
    ]
    assert summary["overall"]["1"]["food_recall"] == 1.0
    assert summary["overall"]["1"]["evidence_recall"] == 0.5
    assert summary["overall"]["3"]["evidence_recall"] == 1.0
    prediction = json.loads(predictions.read_text(encoding="utf-8"))
    assert prediction["gold_exposed_to_retriever"] is False
