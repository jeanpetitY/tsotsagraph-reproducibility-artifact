"""Intrinsic evaluation of semantic retrieval before LLM answer generation."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

from assistant.models.schemas import BenchmarkQuestion, QuestionCategory
from assistant.retrieval.qdrant import SemanticHit


EXPECTED_SECTION = {
    QuestionCategory.NUTRIENT_LOOKUP: "nutrition",
    QuestionCategory.NUTRIENT_COMPARISON: "nutrition",
    QuestionCategory.FOOD_COMPOSITION: "nutrition",
    QuestionCategory.INGREDIENT_RELATION: "ingredients",
    QuestionCategory.GEOGRAPHIC_PROVENANCE: "geography",
}

EVIDENCE_FIELDS = {
    QuestionCategory.NUTRIENT_LOOKUP: ("component_iris",),
    QuestionCategory.NUTRIENT_COMPARISON: ("food_iri",),
    QuestionCategory.FOOD_COMPOSITION: ("component_iris",),
    QuestionCategory.INGREDIENT_RELATION: ("ingredient_iris",),
    QuestionCategory.GEOGRAPHIC_PROVENANCE: ("geographical_area_iris",),
}


class SemanticRetriever(Protocol):
    """Minimal search interface consumed by the evaluation protocol."""

    def search(
        self,
        question: str,
        top_k: int,
        section_type: str | None = None,
    ) -> list[SemanticHit]:
        """Return ranked hits for one natural question."""


def _mean(values: Sequence[float]) -> float:
    """Return a rounded arithmetic mean, including for empty input."""
    return round(sum(values) / len(values), 6) if values else 0.0


def _evidence_iris(
    hit: SemanticHit, category: QuestionCategory
) -> set[str]:
    """Extract category-relevant RDF evidence IRIs from one Qdrant payload.

    Args:
        hit: Retrieved food-section point.
        category: Gold category used only during post-retrieval scoring.

    Returns:
        Evidence IRIs exposed by the retrieved point.
    """
    values: set[str] = set()
    for field in EVIDENCE_FIELDS.get(category, ()):
        raw_value = hit.payload.get(field)
        if isinstance(raw_value, list):
            values.update(str(value) for value in raw_value)
        elif raw_value:
            values.add(str(raw_value))
    return values


def _rank_metrics(
    question: BenchmarkQuestion,
    hits: Sequence[SemanticHit],
    top_k: int,
) -> dict[str, float]:
    """Score food, section, and evidence retrieval at one cutoff.

    Args:
        question: Gold record consulted only after retrieval.
        hits: Ranked results produced from natural language alone.
        top_k: Prefix length evaluated.

    Returns:
        Recall, complete-food retrieval, evidence recall, MRR, and nDCG.
    """
    expected_section = EXPECTED_SECTION.get(question.category)
    target_foods = set(question.food_iris)
    target_evidence = set(question.answer.entity_iris)
    retrieved_foods: set[str] = set()
    retrieved_evidence: set[str] = set()
    relevant_foods: set[str] = set()
    reciprocal_rank = 0.0
    dcg = 0.0

    for rank, hit in enumerate(hits[:top_k], start=1):
        food_iri = str(hit.payload.get("food_iri") or hit.payload.get("iri") or "")
        section_type = str(hit.payload.get("section_type") or "")
        if food_iri:
            retrieved_foods.add(food_iri)
        if section_type == expected_section:
            retrieved_evidence.update(_evidence_iris(hit, question.category))
        relevant = food_iri in target_foods and section_type == expected_section
        if relevant and food_iri not in relevant_foods:
            relevant_foods.add(food_iri)
            dcg += 1.0 / math.log2(rank + 1)
            if reciprocal_rank == 0.0:
                reciprocal_rank = 1.0 / rank

    food_overlap = target_foods & retrieved_foods
    evidence_overlap = target_evidence & retrieved_evidence
    ideal_relevant = min(top_k, len(target_foods))
    ideal_dcg = sum(
        1.0 / math.log2(rank + 1) for rank in range(1, ideal_relevant + 1)
    )
    return {
        "food_recall": len(food_overlap) / len(target_foods) if target_foods else 0.0,
        "all_foods_retrieved": float(bool(target_foods) and food_overlap == target_foods),
        "section_food_recall": (
            len(relevant_foods) / len(target_foods) if target_foods else 0.0
        ),
        "evidence_recall": (
            len(evidence_overlap) / len(target_evidence) if target_evidence else 0.0
        ),
        "mrr": reciprocal_rank,
        "ndcg": dcg / ideal_dcg if ideal_dcg else 0.0,
    }


def evaluate_semantic_retrieval(
    retriever: SemanticRetriever,
    questions: Sequence[BenchmarkQuestion],
    output_file: Path,
    summary_file: Path,
    top_ks: Sequence[int] = (1, 3, 5, 10),
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Evaluate Qdrant retrieval without exposing gold data before search.

    Args:
        retriever: Semantic search implementation receiving only question text.
        questions: Development or held-out benchmark records used for scoring.
        output_file: JSONL destination for ranked hits and per-item scores.
        summary_file: JSON destination for aggregate retrieval metrics.
        top_ks: Retrieval cutoffs reported for every metric.
        progress: Optional callback receiving completed and total counts.

    Returns:
        Aggregate metrics overall and by question category.
    """
    cutoffs = tuple(sorted(set(int(value) for value in top_ks)))
    if not cutoffs or cutoffs[0] < 1:
        raise ValueError("top_ks must contain positive integers.")
    max_k = cutoffs[-1]
    output_file.parent.mkdir(parents=True, exist_ok=True)
    metric_rows: dict[int, list[dict[str, float]]] = defaultdict(list)
    category_rows: dict[str, dict[int, list[dict[str, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    with output_file.open("w", encoding="utf-8") as stream:
        for index, question in enumerate(questions, start=1):
            hits = retriever.search(question.question, top_k=max_k)
            scores = {
                str(cutoff): _rank_metrics(question, hits, cutoff)
                for cutoff in cutoffs
            }
            for cutoff in cutoffs:
                metric_rows[cutoff].append(scores[str(cutoff)])
                category_rows[question.category.value][cutoff].append(
                    scores[str(cutoff)]
                )
            record = {
                "question_id": question.id,
                "question": question.question,
                "category": question.category.value,
                "expected_section": EXPECTED_SECTION.get(question.category),
                "gold_exposed_to_retriever": False,
                "hits": [hit.as_dict() for hit in hits],
                "scores": scores,
            }
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            stream.write("\n")
            if progress:
                progress(index, len(questions))

    def aggregate(rows: Sequence[dict[str, float]]) -> dict[str, float]:
        """Average every metric across one set of question rows."""
        names = tuple(rows[0]) if rows else ()
        return {name: _mean([row[name] for row in rows]) for name in names}

    summary = {
        "condition": "semantic_retrieval",
        "gold_sparql_exposed_to_system": False,
        "gold_entities_exposed_to_retriever": False,
        "question_count": len(questions),
        "top_ks": list(cutoffs),
        "overall": {
            str(cutoff): aggregate(metric_rows[cutoff]) for cutoff in cutoffs
        },
        "by_category": {
            category: {
                str(cutoff): aggregate(rows_by_cutoff[cutoff])
                for cutoff in cutoffs
            }
            for category, rows_by_cutoff in sorted(category_rows.items())
        },
        "files": {
            "predictions": str(output_file),
            "summary": str(summary_file),
        },
    }
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(
        f"{json.dumps(summary, ensure_ascii=False, indent=2)}\n",
        encoding="utf-8",
    )
    return summary
