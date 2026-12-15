"""Closed-book LLM baseline for the grounded QA benchmark."""

from __future__ import annotations

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Sequence

from assistant.baselines.semantic_llm import (
    CompletionClient,
    _aggregate_metrics,
    _as_string_set,
    _score_answer,
)
from assistant.models.schemas import BenchmarkQuestion


LLM_ONLY_SYSTEM_PROMPT = """Answer the food or nutrition question using only your internal knowledge.
You receive no knowledge-graph evidence and must not claim that TSOTSAGraph supports your answer.
Return one JSON object and no prose outside it, with these keys:
answer: always a JSON list of strings, or an empty list when abstaining;
unit: a string or null;
food_iris: always an empty list;
answer_entity_iris: always an empty list;
evidence_point_ids: always an empty list;
abstained: a boolean;
abstention_reason: a short string or null.
For a numeric answer, put only its number as one string in answer and preserve the separate unit. If you cannot answer reliably, abstain instead of inventing a value."""


def evaluate_llm_only(
    client: CompletionClient,
    questions: Sequence[BenchmarkQuestion],
    output_file: Path,
    summary_file: Path,
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Evaluate a model without retrieval, graph queries, or graph evidence.

    Args:
        client: Structured completion client receiving only the question.
        questions: Development or frozen test benchmark records.
        output_file: JSONL destination for per-question predictions.
        summary_file: JSON destination for aggregate metrics.
        workers: Maximum number of concurrent completion requests.
        progress: Optional callback receiving completed and total counts.

    Returns:
        Aggregate closed-book answer metrics overall and by category.
    """
    if workers < 1:
        raise ValueError("workers must be positive.")

    def predict(question: BenchmarkQuestion) -> dict[str, Any]:
        raw = client.complete(LLM_ONLY_SYSTEM_PROMPT, question.question)
        return {"question": question, "raw": raw}

    completed: list[dict[str, Any]] = []
    if workers == 1:
        for question in questions:
            completed.append(predict(question))
            if progress:
                progress(len(completed), len(questions))
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(predict, question): question for question in questions}
            for future in as_completed(futures):
                completed.append(future.result())
                if progress:
                    progress(len(completed), len(questions))
    order = {question.id: index for index, question in enumerate(questions)}
    completed.sort(key=lambda item: order[item["question"].id])

    rows: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in completed:
        question = item["question"]
        raw = item["raw"]
        answer_entity_iris = _as_string_set(raw.get("answer_entity_iris", []))
        exact, precision, recall, f1 = _score_answer(
            question,
            raw.get("answer"),
            raw.get("unit"),
            answer_entity_iris,
        )
        abstained = bool(raw.get("abstained", False)) or not raw.get("answer")
        row = {
            "question_id": question.id,
            "question": question.question,
            "gold_category": question.category.value,
            "prediction": {
                "answer": raw.get("answer"),
                "unit": raw.get("unit"),
                "food_iris": [],
                "answer_entity_iris": sorted(answer_entity_iris),
                "evidence_point_ids": [],
                "abstained": abstained,
                "abstention_reason": raw.get("abstention_reason"),
                "generation_error": raw.get("_generation_error"),
            },
            "scores": {
                "answer_exact": exact,
                "answer_precision": precision,
                "answer_recall": recall,
                "answer_f1": f1,
                "citation_present": False,
                "citation_validity": 0.0,
                "retrieval_provenance_complete": False,
            },
            "gold_used_only_for_scoring": True,
        }
        rows.append(row)
        by_category[question.category.value].append(row)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    summary = {
        "protocol": {
            "condition": "llm_only_closed_book",
            "prediction_input": ["natural_language_question"],
            "retrieval_used": False,
            "knowledge_graph_used": False,
            "gold_sparql_exposed_to_system": False,
            "gold_metadata_used_only_for_scoring": True,
            "system_prompt": LLM_ONLY_SYSTEM_PROMPT,
        },
        "overall": _aggregate_metrics(rows),
        "by_category": {
            category: _aggregate_metrics(items)
            for category, items in sorted(by_category.items())
        },
        "files": {"predictions": str(output_file), "summary": str(summary_file)},
    }
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
