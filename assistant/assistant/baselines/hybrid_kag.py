"""Hybrid semantic-retrieval, graph-query, and LLM QA condition."""

from __future__ import annotations

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from assistant.baselines.kg_query import KGQueryBaseline, KGQueryPrediction
from assistant.baselines.semantic_llm import (
    CompletionClient,
    _aggregate_metrics,
    _append_generation_checkpoint,
    _as_string_set,
    _mean,
    _read_generation_checkpoint,
    _score_answer,
)
from assistant.models.schemas import BenchmarkQuestion
from assistant.retrieval.qdrant import SemanticHit


KAG_SYSTEM_PROMPT = """You verbalize a structured TSOTSAGraph query result without changing it.
Return one JSON object and no prose outside it, with these keys:
answer: always a JSON list of strings, or an empty list when abstaining;
unit: a string or null;
food_iris: the supplied resolved food IRIs;
answer_entity_iris: the supplied answer entity IRIs;
evidence_point_ids: identifiers of the supplied graph triples supporting the answer;
abstained: a boolean;
abstention_reason: a short string or null.
Copy list answers exactly. For a numeric answer, put only its number as one string in answer and preserve the separate unit. Never add facts not present in the structured graph result. If the graph result abstains, abstain with the same reason."""


class Retriever(Protocol):
    """Minimal semantic candidate-retrieval interface."""

    def search(
        self,
        question: str,
        top_k: int,
        section_type: str | None = None,
    ) -> list[SemanticHit]:
        """Return ranked food evidence for a natural question."""


def _candidate_iris(hits: Sequence[SemanticHit]) -> list[str]:
    """Deduplicate ranked Qdrant food identifiers while preserving order."""
    candidates: list[str] = []
    for hit in hits:
        iri = str(hit.payload.get("food_iri") or hit.payload.get("iri") or "")
        if iri and iri not in candidates:
            candidates.append(iri)
    return candidates


def _kag_prompt(
    question: str,
    prediction: KGQueryPrediction,
    max_graph_evidence: int,
    expose_evidence: bool = True,
    expose_provenance: bool = True,
) -> str:
    """Serialize a graph result and a bounded evidence sample for the LLM.

    Args:
        question: Natural-language benchmark question.
        prediction: Complete deterministic graph-query result.
        max_graph_evidence: Maximum number of supporting triples exposed to the
            verbalizer. The complete evidence remains in the prediction trace.
        expose_evidence: Whether supporting triples are included in the prompt.
        expose_provenance: Whether source IRIs are included in the prompt.

    Returns:
        Compact JSON prompt containing the structured answer and selected
        evidence triples.
    """
    selected_evidence = (
        prediction.evidence[:max_graph_evidence] if expose_evidence else []
    )
    evidence = [
        {"evidence_point_id": f"kg-{index}", "triple": triple}
        for index, triple in enumerate(selected_evidence, start=1)
    ]
    payload = {
        "question": question,
        "graph_result": {
            "answer": prediction.answer,
            "unit": prediction.unit,
            "resolved_food_iris": prediction.resolved_food_iris,
            "answer_entity_iris": prediction.answer_entity_iris,
            "abstained": prediction.abstained,
            "abstention_reason": prediction.abstention_reason,
            "source_iris": prediction.source_iris if expose_provenance else [],
        },
        "graph_evidence_total": len(prediction.evidence) if expose_evidence else 0,
        "graph_evidence": evidence,
    }
    return json.dumps(payload, ensure_ascii=False)


def evaluate_hybrid_kag(
    retriever: Retriever | None,
    graph_baseline: KGQueryBaseline,
    client: CompletionClient,
    questions: Sequence[BenchmarkQuestion],
    output_file: Path,
    summary_file: Path,
    top_k: int = 10,
    max_graph_evidence: int = 12,
    ablation: str = "none",
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Evaluate semantic entity retrieval, KG execution, then LLM rendering.

    Args:
        retriever: Qdrant retriever receiving natural questions only, or
            ``None`` for the semantic-retrieval ablation.
        graph_baseline: Deterministic graph query engine augmented by candidates.
        client: Structured completion client used only as answer verbalizer.
        questions: Development or frozen test benchmark records.
        output_file: JSONL destination for complete stage traces.
        summary_file: JSON destination for stage-wise aggregate metrics.
        top_k: Number of semantic records used to derive entity candidates.
        max_graph_evidence: Maximum graph triples exposed to the LLM. Full
            evidence is retained in the saved graph-stage prediction.
        ablation: Component removed from the full system. Supported values are
            ``none``, ``no-semantic``, ``no-evidence``, and ``no-provenance``.
        workers: Maximum concurrent LLM requests after serialized retrieval.
        progress: Optional callback receiving completed and total counts.

    Returns:
        Final answer metrics plus separate graph-stage performance.
    """
    if top_k < 1 or max_graph_evidence < 1 or workers < 1:
        raise ValueError("top_k, max_graph_evidence, and workers must be positive.")
    supported_ablations = {"none", "no-semantic", "no-evidence", "no-provenance"}
    if ablation not in supported_ablations:
        raise ValueError(f"Unsupported hybrid KAG ablation: {ablation}")

    use_semantic = ablation != "no-semantic"
    expose_evidence = ablation != "no-evidence"
    expose_provenance = ablation != "no-provenance"
    if use_semantic and retriever is None:
        raise ValueError("A retriever is required unless ablation=no-semantic.")

    staged: list[tuple[BenchmarkQuestion, list[SemanticHit], KGQueryPrediction]] = []
    for question in questions:
        hits = (
            retriever.search(question.question, top_k=top_k)
            if use_semantic and retriever is not None
            else []
        )
        graph_prediction = (
            graph_baseline.predict_with_candidates(
                question.question,
                _candidate_iris(hits),
            )
            if use_semantic
            else graph_baseline.predict(question.question)
        )
        staged.append((question, hits, graph_prediction))

    def generate(
        item: tuple[BenchmarkQuestion, list[SemanticHit], KGQueryPrediction],
    ) -> dict[str, Any]:
        question, hits, graph_prediction = item
        raw = client.complete(
            KAG_SYSTEM_PROMPT,
            _kag_prompt(
                question.question,
                graph_prediction,
                max_graph_evidence=max_graph_evidence,
                expose_evidence=expose_evidence,
                expose_provenance=expose_provenance,
            ),
        )
        return {
            "question": question,
            "hits": hits,
            "graph_prediction": graph_prediction,
            "raw": raw,
        }

    checkpoint_file = output_file.with_name(f"{output_file.name}.partial")
    checkpoint_rows = _read_generation_checkpoint(checkpoint_file, questions)
    completed: list[dict[str, Any]] = [
        {
            "question": question,
            "hits": hits,
            "graph_prediction": graph_prediction,
            "raw": checkpoint_rows[question.id],
        }
        for question, hits, graph_prediction in staged
        if question.id in checkpoint_rows
    ]
    pending = [item for item in staged if item[0].id not in checkpoint_rows]
    if completed and progress:
        progress(len(completed), len(staged))

    def retain(item: dict[str, Any]) -> None:
        """Append one completed verbalization to the resumable checkpoint."""
        completed.append(item)
        _append_generation_checkpoint(checkpoint_file, item)
        if progress:
            progress(len(completed), len(staged))

    if workers == 1:
        for item in pending:
            retain(generate(item))
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(generate, item): item[0] for item in pending}
            for future in as_completed(futures):
                retain(future.result())
    order = {question.id: index for index, question in enumerate(questions)}
    completed.sort(key=lambda item: order[item["question"].id])

    rows: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in completed:
        question = item["question"]
        graph_prediction = item["graph_prediction"]
        selected_evidence_count = (
            min(len(graph_prediction.evidence), max_graph_evidence)
            if expose_evidence
            else 0
        )
        raw = item["raw"]
        answer_entity_iris = _as_string_set(raw.get("answer_entity_iris", []))
        exact, precision, recall, f1 = _score_answer(
            question,
            raw.get("answer"),
            raw.get("unit"),
            answer_entity_iris,
        )
        kg_exact, _, _, kg_f1 = _score_answer(
            question,
            graph_prediction.answer,
            graph_prediction.unit,
            set(graph_prediction.answer_entity_iris),
        )
        cited = _as_string_set(raw.get("evidence_point_ids", []))
        valid_ids = {
            f"kg-{index}"
            for index in range(1, selected_evidence_count + 1)
        }
        abstained = bool(raw.get("abstained", False)) or not raw.get("answer")
        scores = {
            "answer_exact": exact,
            "answer_precision": precision,
            "answer_recall": recall,
            "answer_f1": f1,
            "citation_present": bool(cited),
            "citation_validity": len(cited & valid_ids) / len(cited) if cited else 0.0,
            "retrieval_provenance_complete": expose_provenance
            and bool(question.source_iris)
            and set(question.source_iris).issubset(graph_prediction.source_iris),
            "kg_answer_exact": kg_exact,
            "kg_answer_f1": kg_f1,
        }
        row = {
            "question_id": question.id,
            "question": question.question,
            "gold_category": question.category.value,
            "semantic_candidates": _candidate_iris(item["hits"]),
            "graph_prediction": graph_prediction.as_dict(),
            "llm_evidence_selection": {
                "selected_count": selected_evidence_count,
                "total_count": len(graph_prediction.evidence),
                "selection_policy": "first_n_in_deterministic_graph_order",
                "exposed": expose_evidence,
            },
            "llm_provenance_exposed": expose_provenance,
            "prediction": {
                "answer": raw.get("answer"),
                "unit": raw.get("unit"),
                "food_iris": sorted(_as_string_set(raw.get("food_iris", []))),
                "answer_entity_iris": sorted(answer_entity_iris),
                "evidence_point_ids": sorted(cited),
                "abstained": abstained,
                "abstention_reason": raw.get("abstention_reason"),
                "generation_error": raw.get("_generation_error"),
            },
            "scores": scores,
            "gold_used_only_for_scoring": True,
        }
        rows.append(row)
        by_category[question.category.value].append(row)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    def metrics(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        result = _aggregate_metrics(items)
        result.update(
            {
                "kg_stage_accuracy": _mean(
                    [float(row["scores"]["kg_answer_exact"]) for row in items]
                ),
                "kg_stage_macro_f1": _mean(
                    [row["scores"]["kg_answer_f1"] for row in items]
                ),
            }
        )
        return result

    summary = {
        "protocol": {
            "condition": (
                "hybrid_kag"
                if ablation == "none"
                else f"hybrid_kag_ablation_{ablation.replace('-', '_')}"
            ),
            "ablation": ablation,
            "stages": [
                "semantic_food_candidates",
                "generated_graph_query",
                "llm_verbalization",
            ],
            "top_k": top_k,
            "max_graph_evidence": max_graph_evidence,
            "graph_evidence_selection": "first_n_in_deterministic_graph_order",
            "semantic_retrieval_used": use_semantic,
            "graph_evidence_exposed": expose_evidence,
            "provenance_exposed": expose_provenance,
            "gold_sparql_exposed_to_system": False,
            "gold_metadata_used_only_for_scoring": True,
            "system_prompt": KAG_SYSTEM_PROMPT,
        },
        "overall": metrics(rows),
        "by_category": {
            category: metrics(items)
            for category, items in sorted(by_category.items())
        },
        "files": {"predictions": str(output_file), "summary": str(summary_file)},
    }
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    checkpoint_file.unlink(missing_ok=True)
    return summary
