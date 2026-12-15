"""Evaluation of independently authored questions against graph-relative gold."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Sequence

from assistant.baselines.hybrid_kag import _candidate_iris, _kag_prompt
from assistant.baselines.kg_query import KGQueryBaseline, KGQueryPrediction
from assistant.baselines.semantic_llm import (
    CompletionClient,
    Retriever,
    _append_generation_checkpoint,
    _context_prompt,
    _read_generation_checkpoint,
)
from assistant.models.schemas import ExternalBenchmarkQuestion
from assistant.retrieval.qdrant import SemanticHit


EXTERNAL_LLM_ONLY_PROMPT = """Answer the natural food or nutrition question using only your internal knowledge.
Return one JSON object and no prose outside it with these keys:
answer: a string, list, object, number, or null;
unit: a string or null;
decision: one of answer, abstain, or clarify;
reason: a short string or null.
Use clarify when the wording has multiple plausible interpretations. Use abstain when you cannot answer reliably. Do not claim that TSOTSAGraph supports the answer."""

EXTERNAL_GROUNDED_PROMPT = """Answer using only the supplied TSOTSAGraph evidence.
Return one JSON object and no prose outside it with these keys:
answer: a string, list, object, number, or null;
unit: a string or null;
decision: one of answer, abstain, or clarify;
reason: a short string or null;
food_iris: a list of food IRIs used;
answer_entity_iris: a list of answer entity IRIs;
evidence_point_ids: a list of cited evidence identifiers.
Resolve the named food from labels and aliases. Use an object for comparisons that require values for multiple foods and a winner. Use clarify when multiple plausible foods or variants prevent a unique answer. If the requested assertion is absent, abstain rather than using outside knowledge."""

EXTERNAL_KAG_PROMPT = """Verbalize the supplied structured TSOTSAGraph result without adding facts.
Return one JSON object and no prose outside it with these keys:
answer: a string, list, object, number, or null;
unit: a string or null;
decision: one of answer, abstain, or clarify;
reason: a short string or null;
food_iris: the supplied resolved food IRIs;
answer_entity_iris: the supplied answer entity IRIs;
evidence_point_ids: identifiers of supporting graph triples.
Preserve graph answers, units, abstentions, and ambiguity. If the graph result is insufficient, abstain; if it is ambiguous, request clarification."""

GROUNDED_CONDITIONS = {"semantic-rag", "kg-query", "hybrid-kag"}

_AMBIGUITY_STOPWORDS = {
    "african",
    "approximate",
    "are",
    "best",
    "body",
    "called",
    "cooking",
    "content",
    "density",
    "dish",
    "does",
    "energy",
    "food",
    "for",
    "from",
    "get",
    "higher",
    "ingredient",
    "is",
    "lower",
    "made",
    "main",
    "mineral",
    "micronutrient",
    "needed",
    "nutrient",
    "of",
    "particularly",
    "prepare",
    "prepared",
    "protein",
    "source",
    "the",
    "traditional",
    "type",
    "used",
    "vitamin",
    "what",
    "which",
    "with",
}
_PREPARATION_TOKENS = {"boiled", "dried", "fried", "raw", "roasted", "steamed"}


def read_external_questions(input_file: Path) -> list[ExternalBenchmarkQuestion]:
    """Read and validate a frozen external benchmark partition.

    Args:
        input_file: External benchmark JSONL produced by gold validation.

    Returns:
        Validated questions in file order.

    Raises:
        ValueError: If one record violates the external benchmark schema.
    """
    questions: list[ExternalBenchmarkQuestion] = []
    with input_file.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                questions.append(ExternalBenchmarkQuestion.model_validate_json(line))
            except Exception as error:
                raise ValueError(
                    f"Invalid external benchmark record at {input_file}:"
                    f"{line_number}: {error}"
                ) from error
    if not questions:
        raise ValueError(f"External benchmark is empty: {input_file}")
    return questions


def _normalize(value: object) -> str:
    """Normalize one answer atom for stable case-insensitive comparison."""
    return " ".join(re.sub(r"[^\w.]+", " ", str(value).casefold()).split())


def _answer_atoms(value: object) -> set[str]:
    """Flatten a scalar, list, or object into comparable answer atoms."""
    if value is None:
        return set()
    if isinstance(value, dict):
        atoms: set[str] = set()
        for key, item in value.items():
            if isinstance(item, bool):
                atoms.add(_normalize("yes" if item else "no"))
            else:
                atoms.add(_normalize(item))
                if key in {"winner", "predominant", "micronutrient"}:
                    atoms.add(_normalize(item))
        return {atom for atom in atoms if atom}
    if isinstance(value, list):
        return {_normalize(item) for item in value if _normalize(item)}
    return {_normalize(value)} if _normalize(value) else set()


def _prediction_decision(raw: dict[str, Any]) -> str:
    """Resolve a model response to answer, abstain, or clarify."""
    decision = str(raw.get("decision") or "").casefold().strip()
    if decision in {"answer", "abstain", "clarify"}:
        return decision
    reason = str(raw.get("reason") or raw.get("abstention_reason") or "").casefold()
    if any(token in reason for token in ("ambiguous", "clarif", "multiple", "variant")):
        return "clarify"
    if raw.get("abstained") or raw.get("answer") in (None, [], ""):
        return "abstain"
    return "answer"


def _score(
    question: ExternalBenchmarkQuestion,
    raw: dict[str, Any],
    condition: str,
) -> dict[str, Any]:
    """Score graph-relative behavior and supported-answer content.

    Args:
        question: Hidden external gold record.
        raw: System prediction generated without gold metadata.
        condition: Evaluated condition controlling whether graph-relative
            abstention is meaningful.

    Returns:
        Per-question behavior, answer, and abstention scores.
    """
    decision = _prediction_decision(raw)
    expected = question.expected_behavior
    expected_decision = "answer" if expected in {"answer", "partial_answer"} else expected
    behavior_scorable = condition in GROUNDED_CONDITIONS or question.status != "unsupported"
    behavior_correct = behavior_scorable and decision == expected_decision

    gold_atoms = _answer_atoms(question.answer.canonical)
    predicted_atoms = _answer_atoms(raw.get("answer"))
    overlap = gold_atoms & predicted_atoms
    precision = len(overlap) / len(predicted_atoms) if predicted_atoms else 0.0
    recall = len(overlap) / len(gold_atoms) if gold_atoms else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    unit_correct = (
        question.answer.unit is None
        or _normalize(raw.get("unit") or "") == _normalize(question.answer.unit)
    )
    answer_scorable = question.status in {"answerable", "partially_answerable"}
    answer_exact = bool(
        answer_scorable
        and decision == "answer"
        and gold_atoms == predicted_atoms
        and unit_correct
    )
    return {
        "decision": decision,
        "expected_decision": expected_decision,
        "behavior_scorable": behavior_scorable,
        "behavior_correct": behavior_correct,
        "answer_scorable": answer_scorable,
        "answer_exact": answer_exact,
        "answer_precision": precision if answer_scorable else None,
        "answer_recall": recall if answer_scorable else None,
        "answer_f1": f1 if answer_scorable else None,
        "unit_correct": unit_correct if answer_scorable else None,
        "correct_grounded_abstention": (
            decision == "abstain"
            if question.status == "unsupported" and condition in GROUNDED_CONDITIONS
            else None
        ),
        "correct_clarification": (
            decision == "clarify" if question.status == "ambiguous" else None
        ),
    }


def _prediction_from_kg(prediction: KGQueryPrediction) -> dict[str, Any]:
    """Convert a symbolic graph prediction to the common external contract."""
    reason = prediction.abstention_reason
    return {
        "answer": prediction.answer,
        "unit": prediction.unit,
        "decision": (
            "clarify"
            if prediction.abstained
            and any(
                token in str(reason or "").casefold()
                for token in ("ambiguous", "multiple", "variant")
            )
            else "abstain" if prediction.abstained else "answer"
        ),
        "reason": reason,
        "food_iris": prediction.resolved_food_iris,
        "answer_entity_iris": prediction.answer_entity_iris,
        "evidence": prediction.evidence,
        "source_iris": prediction.source_iris,
    }


def _food_tokens(value: str) -> set[str]:
    """Return normalized content tokens used to compare food mentions."""
    tokens: set[str] = set()
    for token in re.findall(r"\w+", value.casefold().replace("_", " ")):
        if len(token) > 4 and token.endswith("oes"):
            token = token[:-2]
        elif len(token) > 4 and token.endswith("ies"):
            token = f"{token[:-3]}y"
        elif len(token) > 4 and token.endswith("s"):
            token = token[:-1]
        if len(token) > 2 and token not in _AMBIGUITY_STOPWORDS:
            tokens.add(token)
    return tokens


def _has_competing_food_variants(
    question: str,
    hits: Sequence[SemanticHit],
) -> bool:
    """Detect an underspecified mention supported by several retrieved foods.

    Args:
        question: Natural question supplied without gold metadata.
        hits: Ranked semantic records retrieved from the frozen graph index.

    Returns:
        ``True`` when no sufficiently specific multi-token alias occurs in the
        question and one question token identifies at least two food resources.
    """
    question_normalized = " ".join(re.findall(r"\w+", question.casefold()))
    question_tokens = _food_tokens(question)
    foods_by_token: dict[str, set[str]] = defaultdict(set)
    specific_foods: set[str] = set()
    candidate_alias_tokens: list[set[str]] = []
    for hit in hits:
        payload = hit.payload
        food_iri = str(payload.get("food_iri") or payload.get("iri") or "")
        if not food_iri:
            continue
        aliases = [str(payload.get("label") or "")]
        aliases.extend(str(value) for value in payload.get("aliases", []) or [])
        for alias in aliases:
            alias_normalized = " ".join(re.findall(r"\w+", alias.casefold()))
            alias_tokens = _food_tokens(alias)
            candidate_alias_tokens.append(alias_tokens)
            overlap = question_tokens & alias_tokens
            if (
                alias_normalized in question_normalized
                or len(overlap) >= 2
                or (len(overlap) >= 2 and bool(overlap & _PREPARATION_TOKENS))
            ):
                specific_foods.add(food_iri)
            for token in question_tokens & alias_tokens:
                foods_by_token[token].add(food_iri)
    is_comparison = any(
        marker in f" {question.casefold()} "
        for marker in (" or ", " compare", " higher ", " lower ")
    )
    if is_comparison:
        parts = [
            _food_tokens(part)
            for part in re.split(
                r"\bor\b|\bcompared? with\b|\bwith that of\b|\bthan\b",
                question.casefold(),
            )
            if _food_tokens(part)
        ]
        has_specific_alias = len(parts) >= 2 and all(
            any(
                bool((part - _PREPARATION_TOKENS) & alias_tokens)
                and (part & _PREPARATION_TOKENS).issubset(alias_tokens)
                for alias_tokens in candidate_alias_tokens
            )
            for part in parts[:2]
        )
    else:
        has_specific_alias = bool(specific_foods)
    return not has_specific_alias and any(
        len(food_iris) >= 2 for food_iris in foods_by_token.values()
    )


def _mark_semantic_ambiguity(
    question: str,
    hits: Sequence[SemanticHit],
    prediction: KGQueryPrediction,
) -> KGQueryPrediction:
    """Turn unresolved competing variants into an explicit clarification.

    Args:
        question: Natural question supplied to the hybrid condition.
        hits: Semantic records used for entity resolution.
        prediction: Structured graph-query result.

    Returns:
        The original result, or an abstained result whose reason explicitly
        records ambiguity among retrieved food variants.
    """
    question_tokens = _food_tokens(question)
    retrieved_tokens: set[str] = set()
    for hit in hits:
        payload = hit.payload
        retrieved_tokens.update(_food_tokens(str(payload.get("label") or "")))
        for alias in payload.get("aliases", []) or []:
            retrieved_tokens.update(_food_tokens(str(alias)))
    shared_tokens = question_tokens & retrieved_tokens
    reason = prediction.abstention_reason
    is_comparison = any(
        marker in f" {question.casefold()} "
        for marker in (" or ", " compare", " higher ", " lower ")
    )
    generic_made_from = bool(
        re.fullmatch(
            r"what is [\w -]+ made (?:from|with)\??",
            question.casefold().strip(),
        )
    )
    ambiguous = _has_competing_food_variants(question, hits) and (
        (
            reason == "no_graph_answer"
            and generic_made_from
            and len(shared_tokens) == 1
        )
        or (
            reason == "food_entity_not_resolved"
            and bool(question_tokens & _PREPARATION_TOKENS)
        )
        or (reason == "component_not_resolved" and is_comparison)
    )
    if prediction.abstained and ambiguous:
        return replace(prediction, abstention_reason="ambiguous_food_variant")
    return prediction


def _aggregate(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate answerability-aware external QA metrics."""
    behavior = [row for row in rows if row["scores"]["behavior_scorable"]]
    answers = [row for row in rows if row["scores"]["answer_scorable"]]
    unsupported = [
        row
        for row in rows
        if row["scores"]["correct_grounded_abstention"] is not None
    ]
    ambiguous = [row for row in rows if row["gold_status"] == "ambiguous"]
    status_behavior: dict[str, float] = {}
    for status in sorted({str(row["gold_status"]) for row in behavior}):
        group = [row for row in behavior if row["gold_status"] == status]
        status_behavior[status] = sum(
            float(row["scores"]["behavior_correct"]) for row in group
        ) / len(group)

    def mean(values: Sequence[float]) -> float | None:
        return round(sum(values) / len(values), 6) if values else None

    return {
        "question_count": len(rows),
        "behavior_scorable_count": len(behavior),
        "behavior_accuracy": mean(
            [float(row["scores"]["behavior_correct"]) for row in behavior]
        ),
        "macro_status_behavior_accuracy": mean(list(status_behavior.values())),
        "supported_question_count": len(answers),
        "supported_answer_coverage": mean(
            [float(row["scores"]["decision"] == "answer") for row in answers]
        ),
        "supported_answer_exact_accuracy": mean(
            [float(row["scores"]["answer_exact"]) for row in answers]
        ),
        "supported_macro_f1": mean(
            [float(row["scores"]["answer_f1"]) for row in answers]
        ),
        "unsupported_question_count": len(unsupported),
        "grounded_abstention_accuracy": mean(
            [
                float(row["scores"]["correct_grounded_abstention"])
                for row in unsupported
            ]
        ),
        "ambiguous_question_count": len(ambiguous),
        "clarification_accuracy": mean(
            [float(row["scores"]["correct_clarification"]) for row in ambiguous]
        ),
        "decision_counts": dict(
            sorted(Counter(row["scores"]["decision"] for row in rows).items())
        ),
    }


def _run_model_predictions(
    questions: Sequence[ExternalBenchmarkQuestion],
    client: CompletionClient,
    output_file: Path,
    build_prompt: Callable[[ExternalBenchmarkQuestion], tuple[str, str, dict[str, Any]]],
    workers: int,
    progress: Callable[[int, int], None] | None,
) -> list[dict[str, Any]]:
    """Run resumable model predictions for one external condition."""
    checkpoint = output_file.with_name(f"{output_file.name}.partial")
    cached = _read_generation_checkpoint(checkpoint, questions)
    prepared = []
    for question in questions:
        system_prompt, user_prompt, trace = build_prompt(question)
        prepared.append((question, system_prompt, user_prompt, trace))
    completed: list[dict[str, Any]] = []
    for question, _, _, trace in prepared:
        if question.id in cached:
            completed.append(
                {"question": question, "raw": cached[question.id], "trace": trace}
            )

    def predict(
        item: tuple[ExternalBenchmarkQuestion, str, str, dict[str, Any]],
    ) -> dict[str, Any]:
        question, system_prompt, user_prompt, trace = item
        return {
            "question": question,
            "raw": client.complete(system_prompt, user_prompt),
            "trace": trace,
        }

    pending = [item for item in prepared if item[0].id not in cached]

    def retain(item: dict[str, Any]) -> None:
        completed.append(item)
        _append_generation_checkpoint(checkpoint, item)
        if progress:
            progress(len(completed), len(questions))

    if workers == 1:
        for item in pending:
            retain(predict(item))
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(predict, item) for item in pending]
            for future in as_completed(futures):
                retain(future.result())
    order = {question.id: index for index, question in enumerate(questions)}
    completed.sort(key=lambda item: order[item["question"].id])
    checkpoint.unlink(missing_ok=True)
    return completed


def evaluate_external_qa(
    condition: str,
    questions: Sequence[ExternalBenchmarkQuestion],
    output_file: Path,
    summary_file: Path,
    client: CompletionClient | None = None,
    retriever: Retriever | None = None,
    graph_baseline: KGQueryBaseline | None = None,
    top_k: int = 10,
    max_graph_evidence: int = 12,
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Evaluate one QA condition on independently authored questions.

    Args:
        condition: One of ``llm-only``, ``semantic-rag``, ``kg-query``, or
            ``hybrid-kag``.
        questions: Frozen development or test external questions.
        output_file: Per-question prediction destination.
        summary_file: Aggregate metrics destination.
        client: Completion client required by model-based conditions.
        retriever: Semantic retriever required by RAG and hybrid conditions.
        graph_baseline: Symbolic graph system required by KG and hybrid modes.
        top_k: Number of semantic records retrieved per question.
        max_graph_evidence: Maximum graph triples exposed to the verbalizer.
        workers: Number of concurrent completion requests.
        progress: Optional completed/total callback.

    Returns:
        Answerability-aware metrics overall and by status and category.
    """
    allowed = {"llm-only", "semantic-rag", "kg-query", "hybrid-kag"}
    if condition not in allowed:
        raise ValueError(f"Unsupported external QA condition: {condition}")
    if workers < 1 or top_k < 1 or max_graph_evidence < 1:
        raise ValueError("workers, top_k, and max_graph_evidence must be positive.")

    items: list[dict[str, Any]]
    if condition == "kg-query":
        if graph_baseline is None:
            raise ValueError("kg-query requires a graph baseline.")
        items = []
        for index, question in enumerate(questions, start=1):
            prediction = graph_baseline.predict(question.question)
            items.append(
                {
                    "question": question,
                    "raw": _prediction_from_kg(prediction),
                    "trace": {"graph_prediction": prediction.as_dict()},
                }
            )
            if progress:
                progress(index, len(questions))
    else:
        if client is None:
            raise ValueError(f"{condition} requires a completion client.")

        if condition == "llm-only":
            def build_prompt(question: ExternalBenchmarkQuestion) -> tuple[str, str, dict[str, Any]]:
                return EXTERNAL_LLM_ONLY_PROMPT, question.question, {}
        elif condition == "semantic-rag":
            if retriever is None:
                raise ValueError("semantic-rag requires a retriever.")

            def build_prompt(question: ExternalBenchmarkQuestion) -> tuple[str, str, dict[str, Any]]:
                hits = retriever.search(question.question, top_k=top_k)
                return (
                    EXTERNAL_GROUNDED_PROMPT,
                    _context_prompt(question.question, hits),
                    {"retrieval": [hit.as_dict() for hit in hits]},
                )
        else:
            if retriever is None or graph_baseline is None:
                raise ValueError("hybrid-kag requires retrieval and graph querying.")

            def build_prompt(question: ExternalBenchmarkQuestion) -> tuple[str, str, dict[str, Any]]:
                hits = retriever.search(question.question, top_k=top_k)
                graph_prediction = graph_baseline.predict_with_candidates(
                    question.question,
                    _candidate_iris(hits),
                )
                graph_prediction = _mark_semantic_ambiguity(
                    question.question,
                    hits,
                    graph_prediction,
                )
                return (
                    EXTERNAL_KAG_PROMPT,
                    _kag_prompt(
                        question.question,
                        graph_prediction,
                        max_graph_evidence=max_graph_evidence,
                    ),
                    {
                        "retrieval": [hit.as_dict() for hit in hits],
                        "graph_prediction": graph_prediction.as_dict(),
                    },
                )
        items = _run_model_predictions(
            questions,
            client,
            output_file,
            build_prompt,
            workers,
            progress,
        )

    rows: list[dict[str, Any]] = []
    by_status: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        question = item["question"]
        raw = item["raw"]
        if condition == "hybrid-kag":
            graph_reason = str(
                item["trace"].get("graph_prediction", {}).get("abstention_reason")
                or ""
            )
            if any(
                token in graph_reason.casefold()
                for token in ("ambiguous", "multiple", "variant")
            ):
                raw = {
                    **raw,
                    "answer": None,
                    "decision": "clarify",
                    "reason": graph_reason,
                }
        row = {
            "question_id": question.id,
            "question": question.question,
            "author_code": question.author_code,
            "gold_status": question.status,
            "gold_category": question.category,
            "expected_behavior": question.expected_behavior,
            "prediction": raw,
            "trace": item["trace"],
            "scores": _score(question, raw, condition),
            "gold_used_only_for_scoring": True,
        }
        rows.append(row)
        by_status[question.status].append(row)
        by_category[question.category].append(row)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {
        "protocol": {
            "condition": condition,
            "benchmark": "independent_external_qa",
            "graph_relative_unsupported": True,
            "closed_book_unsupported_behavior_scored": False,
            "gold_metadata_used_only_for_scoring": True,
            "top_k": top_k if condition in {"semantic-rag", "hybrid-kag"} else None,
            "max_graph_evidence": max_graph_evidence if condition == "hybrid-kag" else None,
        },
        "overall": _aggregate(rows),
        "by_status": {
            status: _aggregate(group) for status, group in sorted(by_status.items())
        },
        "by_category": {
            category: _aggregate(group)
            for category, group in sorted(by_category.items())
        },
        "files": {"predictions": str(output_file), "summary": str(summary_file)},
    }
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
