"""Semantic-retrieval plus LLM baseline for grounded QA experiments."""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from assistant.models.schemas import BenchmarkQuestion, QuestionCategory
from assistant.retrieval.qdrant import SemanticHit


SYSTEM_PROMPT = """You answer food and nutrition questions using only the supplied TSOTSAGraph evidence.
Return one JSON object and no prose outside it, with these keys:
answer: always a JSON list of strings, or an empty list when abstaining;
unit: a string or null;
food_iris: a list of food IRIs used;
answer_entity_iris: a list containing only the entity IRI or IRIs selected as the answer;
evidence_point_ids: a list of evidence point identifiers used;
abstained: a boolean;
abstention_reason: a short string or null.
First resolve the exact food named in the question from food_label, rdf_label, and aliases. Treat similarly named foods with another food_iri as distractors. You may combine chunks only when they have the same food_iri. For component or ingredient questions, copy only the requested names into answer; never include their values or units and never join the list into one string. For a numeric nutrient lookup, put only the numeric value as one string in answer and put its unit in unit. For comparison questions, put only the winning food name in answer and only its IRI in answer_entity_iris. Preserve names and units exactly as stated in the evidence. If the exact requested evidence is insufficient, abstain instead of guessing."""


class Retriever(Protocol):
    """Minimal semantic-search interface used by the baseline."""

    def search(
        self,
        question: str,
        top_k: int,
        section_type: str | None = None,
    ) -> list[SemanticHit]:
        """Return ranked evidence for a natural-language question."""


class CompletionClient(Protocol):
    """Minimal structured completion interface used by the evaluator."""

    def complete(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Return a parsed JSON answer for one prompt."""


@dataclass(frozen=True)
class OpenAICompatibleClient:
    """Call an OpenAI-compatible chat-completions endpoint deterministically."""

    endpoint: str
    model: str
    api_key: str | None = None
    temperature: float = 0.0
    seed: int = 42
    max_tokens: int = 512
    timeout: float = 120.0
    max_retries: int = 5
    enable_thinking: bool | None = None

    def complete(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Request and parse one structured model response.

        Args:
            system_prompt: Frozen instructions defining the output contract.
            user_prompt: Natural question and retrieved evidence only.

        Returns:
            Parsed JSON object produced by the model.

        Raises:
            RuntimeError: If all HTTP attempts fail or output is not JSON.
        """
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        if self.enable_thinking is not None:
            payload["chat_template_kwargs"] = {
                "enable_thinking": self.enable_thinking
            }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                request = Request(
                    self.endpoint,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urlopen(request, timeout=self.timeout) as response:
                    body = json.load(response)
                content = body["choices"][0]["message"]["content"]
                return _parse_json_object(str(content))
            except HTTPError as error:
                body = error.read().decode("utf-8", errors="replace")
                last_error = RuntimeError(
                    f"HTTP {error.code}: {body[:2000] or error.reason}"
                )
                if error.code == 400 and "maximum context length" in body.casefold():
                    return _generation_error_response(
                        last_error,
                        reason="context_length_error",
                    )
                if 400 <= error.code < 500 and error.code not in {408, 429}:
                    break
                if attempt >= self.max_retries:
                    break
                time.sleep(min(2**attempt, 20))
            except (URLError, TimeoutError, KeyError, ValueError) as error:
                last_error = error
                if attempt >= self.max_retries:
                    break
                time.sleep(min(2**attempt, 20))
        if isinstance(last_error, (KeyError, ValueError)):
            return _generation_error_response(last_error)
        raise RuntimeError(f"LLM completion failed: {last_error}") from last_error


def _generation_error_response(
    error: Exception,
    reason: str = "generation_error",
) -> dict[str, Any]:
    """Represent an invalid model output as an explicit scored abstention.

    Args:
        error: Parsing, schema, or deterministic request error.
        reason: Machine-readable abstention category.

    Returns:
        Structured empty prediction carrying a machine-readable error message.
    """
    return {
        "answer": [],
        "unit": None,
        "food_iris": [],
        "answer_entity_iris": [],
        "evidence_point_ids": [],
        "abstained": True,
        "abstention_reason": reason,
        "_generation_error": str(error),
    }


def _parse_json_object(content: str) -> dict[str, Any]:
    """Extract one JSON object from plain or fenced model output."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Model response contains no JSON object.")
        value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("Model response must be a JSON object.")
    return value


def _context_prompt(question: str, hits: Sequence[SemanticHit]) -> str:
    """Serialize bounded Qdrant evidence without benchmark gold metadata."""
    records = []
    for hit in hits:
        payload = hit.payload
        records.append(
            {
                "point_id": hit.point_id,
                "score": round(hit.score, 6),
                "food_iri": payload.get("food_iri") or payload.get("iri"),
                "food_label": payload.get("label"),
                "rdf_label": payload.get("rdf_label"),
                "aliases": payload.get("aliases", []),
                "section": payload.get("section_type"),
                "text": payload.get("text"),
                "source_iris": payload.get("source_iris", []),
            }
        )
    return (
        f"Question:\n{question}\n\n"
        "Retrieved evidence (ranked JSON):\n"
        f"{json.dumps(records, ensure_ascii=False)}"
    )


def _normalize(value: object) -> str:
    """Normalize one answer value for case-insensitive exact matching."""
    normalized = str(value).casefold().replace("_", " ")
    return " ".join(re.sub(r"[^\w]+", " ", normalized).split())


def _decimal(value: object) -> Decimal | None:
    """Parse a finite decimal from a model answer."""
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        return None
    return result if result.is_finite() else None


def _numeric_answer(answer: object, unit: object) -> tuple[Decimal | None, str]:
    """Extract a numeric value and unit from a structured model answer.

    The frozen output contract stores the unit separately, but local models may
    redundantly return a single value such as ``"1.8 mg"``. This parser accepts
    that harmless formatting variation while preserving unit validation.

    Args:
        answer: Scalar or one-element answer list returned by the model.
        unit: Separately generated unit value.

    Returns:
        Parsed decimal value and normalized effective unit text.
    """
    if isinstance(answer, list):
        answer = answer[0] if len(answer) == 1 else None
    if answer is None:
        return None, str(unit or "")
    match = re.fullmatch(
        r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
        r"(?:\s+(.+?))?\s*",
        str(answer),
    )
    if not match:
        return None, str(unit or "")
    embedded_unit = match.group(2) or ""
    explicit_unit = str(unit or "")
    if embedded_unit and explicit_unit and _normalize(embedded_unit) != _normalize(
        explicit_unit
    ):
        return None, explicit_unit
    return _decimal(match.group(1)), explicit_unit or embedded_unit


def _score_answer(
    question: BenchmarkQuestion,
    answer: object,
    unit: object,
    food_iris: set[str],
) -> tuple[bool, float, float, float]:
    """Score a structured generated answer against one hidden gold record."""
    if answer is None:
        return False, 0.0, 0.0, 0.0
    if question.category == QuestionCategory.NUTRIENT_LOOKUP:
        expected = _decimal(question.answer.canonical)
        actual, effective_unit = _numeric_answer(answer, unit)
        exact = (
            expected is not None
            and actual == expected
            and _normalize(effective_unit) == _normalize(question.answer.unit or "")
        )
        score = float(exact)
        return exact, score, score, score
    if question.category == QuestionCategory.NUTRIENT_COMPARISON and food_iris:
        exact = food_iris == set(question.answer.entity_iris)
        score = float(exact)
        return exact, score, score, score
    expected_values = question.answer.canonical
    expected = {
        _normalize(value)
        for value in (
            expected_values if isinstance(expected_values, list) else [expected_values]
        )
    }
    actual_values = answer if isinstance(answer, list) else [answer]
    predicted = {_normalize(value) for value in actual_values}
    overlap = expected & predicted
    precision = len(overlap) / len(predicted) if predicted else 0.0
    recall = len(overlap) / len(expected) if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return expected == predicted, precision, recall, f1


def _as_string_set(value: object) -> set[str]:
    """Convert a JSON scalar or list into a non-empty string set."""
    values = value if isinstance(value, list) else [value]
    return {str(item) for item in values if item is not None and str(item)}


def _mean(values: Sequence[float]) -> float:
    """Return a rounded mean, including for an empty sequence."""
    return round(sum(values) / len(values), 6) if values else 0.0


def _aggregate_metrics(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate answer, citation, provenance, and abstention metrics."""
    answered = [item for item in items if not item["prediction"]["abstained"]]
    reasons = Counter(
        str(item["prediction"]["abstention_reason"] or "unspecified")
        for item in items
        if item["prediction"]["abstained"]
    )
    return {
        "question_count": len(items),
        "answered_count": len(answered),
        "coverage": round(len(answered) / len(items), 6) if items else 0.0,
        "answer_accuracy": _mean(
            [float(row["scores"]["answer_exact"]) for row in items]
        ),
        "conditional_answer_accuracy": _mean(
            [float(row["scores"]["answer_exact"]) for row in answered]
        ),
        "macro_answer_precision": _mean(
            [row["scores"]["answer_precision"] for row in items]
        ),
        "macro_answer_recall": _mean(
            [row["scores"]["answer_recall"] for row in items]
        ),
        "macro_answer_f1": _mean(
            [row["scores"]["answer_f1"] for row in items]
        ),
        "citation_coverage": _mean(
            [float(row["scores"]["citation_present"]) for row in items]
        ),
        "citation_validity": _mean(
            [row["scores"]["citation_validity"] for row in items]
        ),
        "retrieval_provenance_completeness": _mean(
            [float(row["scores"]["retrieval_provenance_complete"]) for row in items]
        ),
        "generation_error_count": sum(
            bool(item["prediction"].get("generation_error")) for item in items
        ),
        "abstention_reasons": dict(sorted(reasons.items())),
    }


def evaluate_semantic_llm(
    retriever: Retriever,
    client: CompletionClient,
    questions: Sequence[BenchmarkQuestion],
    output_file: Path,
    summary_file: Path,
    top_k: int = 10,
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Evaluate the semantic-retrieval plus LLM condition.

    Gold answers, categories, SPARQL, and entity identifiers are unavailable to
    both retrieval and generation. They are consulted only after predictions
    have been completed.

    Args:
        retriever: Qdrant retriever receiving only natural question text.
        client: Structured OpenAI-compatible completion client.
        questions: Development or frozen test benchmark records.
        output_file: JSONL destination for per-question predictions.
        summary_file: JSON destination for aggregate metrics.
        top_k: Number of ranked Qdrant records supplied to the model.
        workers: Maximum number of concurrent model requests.
        progress: Optional callback receiving completed and total counts.

    Returns:
        Aggregate answer, citation, and provenance metrics.
    """
    if top_k < 1 or workers < 1:
        raise ValueError("top_k and workers must be positive.")

    # Retrieval is intentionally serialized. SentenceTransformer's lazy model
    # loading is not thread-safe, and concurrent loading can duplicate the
    # encoder in memory. Only the remote/local LLM requests are parallelized.
    retrieved = [
        (question, retriever.search(question.question, top_k=top_k))
        for question in questions
    ]

    def predict(
        question_and_hits: tuple[BenchmarkQuestion, list[SemanticHit]],
    ) -> dict[str, Any]:
        question, hits = question_and_hits
        raw = client.complete(SYSTEM_PROMPT, _context_prompt(question.question, hits))
        return {"question": question, "hits": hits, "raw": raw}

    checkpoint_file = output_file.with_name(f"{output_file.name}.partial")
    checkpoint_rows = _read_generation_checkpoint(checkpoint_file, questions)
    completed: list[dict[str, Any]] = [
        {
            "question": question,
            "hits": hits,
            "raw": checkpoint_rows[question.id],
        }
        for question, hits in retrieved
        if question.id in checkpoint_rows
    ]
    pending = [
        item for item in retrieved if item[0].id not in checkpoint_rows
    ]
    if completed and progress:
        progress(len(completed), len(questions))

    def retain(item: dict[str, Any]) -> None:
        """Append one completed generation to the resumable checkpoint."""
        completed.append(item)
        _append_generation_checkpoint(checkpoint_file, item)
        if progress:
            progress(len(completed), len(questions))

    if workers == 1:
        for question_and_hits in pending:
            retain(predict(question_and_hits))
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(predict, question_and_hits): question_and_hits[0]
                for question_and_hits in pending
            }
            for future in as_completed(futures):
                retain(future.result())
    order = {question.id: index for index, question in enumerate(questions)}
    completed.sort(key=lambda item: order[item["question"].id])

    rows: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in completed:
        question = item["question"]
        hits = item["hits"]
        raw = item["raw"]
        food_iris = _as_string_set(raw.get("food_iris", []))
        answer_entity_iris = _as_string_set(raw.get("answer_entity_iris", []))
        cited = _as_string_set(raw.get("evidence_point_ids", []))
        available = {hit.point_id: hit for hit in hits}
        valid_citations = cited & set(available)
        retrieved_sources = {
            str(source)
            for hit in hits
            for source in hit.payload.get("source_iris", [])
        }
        abstained = bool(raw.get("abstained", False)) or raw.get("answer") is None
        exact, precision, recall, f1 = _score_answer(
            question,
            raw.get("answer"),
            raw.get("unit"),
            answer_entity_iris,
        )
        scores = {
            "answer_exact": exact,
            "answer_precision": precision,
            "answer_recall": recall,
            "answer_f1": f1,
            "citation_present": bool(cited),
            "citation_validity": len(valid_citations) / len(cited) if cited else 0.0,
            "retrieval_provenance_complete": bool(question.source_iris)
            and set(question.source_iris).issubset(retrieved_sources),
        }
        row = {
            "question_id": question.id,
            "question": question.question,
            "gold_category": question.category.value,
            "prediction": {
                "answer": raw.get("answer"),
                "unit": raw.get("unit"),
                "food_iris": sorted(food_iris),
                "answer_entity_iris": sorted(answer_entity_iris),
                "evidence_point_ids": sorted(cited),
                "abstained": abstained,
                "abstention_reason": raw.get("abstention_reason"),
                "generation_error": raw.get("_generation_error"),
            },
            "retrieval": [hit.as_dict() for hit in hits],
            "scores": scores,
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
            "condition": "semantic_retrieval_plus_llm",
            "prediction_input": ["natural_language_question", "qdrant_evidence"],
            "top_k": top_k,
            "gold_sparql_exposed_to_system": False,
            "gold_metadata_used_only_for_scoring": True,
            "system_prompt": SYSTEM_PROMPT,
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
    checkpoint_file.unlink(missing_ok=True)
    return summary


def rescore_semantic_llm(
    questions: Sequence[BenchmarkQuestion],
    input_file: Path,
    output_file: Path,
    summary_file: Path,
) -> dict[str, Any]:
    """Rescore frozen predictions without invoking retrieval or generation.

    Args:
        questions: Benchmark records providing gold data only for scoring.
        input_file: Existing semantic-LLM prediction JSONL.
        output_file: Destination for rows with recalculated answer scores.
        summary_file: Destination for aggregate rescoring metrics.

    Returns:
        Aggregate metrics and immutable input/output file references.
    """
    by_id = {question.id: question for question in questions}
    rows: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with input_file.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            question = by_id.get(str(row.get("question_id")))
            if question is None:
                raise ValueError(
                    f"Unknown question at {input_file}:{line_number}: "
                    f"{row.get('question_id')}"
                )
            prediction = row["prediction"]
            exact, precision, recall, f1 = _score_answer(
                question,
                prediction.get("answer"),
                prediction.get("unit"),
                _as_string_set(prediction.get("answer_entity_iris", [])),
            )
            row["scores"].update(
                {
                    "answer_exact": exact,
                    "answer_precision": precision,
                    "answer_recall": recall,
                    "answer_f1": f1,
                }
            )
            rows.append(row)
            by_category[question.category.value].append(row)
    if len(rows) != len(questions):
        raise ValueError(
            f"Prediction count mismatch: expected {len(questions)}, got {len(rows)}."
        )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {
        "protocol": {
            "condition": "semantic_retrieval_plus_llm_rescoring",
            "generation_repeated": False,
            "scorer": "numeric-unit-tolerant-v2",
        },
        "overall": _aggregate_metrics(rows),
        "by_category": {
            category: _aggregate_metrics(items)
            for category, items in sorted(by_category.items())
        },
        "files": {
            "input_predictions": str(input_file),
            "predictions": str(output_file),
            "summary": str(summary_file),
        },
    }
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _read_generation_checkpoint(
    checkpoint_file: Path,
    questions: Sequence[BenchmarkQuestion],
) -> dict[str, dict[str, Any]]:
    """Load compatible completed generations from an interrupted run.

    Args:
        checkpoint_file: JSONL checkpoint associated with the prediction path.
        questions: Current benchmark records used to reject stale entries.

    Returns:
        Parsed model responses indexed by matching benchmark question ID.
    """
    if not checkpoint_file.exists():
        return {}
    expected = {question.id: question.question for question in questions}
    rows: dict[str, dict[str, Any]] = {}
    with checkpoint_file.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            question_id = str(row.get("question_id", ""))
            if expected.get(question_id) != row.get("question"):
                continue
            raw = row.get("raw")
            if isinstance(raw, dict):
                rows[question_id] = raw
    return rows


def _append_generation_checkpoint(
    checkpoint_file: Path,
    item: dict[str, Any],
) -> None:
    """Persist one completed model response for interruption-safe resumption.

    Args:
        checkpoint_file: JSONL checkpoint associated with the prediction path.
        item: Completed question, retrieval hits, and raw model response.
    """
    question = item["question"]
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "question_id": question.id,
        "question": question.question,
        "raw": item["raw"],
    }
    with checkpoint_file.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
