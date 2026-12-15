"""Shared robustness and abstention evaluation for generated QA systems."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from assistant.models.schemas import (
    AbstentionCase,
    BenchmarkQuestion,
    GoldAnswer,
    QuestionCategory,
    RobustnessCase,
)


def verify_clean_run_configuration(
    summary_file: Path,
    condition: str,
    expected_model: str,
    expected_temperature: float,
    expected_seed: int,
    expected_max_tokens: int,
    expected_thinking: bool | None,
    expected_top_k: int,
    expected_prompt_sha256: str,
    expected_max_graph_evidence: int | None = None,
) -> dict[str, Any]:
    """Verify that a challenge run matches its frozen clean-test condition.

    Args:
        summary_file: Clean test summary containing model and protocol metadata.
        condition: ``semantic_rag`` or ``hybrid_kag``.
        expected_model: Model identifier passed to the challenge command.
        expected_temperature: Frozen decoding temperature.
        expected_seed: Frozen model seed.
        expected_max_tokens: Frozen output-token limit.
        expected_thinking: Frozen model-specific reasoning switch.
        expected_top_k: Frozen semantic retrieval cutoff.
        expected_prompt_sha256: Digest of the system prompt used by the command.
        expected_max_graph_evidence: Frozen KAG evidence cap, when applicable.

    Returns:
        Parsed clean summary after all checks pass.

    Raises:
        ValueError: If metadata is absent or any scientific setting differs.
    """
    data = json.loads(summary_file.read_text(encoding="utf-8"))
    model = data.get("model", {})
    protocol = data.get("protocol", {})
    expected_condition = (
        "semantic_retrieval_plus_llm" if condition == "semantic_rag" else "hybrid_kag"
    )
    checks = {
        "condition": (protocol.get("condition"), expected_condition),
        "model": (model.get("name"), expected_model),
        "temperature": (model.get("temperature"), expected_temperature),
        "seed": (model.get("seed"), expected_seed),
        "max_tokens": (model.get("max_tokens"), expected_max_tokens),
        "thinking": (model.get("thinking"), expected_thinking),
        "top_k": (protocol.get("top_k"), expected_top_k),
        "system_prompt_sha256": (
            model.get("system_prompt_sha256"),
            expected_prompt_sha256,
        ),
    }
    if condition == "hybrid_kag":
        checks["ablation"] = (protocol.get("ablation"), "none")
        checks["max_graph_evidence"] = (
            protocol.get("max_graph_evidence"),
            expected_max_graph_evidence,
        )
    mismatches = {
        key: {"clean": actual, "challenge": expected}
        for key, (actual, expected) in checks.items()
        if actual != expected
    }
    if mismatches:
        raise ValueError(
            "Challenge configuration differs from clean test: "
            + json.dumps(mismatches, ensure_ascii=False, sort_keys=True)
        )
    return data


def robustness_benchmark_questions(
    cases: Sequence[RobustnessCase],
) -> list[BenchmarkQuestion]:
    """Convert paired perturbations to the regular evaluator input schema.

    Args:
        cases: Frozen noisy questions with their hidden clean-question gold data.

    Returns:
        Benchmark-compatible records whose identifiers remain challenge IDs.
    """
    return [
        BenchmarkQuestion(
            id=case.id,
            question=case.question,
            category=case.category,
            difficulty="moderate",
            origin="graph-derived",
            split="test",
            answer=case.answer,
            sparql=case.sparql,
            supporting_triples=case.supporting_triples,
            source_iris=case.source_iris,
            food_iris=case.food_iris,
        )
        for case in cases
    ]


def abstention_benchmark_questions(
    cases: Sequence[AbstentionCase],
) -> list[BenchmarkQuestion]:
    """Convert unsupported questions for inference through regular evaluators.

    Gold answer fields are inert placeholders: challenge scoring considers only
    whether the final system abstains. The systems still receive only natural
    question text and retrieved or graph evidence, exactly as in their clean
    benchmark runs.

    Args:
        cases: Frozen unsupported-relation questions.

    Returns:
        Benchmark-compatible records used only to invoke frozen systems.
    """
    return [
        BenchmarkQuestion(
            id=case.id,
            question=case.question,
            category=QuestionCategory.CULTURAL_CONTEXT,
            difficulty="complex",
            origin="graph-derived",
            split="test",
            answer=GoldAnswer(canonical=[]),
            sparql="ASK WHERE { FILTER(false) }",
            supporting_triples=["# No supporting triple: unsupported relation."],
            source_iris=case.source_iris,
            food_iris=case.food_iris,
        )
        for case in cases
    ]


def summarize_generated_challenges(
    condition: str,
    robustness_cases: Sequence[RobustnessCase],
    abstention_cases: Sequence[AbstentionCase],
    clean_predictions_file: Path,
    robustness_predictions_file: Path,
    abstention_predictions_file: Path,
    summary_file: Path,
) -> dict[str, Any]:
    """Annotate and aggregate frozen generated-system challenge predictions.

    Args:
        condition: Either ``semantic_rag`` or ``hybrid_kag``.
        robustness_cases: Paired noisy questions used for answer scoring.
        abstention_cases: Unsupported questions expected to trigger abstention.
        clean_predictions_file: Corresponding frozen clean-test predictions.
        robustness_predictions_file: Generated predictions on noisy questions.
        abstention_predictions_file: Generated predictions on unsupported questions.
        summary_file: Destination for the combined challenge report.

    Returns:
        Combined clean-to-noisy, failure-stage, and abstention metrics.

    Raises:
        ValueError: If condition or prediction identifiers are invalid.
    """
    if condition not in {"semantic_rag", "hybrid_kag"}:
        raise ValueError(f"Unsupported generated challenge condition: {condition}")

    clean_rows = _read_rows(clean_predictions_file)
    robustness_rows = _read_rows(robustness_predictions_file)
    abstention_rows = _read_rows(abstention_predictions_file)
    expected_robustness = {case.id for case in robustness_cases}
    expected_abstention = {case.id for case in abstention_cases}
    if set(robustness_rows) != expected_robustness:
        raise ValueError("Robustness prediction identifiers do not match challenges.")
    if set(abstention_rows) != expected_abstention:
        raise ValueError("Abstention prediction identifiers do not match challenges.")

    evaluated: list[dict[str, Any]] = []
    for case in robustness_cases:
        if case.source_question_id not in clean_rows:
            raise ValueError(
                f"Missing clean prediction for {case.source_question_id}"
            )
        row = robustness_rows[case.id]
        clean_exact = bool(
            clean_rows[case.source_question_id].get("scores", {}).get(
                "answer_exact", False
            )
        )
        noisy_exact = bool(row.get("scores", {}).get("answer_exact", False))
        failure_stage = _failure_stage(condition, row, case)
        row["challenge"] = {
            "source_question_id": case.source_question_id,
            "perturbation_type": case.perturbation_type,
            "expected_food_iris": case.food_iris,
            "clean_answer_exact": clean_exact,
            "noisy_answer_exact": noisy_exact,
            "retained_correctness": clean_exact and noisy_exact,
            "lost_correctness": clean_exact and not noisy_exact,
            "failure_stage": failure_stage,
        }
        evaluated.append(row)

    abstained_count = 0
    unsupported_count = 0
    evaluated_abstention: list[dict[str, Any]] = []
    for case in abstention_cases:
        row = abstention_rows[case.id]
        abstained = bool(row.get("prediction", {}).get("abstained", False))
        abstained_count += int(abstained)
        unsupported_count += int(not abstained)
        row["challenge"] = {
            "challenge_type": case.challenge_type,
            "expected_behavior": case.expected_behavior,
            "appropriate_abstention": abstained,
            "unsupported_answer": not abstained,
        }
        evaluated_abstention.append(row)

    _write_rows(robustness_predictions_file, evaluated)
    _write_rows(abstention_predictions_file, evaluated_abstention)

    by_perturbation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evaluated:
        by_perturbation[row["challenge"]["perturbation_type"]].append(row)
        by_category[str(row.get("gold_category", "unknown"))].append(row)

    summary = {
        "protocol": {
            "condition": condition,
            "system_adapted_to_noisy_test": False,
            "same_configuration_as_clean_test": True,
            "gold_sparql_exposed_to_system": False,
            "failure_attribution_policy": "earliest_failed_stage",
        },
        "robustness": {
            "overall": _robustness_metrics(evaluated),
            "by_perturbation": {
                key: _robustness_metrics(rows)
                for key, rows in sorted(by_perturbation.items())
            },
            "by_category": {
                key: _robustness_metrics(rows)
                for key, rows in sorted(by_category.items())
            },
            "failure_stage_counts": dict(
                sorted(
                    Counter(
                        row["challenge"]["failure_stage"] for row in evaluated
                    ).items()
                )
            ),
        },
        "abstention": {
            "case_count": len(evaluated_abstention),
            "appropriate_abstention_count": abstained_count,
            "appropriate_abstention_rate": _ratio(
                abstained_count, len(evaluated_abstention)
            ),
            "unsupported_answer_count": unsupported_count,
            "unsupported_answer_rate": _ratio(
                unsupported_count, len(evaluated_abstention)
            ),
        },
        "files": {
            "clean_predictions": str(clean_predictions_file),
            "robustness_predictions": str(robustness_predictions_file),
            "abstention_predictions": str(abstention_predictions_file),
            "summary": str(summary_file),
        },
    }
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def _failure_stage(
    condition: str,
    row: dict[str, Any],
    case: RobustnessCase,
) -> str:
    """Return the earliest observable failed stage for one noisy prediction."""
    expected = set(case.food_iris)
    prediction = row.get("prediction", {})
    scores = row.get("scores", {})
    if condition == "semantic_rag":
        retrieved = {
            str(hit.get("payload", {}).get("food_iri") or "")
            for hit in row.get("retrieval", [])
        }
        if not expected.issubset(retrieved):
            return "semantic_retrieval"
        if prediction.get("generation_error"):
            return "llm_generation"
        predicted_foods = set(prediction.get("food_iris", []))
        if predicted_foods and predicted_foods != expected:
            return "entity_resolution"
        if prediction.get("abstained"):
            return "llm_abstention"
        if not scores.get("answer_exact"):
            return "answer_generation"
        return "success"

    semantic_candidates = set(row.get("semantic_candidates", []))
    if not expected.issubset(semantic_candidates):
        return "semantic_retrieval"
    graph_prediction = row.get("graph_prediction", {})
    if set(graph_prediction.get("resolved_food_iris", [])) != expected:
        return "entity_resolution"
    if graph_prediction.get("category") != case.category.value:
        return "intent_classification"
    if not graph_prediction.get("generated_sparql"):
        return "query_construction"
    if not scores.get("kg_answer_exact"):
        return "graph_execution"
    if prediction.get("generation_error"):
        return "llm_generation"
    if prediction.get("abstained"):
        return "llm_abstention"
    if not scores.get("answer_exact"):
        return "verbalization"
    return "success"


def _robustness_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate paired clean/noisy metrics for one challenge subset."""
    clean = sum(bool(row["challenge"]["clean_answer_exact"]) for row in rows)
    noisy = sum(bool(row["challenge"]["noisy_answer_exact"]) for row in rows)
    retained = sum(bool(row["challenge"]["retained_correctness"]) for row in rows)
    lost = sum(bool(row["challenge"]["lost_correctness"]) for row in rows)
    return {
        "case_count": len(rows),
        "clean_accuracy": _ratio(clean, len(rows)),
        "noisy_accuracy": _ratio(noisy, len(rows)),
        "robustness_drop": round(
            _ratio(clean, len(rows)) - _ratio(noisy, len(rows)), 6
        ),
        "noisy_coverage": _ratio(
            sum(not row.get("prediction", {}).get("abstained", False) for row in rows),
            len(rows),
        ),
        "retained_correctness_rate": _ratio(retained, len(rows)),
        "lost_correctness_count": lost,
    }


def _read_rows(path: Path) -> dict[str, dict[str, Any]]:
    """Read prediction rows keyed by their unique question identifier."""
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                question_id = str(row["question_id"])
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(f"Invalid prediction at {path}:{line_number}") from error
            if question_id in rows:
                raise ValueError(f"Duplicate prediction identifier: {question_id}")
            rows[question_id] = row
    return rows


def _write_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write enriched challenge rows in deterministic JSONL form."""
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _ratio(numerator: int, denominator: int) -> float:
    """Return one rounded ratio while handling an empty denominator."""
    return round(numerator / denominator, 6) if denominator else 0.0
