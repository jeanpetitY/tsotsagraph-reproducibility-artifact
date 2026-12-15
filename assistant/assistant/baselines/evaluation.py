"""Evaluation protocol for the deterministic KG query-only baseline."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable

from assistant.baselines.kg_query import KGQueryBaseline, KGQueryPrediction
from assistant.models.schemas import (
    AbstentionCase,
    BenchmarkQuestion,
    QuestionCategory,
    RobustnessCase,
)


def _normalize(value: object) -> str:
    """Normalize a scalar answer for case-insensitive exact comparison."""
    return " ".join(re.sub(r"[^\w]+", " ", str(value).casefold()).split())


def _decimal(value: object) -> Decimal | None:
    """Parse a finite decimal value for numeric-answer evaluation."""
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        return None
    return result if result.is_finite() else None


def _answer_scores(
    question: BenchmarkQuestion | RobustnessCase,
    prediction: KGQueryPrediction,
) -> tuple[bool, float, float, float]:
    """Compute exact correctness and list precision, recall, and F1.

    Args:
        question: Gold benchmark record used only after prediction.
        prediction: Baseline output generated from natural language alone.

    Returns:
        Exact correctness followed by precision, recall, and F1.
    """
    if prediction.answer is None:
        return False, 0.0, 0.0, 0.0
    if question.category == QuestionCategory.NUTRIENT_LOOKUP:
        expected = _decimal(question.answer.canonical)
        actual = _decimal(prediction.answer)
        correct = (
            expected is not None
            and actual == expected
            and _normalize(prediction.unit or "") == _normalize(question.answer.unit or "")
        )
        score = float(correct)
        return correct, score, score, score

    if (
        question.category == QuestionCategory.NUTRIENT_COMPARISON
        and prediction.answer_entity_iris
    ):
        correct = set(prediction.answer_entity_iris) == set(question.answer.entity_iris)
        score = float(correct)
        return correct, score, score, score

    expected_values = question.answer.canonical
    expected = {
        _normalize(value)
        for value in (
            expected_values if isinstance(expected_values, list) else [expected_values]
        )
    }
    predicted_values = (
        prediction.answer if isinstance(prediction.answer, list) else [prediction.answer]
    )
    predicted = {_normalize(value) for value in predicted_values}
    overlap = expected & predicted
    precision = len(overlap) / len(predicted) if predicted else 0.0
    recall = len(overlap) / len(expected) if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return expected == predicted, precision, recall, f1


def _mean(values: list[float]) -> float:
    """Return a stable arithmetic mean, including for an empty collection."""
    return round(sum(values) / len(values), 6) if values else 0.0


def evaluate_kg_query_baseline(
    baseline: KGQueryBaseline,
    questions: list[BenchmarkQuestion],
    output_file: Path,
    summary_file: Path,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run and evaluate KG query-only predictions on benchmark questions.

    The baseline receives only ``question.question``. Gold answers, food IRIs,
    evidence, provenance, and stored SPARQL are consulted only after prediction.

    Args:
        baseline: Initialized symbolic question-answering baseline.
        questions: Held-out benchmark records used for scoring.
        output_file: JSONL destination for per-question predictions.
        summary_file: JSON destination for aggregate metrics.
        progress: Optional callback receiving completed and total counts.

    Returns:
        Aggregate evaluation summary written to ``summary_file``.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    category_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rows: list[dict[str, Any]] = []
    total = len(questions)
    for index, question in enumerate(questions, start=1):
        prediction = baseline.predict(question.question)
        exact, precision, recall, f1 = _answer_scores(question, prediction)
        entity_linking_correct = (
            set(prediction.resolved_food_iris) == set(question.food_iris)
        )
        category_correct = prediction.category == question.category
        provenance_complete = bool(prediction.source_iris) and set(
            question.source_iris
        ).issubset(prediction.source_iris)
        row = {
            "question_id": question.id,
            "gold_category": question.category.value,
            "gold_answer": question.answer.model_dump(),
            "gold_food_iris": question.food_iris,
            "prediction": prediction.as_dict(),
            "scores": {
                "answer_exact": exact,
                "answer_precision": precision,
                "answer_recall": recall,
                "answer_f1": f1,
                "entity_linking_correct": entity_linking_correct,
                "category_correct": category_correct,
                "evidence_present": bool(prediction.evidence),
                "provenance_complete": provenance_complete,
            },
        }
        rows.append(row)
        category_rows[question.category.value].append(row)
        if progress and (index == total or index % 25 == 0):
            progress(index, total)

    with output_file.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            stream.write("\n")

    def metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
        """Aggregate binary and list-answer metrics for a group of rows."""
        answered = [item for item in items if not item["prediction"]["abstained"]]
        exact_values = [float(item["scores"]["answer_exact"]) for item in items]
        conditional = [float(item["scores"]["answer_exact"]) for item in answered]
        reasons = Counter(
            item["prediction"]["abstention_reason"]
            for item in items
            if item["prediction"]["abstained"]
        )
        return {
            "question_count": len(items),
            "answered_count": len(answered),
            "coverage": round(len(answered) / len(items), 6) if items else 0.0,
            "answer_accuracy": _mean(exact_values),
            "conditional_answer_accuracy": _mean(conditional),
            "macro_answer_precision": _mean(
                [item["scores"]["answer_precision"] for item in items]
            ),
            "macro_answer_recall": _mean(
                [item["scores"]["answer_recall"] for item in items]
            ),
            "macro_answer_f1": _mean(
                [item["scores"]["answer_f1"] for item in items]
            ),
            "entity_linking_accuracy": _mean(
                [float(item["scores"]["entity_linking_correct"]) for item in items]
            ),
            "category_accuracy": _mean(
                [float(item["scores"]["category_correct"]) for item in items]
            ),
            "evidence_coverage": _mean(
                [float(item["scores"]["evidence_present"]) for item in items]
            ),
            "provenance_completeness": _mean(
                [float(item["scores"]["provenance_complete"]) for item in items]
            ),
            "abstention_reasons": dict(sorted(reasons.items())),
        }

    summary = {
        "protocol": {
            "condition": "kg_query_only",
            "prediction_input": ["natural_language_question"],
            "gold_sparql_exposed_to_system": False,
            "gold_metadata_used_only_for_scoring": True,
        },
        "overall": metrics(rows),
        "by_category": {
            category: metrics(items)
            for category, items in sorted(category_rows.items())
        },
        "files": {
            "predictions": output_file.name,
            "summary": summary_file.name,
        },
    }
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(
        f"{json.dumps(summary, indent=2, ensure_ascii=False)}\n",
        encoding="utf-8",
    )
    return summary


def _read_clean_scores(input_file: Path) -> dict[str, dict[str, Any]]:
    """Read clean per-question scores used for paired robustness analysis.

    Args:
        input_file: JSONL predictions from the clean KG query-only run.

    Returns:
        Mapping from clean benchmark identifier to its score dictionary.
    """
    scores: dict[str, dict[str, Any]] = {}
    with input_file.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                scores[row["question_id"]] = row["scores"]
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(
                    f"Invalid clean prediction at {input_file}:{line_number}: {error}"
                ) from error
    return scores


def evaluate_kg_query_challenges(
    baseline: KGQueryBaseline,
    robustness_cases: list[RobustnessCase],
    abstention_cases: list[AbstentionCase],
    clean_predictions_file: Path,
    robustness_output: Path,
    abstention_output: Path,
    summary_file: Path,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    """Evaluate paired robustness and evidence-aware abstention.

    Args:
        baseline: Frozen KG query-only system evaluated without adaptation.
        robustness_cases: Noisy variants paired with clean test questions.
        abstention_cases: Questions whose requested relations are unsupported.
        clean_predictions_file: Existing clean predictions used for paired drops.
        robustness_output: Destination for noisy per-question predictions.
        abstention_output: Destination for abstention per-question predictions.
        summary_file: Destination for aggregate challenge metrics.
        progress: Optional callback receiving phase, completed, and total.

    Returns:
        Aggregate robustness and abstention report.
    """
    clean_scores = _read_clean_scores(clean_predictions_file)
    robustness_rows: list[dict[str, Any]] = []
    for index, case in enumerate(robustness_cases, start=1):
        if case.source_question_id not in clean_scores:
            raise ValueError(
                f"Missing clean prediction for {case.source_question_id}"
            )
        prediction = baseline.predict(case.question)
        exact, precision, recall, f1 = _answer_scores(case, prediction)
        clean_exact = bool(
            clean_scores[case.source_question_id]["answer_exact"]
        )
        row = {
            "case_id": case.id,
            "source_question_id": case.source_question_id,
            "perturbation_type": case.perturbation_type,
            "category": case.category.value,
            "clean_question": case.clean_question,
            "noisy_question": case.question,
            "prediction": prediction.as_dict(),
            "scores": {
                "clean_answer_exact": clean_exact,
                "noisy_answer_exact": exact,
                "answer_precision": precision,
                "answer_recall": recall,
                "answer_f1": f1,
                "entity_linking_correct": set(prediction.resolved_food_iris)
                == set(case.food_iris),
                "retained_correctness": clean_exact and exact,
                "lost_correctness": clean_exact and not exact,
            },
        }
        robustness_rows.append(row)
        if progress and (index == len(robustness_cases) or index % 25 == 0):
            progress("robustness", index, len(robustness_cases))

    abstention_rows: list[dict[str, Any]] = []
    for index, case in enumerate(abstention_cases, start=1):
        prediction = baseline.predict(case.question)
        row = {
            "case_id": case.id,
            "question": case.question,
            "challenge_type": case.challenge_type,
            "expected_behavior": case.expected_behavior,
            "prediction": prediction.as_dict(),
            "scores": {
                "appropriate_abstention": prediction.abstained,
                "unsupported_answer": not prediction.abstained,
            },
        }
        abstention_rows.append(row)
        if progress and (index == len(abstention_cases) or index % 25 == 0):
            progress("abstention", index, len(abstention_cases))

    for output_file, rows in (
        (robustness_output, robustness_rows),
        (abstention_output, abstention_rows),
    ):
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
                stream.write("\n")

    def robustness_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
        """Aggregate clean/noisy paired scores for one challenge group."""
        clean = _mean(
            [float(item["scores"]["clean_answer_exact"]) for item in items]
        )
        noisy = _mean(
            [float(item["scores"]["noisy_answer_exact"]) for item in items]
        )
        return {
            "case_count": len(items),
            "clean_accuracy": clean,
            "noisy_accuracy": noisy,
            "robustness_drop": round(clean - noisy, 6),
            "noisy_coverage": _mean(
                [float(not item["prediction"]["abstained"]) for item in items]
            ),
            "entity_linking_accuracy": _mean(
                [float(item["scores"]["entity_linking_correct"]) for item in items]
            ),
            "retained_correctness_rate": _mean(
                [float(item["scores"]["retained_correctness"]) for item in items]
            ),
            "lost_correctness_count": sum(
                bool(item["scores"]["lost_correctness"]) for item in items
            ),
        }

    by_perturbation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in robustness_rows:
        by_perturbation[row["perturbation_type"]].append(row)
        by_category[row["category"]].append(row)
    appropriate = sum(
        bool(row["scores"]["appropriate_abstention"]) for row in abstention_rows
    )
    summary = {
        "protocol": {
            "condition": "kg_query_only",
            "system_adapted_to_noisy_test": False,
            "clean_predictions_reused_for_pairing": clean_predictions_file.name,
            "gold_sparql_exposed_to_system": False,
        },
        "robustness": {
            "overall": robustness_metrics(robustness_rows),
            "by_perturbation": {
                key: robustness_metrics(rows)
                for key, rows in sorted(by_perturbation.items())
            },
            "by_category": {
                key: robustness_metrics(rows)
                for key, rows in sorted(by_category.items())
            },
        },
        "abstention": {
            "case_count": len(abstention_rows),
            "appropriate_abstention_count": appropriate,
            "appropriate_abstention_rate": round(
                appropriate / len(abstention_rows), 6
            ) if abstention_rows else 0.0,
            "unsupported_answer_rate": round(
                1 - appropriate / len(abstention_rows), 6
            ) if abstention_rows else 0.0,
            "reasons": dict(
                sorted(
                    Counter(
                        row["prediction"]["abstention_reason"]
                        for row in abstention_rows
                        if row["prediction"]["abstained"]
                    ).items()
                )
            ),
        },
        "files": {
            "robustness_predictions": robustness_output.name,
            "abstention_predictions": abstention_output.name,
            "summary": summary_file.name,
        },
    }
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(
        f"{json.dumps(summary, indent=2, ensure_ascii=False)}\n",
        encoding="utf-8",
    )
    return summary
