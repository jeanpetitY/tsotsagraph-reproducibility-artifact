import json
from pathlib import Path

from alignment.context.evaluation import evaluate_ranked_rows, load_gold
from alignment.context.reranker import read_feature_rows, rescore_feature_rows
from alignment.context.splits import load_split_subjects


SUPPORTED_OBJECTIVES = {"f1", "mrr", "hits_at_1", "precision", "recall"}


def tune_context_parameters(
    input_file: Path,
    gold_file: Path,
    split_file: Path,
    output_file: Path,
    weight_step: float = 0.10,
    accept_thresholds: tuple[float, ...] = (88, 90, 92, 94, 96, 98),
    margins: tuple[float, ...] = (0, 1, 2, 3, 5),
    objective: str = "f1",
) -> dict[str, object]:
    """Tune context weights and decision thresholds on development data.

    Args:
        input_file: Context feature JSONL produced by ``context-rerank``.
        gold_file: Detailed human-reviewed CSV.
        split_file: Development/test manifest produced by ``context-split``.
        output_file: Destination JSON tuning report.
        weight_step: Simplex grid step for lexical, alias, and context weights.
        accept_thresholds: Candidate automatic-acceptance thresholds to test.
        margins: Candidate top-two score margins to test.
        objective: Primary development metric to maximize.

    Returns:
        Report containing the best overall, contextual, and lexical settings.
    """
    if objective not in SUPPORTED_OBJECTIVES:
        raise ValueError(f"objective must be one of {sorted(SUPPORTED_OBJECTIVES)}")
    weight_grid = _weight_grid(weight_step)
    rows = read_feature_rows(input_file)
    gold = load_gold(gold_file)
    development_subjects = load_split_subjects(split_file, "development")
    context_available_count = sum(bool(row["context_available"]) for row in rows)
    results = []

    for lexical_weight, alias_weight, context_weight in weight_grid:
        for accept_threshold in accept_thresholds:
            for margin in margins:
                ranked = rescore_feature_rows(
                    rows,
                    lexical_weight=lexical_weight,
                    alias_weight=alias_weight,
                    context_weight=context_weight,
                    accept_threshold=accept_threshold,
                    min_margin=margin,
                )
                metrics = evaluate_ranked_rows(
                    ranked,
                    gold,
                    development_subjects,
                )
                results.append(
                    {
                        "parameters": {
                            "lexical_weight": lexical_weight,
                            "alias_weight": alias_weight,
                            "context_weight": context_weight,
                            "accept_threshold": accept_threshold,
                            "min_margin": margin,
                        },
                        "metrics": _compact_metrics(metrics),
                    }
                )

    ranked_results = sorted(
        results,
        key=lambda result: _result_sort_key(result, objective),
        reverse=True,
    )
    contextual = [
        result
        for result in ranked_results
        if context_available_count
        and result["parameters"]["context_weight"] > 0
    ]
    lexical = [
        result
        for result in ranked_results
        if result["parameters"]["lexical_weight"] == 1
        and result["parameters"]["alias_weight"] == 0
        and result["parameters"]["context_weight"] == 0
    ]
    report = {
        "schema_version": 2,
        "input_file": str(input_file),
        "gold_file": str(gold_file),
        "split_file": str(split_file),
        "tuned_partition": "development",
        "objective": objective,
        "configuration_count": len(results),
        "context_available_candidate_count": context_available_count,
        "context_eligible": context_available_count > 0,
        "best_overall": ranked_results[0] if ranked_results else None,
        "best_contextual": contextual[0] if contextual else None,
        "best_lexical": lexical[0] if lexical else None,
        "top_configurations": ranked_results[:10],
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def _weight_grid(step: float) -> list[tuple[float, float, float]]:
    """Generate a normalized three-feature simplex grid.

    Args:
        step: Weight increment that must divide one into integral steps.

    Returns:
        Lexical, alias, and context weight triples summing to one.
    """
    if not 0 < step <= 1:
        raise ValueError("weight_step must be in the interval (0, 1]")
    units = round(1 / step)
    if abs(units * step - 1) > 1e-9:
        raise ValueError("weight_step must divide 1 exactly, for example 0.1 or 0.25")
    weights = []
    for lexical_units in range(1, units + 1):
        for alias_units in range(0, units - lexical_units + 1):
            context_units = units - lexical_units - alias_units
            weights.append(
                (
                    round(lexical_units / units, 6),
                    round(alias_units / units, 6),
                    round(context_units / units, 6),
                )
            )
    return weights


def _compact_metrics(metrics: dict[str, object]) -> dict[str, object]:
    """Select scalar metrics needed for parameter comparison.

    Args:
        metrics: Full evaluation result.

    Returns:
        Compact metric dictionary without entity lists.
    """
    keys = (
        "reviewed_subject_count",
        "evaluable_subject_count",
        "negative_subject_count",
        "prediction_count",
        "correct_prediction_count",
        "precision",
        "recall",
        "f1",
        "coverage",
        "hits_at_1",
        "hits_at_5",
        "mrr",
    )
    return {key: metrics[key] for key in keys}


def _result_sort_key(
    result: dict[str, object],
    objective: str,
) -> tuple[float, ...]:
    """Build a deterministic quality-first ordering for tuning results.

    Args:
        result: Parameter and metric record from one grid configuration.
        objective: Primary metric selected by the experiment.

    Returns:
        Tuple ordered by objective, precision, recall, MRR, and simplicity.
    """
    metrics = result["metrics"]
    parameters = result["parameters"]
    return (
        float(metrics[objective]),
        float(metrics["precision"]),
        float(metrics["recall"]),
        float(metrics["mrr"]),
        float(metrics["coverage"]),
        float(parameters["lexical_weight"]),
        -float(parameters["context_weight"]),
        -float(parameters["min_margin"]),
    )
