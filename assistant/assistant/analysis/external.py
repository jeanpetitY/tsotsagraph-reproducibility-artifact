"""Paired statistical analysis for the independent external QA benchmark."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

from assistant.analysis.results import (
    _bootstrap_mean_ci,
    _condition_seed,
    _holm_adjust,
    _mcnemar_exact,
    _read_jsonl,
    _sha256,
)


ScoreSelector = Callable[[dict[str, Any]], float | bool | None]


def _always_abstain_rows(
    rows: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build a deterministic always-abstain control from frozen gold metadata.

    Args:
        rows: Prediction rows from any complete condition, keyed by question ID.

    Returns:
        Synthetic prediction rows that abstain on every question while
        preserving the benchmark identifiers and gold metadata.
    """
    control: dict[str, dict[str, Any]] = {}
    for question_id, source in rows.items():
        status = str(source["gold_status"])
        answer_scorable = status in {"answerable", "partially_answerable"}
        control[question_id] = {
            **source,
            "prediction": {
                "answer": [],
                "decision": "abstain",
                "abstained": True,
                "reason": "always_abstain_control",
            },
            "scores": {
                "decision": "abstain",
                "expected_decision": (
                    "answer"
                    if status in {"answerable", "partially_answerable"}
                    else "clarify" if status == "ambiguous" else "abstain"
                ),
                "behavior_scorable": True,
                "behavior_correct": status == "unsupported",
                "answer_scorable": answer_scorable,
                "answer_exact": False,
                "answer_precision": 0.0 if answer_scorable else None,
                "answer_recall": 0.0 if answer_scorable else None,
                "answer_f1": 0.0 if answer_scorable else None,
                "unit_correct": False if answer_scorable else None,
                "correct_grounded_abstention": (
                    True if status == "unsupported" else None
                ),
                "correct_clarification": (
                    False if status == "ambiguous" else None
                ),
            },
        }
    return control


def _mean(values: Sequence[float]) -> float | None:
    """Return a rounded mean, or ``None`` for an empty metric domain."""
    return round(sum(values) / len(values), 6) if values else None


def _metric(
    rows: Sequence[dict[str, Any]],
    selector: ScoreSelector,
    samples: int,
    seed: int,
    name: str,
) -> dict[str, Any]:
    """Compute a mean and bootstrap interval over its valid question subset."""
    values = [float(value) for row in rows if (value := selector(row)) is not None]
    return {
        "question_count": len(values),
        "value": _mean(values),
        "ci95": (
            _bootstrap_mean_ci(values, samples, _condition_seed(seed, name, "ci"))
            if values
            else None
        ),
    }


def _condition_metrics(
    rows: Sequence[dict[str, Any]],
    samples: int,
    seed: int,
    name: str,
) -> dict[str, Any]:
    """Compute answerability-aware metrics for one frozen condition."""
    status_behavior: dict[str, float] = {}
    for status in sorted({str(row["gold_status"]) for row in rows}):
        values = [
            float(row["scores"]["behavior_correct"])
            for row in rows
            if row["gold_status"] == status
            and row["scores"]["behavior_scorable"]
        ]
        if values:
            status_behavior[status] = sum(values) / len(values)
    return {
        "question_count": len(rows),
        "behavior_accuracy": _metric(
            rows,
            lambda row: (
                bool(row["scores"]["behavior_correct"])
                if row["scores"]["behavior_scorable"]
                else None
            ),
            samples,
            seed,
            f"{name}:behavior",
        ),
        "macro_status_behavior_accuracy": _mean(list(status_behavior.values())),
        "supported_answer_coverage": _metric(
            rows,
            lambda row: (
                row["scores"]["decision"] == "answer"
                if row["scores"]["answer_scorable"]
                else None
            ),
            samples,
            seed,
            f"{name}:coverage",
        ),
        "supported_answer_exact_accuracy": _metric(
            rows,
            lambda row: (
                bool(row["scores"]["answer_exact"])
                if row["scores"]["answer_scorable"]
                else None
            ),
            samples,
            seed,
            f"{name}:exact",
        ),
        "supported_macro_f1": _metric(
            rows,
            lambda row: row["scores"]["answer_f1"],
            samples,
            seed,
            f"{name}:f1",
        ),
        "grounded_abstention_accuracy": _metric(
            rows,
            lambda row: row["scores"]["correct_grounded_abstention"],
            samples,
            seed,
            f"{name}:abstention",
        ),
        "clarification_accuracy": _metric(
            rows,
            lambda row: row["scores"]["correct_clarification"],
            samples,
            seed,
            f"{name}:clarification",
        ),
        "decision_counts": dict(
            sorted(Counter(row["scores"]["decision"] for row in rows).items())
        ),
    }


def _paired_binary(
    reference: dict[str, dict[str, Any]],
    comparator: dict[str, dict[str, Any]],
    selector: ScoreSelector,
    samples: int,
    seed: int,
    name: str,
) -> dict[str, Any] | None:
    """Compare one binary metric on the intersection of valid paired rows."""
    pairs = [
        (bool(reference_value), bool(comparator_value))
        for question_id in sorted(reference)
        if (reference_value := selector(reference[question_id])) is not None
        and (comparator_value := selector(comparator[question_id])) is not None
    ]
    if not pairs:
        return None
    reference_values = [pair[0] for pair in pairs]
    comparator_values = [pair[1] for pair in pairs]
    differences = [
        float(reference_value) - float(comparator_value)
        for reference_value, comparator_value in pairs
    ]
    return {
        "question_count": len(pairs),
        "difference": round(sum(differences) / len(differences), 6),
        "difference_ci95": _bootstrap_mean_ci(
            differences,
            samples,
            _condition_seed(seed, name, "difference"),
        ),
        **_mcnemar_exact(reference_values, comparator_values),
    }


def _paired_f1(
    reference: dict[str, dict[str, Any]],
    comparator: dict[str, dict[str, Any]],
    samples: int,
    seed: int,
    name: str,
) -> dict[str, Any]:
    """Compare supported-answer F1 on aligned question identifiers."""
    differences = [
        float(reference[question_id]["scores"]["answer_f1"])
        - float(comparator[question_id]["scores"]["answer_f1"])
        for question_id in sorted(reference)
        if reference[question_id]["scores"]["answer_scorable"]
        and comparator[question_id]["scores"]["answer_scorable"]
    ]
    return {
        "question_count": len(differences),
        "difference": round(sum(differences) / len(differences), 6),
        "difference_ci95": _bootstrap_mean_ci(
            differences,
            samples,
            _condition_seed(seed, name, "f1_difference"),
        ),
    }


def _error_type(row: dict[str, Any]) -> str | None:
    """Assign one reference-system failure to an answerability-aware type."""
    status = str(row["gold_status"])
    decision = str(row["scores"]["decision"])
    if status in {"answerable", "partially_answerable"}:
        if decision != "answer":
            return f"supported_{decision}"
        if row["scores"]["answer_exact"]:
            return None
        if float(row["scores"]["answer_f1"] or 0.0) > 0:
            return "supported_partial_answer"
        return "supported_incorrect_answer"
    if row["scores"]["behavior_correct"]:
        return None
    if status == "unsupported":
        return f"unsupported_{decision}"
    return f"ambiguous_{decision}"


def _write_csv(
    path: Path,
    rows: Sequence[dict[str, Any]],
    fields: Sequence[str] | None = None,
) -> None:
    """Write a stable CSV, optionally retaining a header for empty data."""
    if not rows and fields is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(fields or rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def analyze_external_qa_results(
    config_file: Path,
    output_dir: Path,
    bootstrap_samples: int = 10_000,
    seed: int = 42,
    release: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze frozen external-QA predictions without rerunning any system.

    Args:
        config_file: Condition labels, prediction paths, and reference system.
        output_dir: Destination for JSON, CSV, and Markdown artifacts.
        bootstrap_samples: Number of deterministic percentile-bootstrap samples.
        seed: Master random seed used for all derived bootstrap streams.
        release: Optional verified TSOTSAGraph release metadata.

    Returns:
        Full condition metrics, paired tests, and reference error analysis.
    """
    config = json.loads(config_file.read_text(encoding="utf-8"))
    loaded: dict[str, dict[str, Any]] = {}
    expected_ids: set[str] | None = None
    gold_signature: dict[str, tuple[str, str]] | None = None
    for condition in config["conditions"]:
        name = str(condition["id"])
        if condition.get("synthetic"):
            continue
        path = Path(condition["predictions"])
        rows = _read_jsonl(path)
        by_id = {str(row["question_id"]): row for row in rows}
        if len(by_id) != len(rows):
            raise ValueError(f"Duplicate question IDs in {path}.")
        identifiers = set(by_id)
        signature = {
            question_id: (
                str(row["gold_status"]),
                str(row["gold_category"]),
            )
            for question_id, row in by_id.items()
        }
        if expected_ids is None:
            expected_ids = identifiers
            gold_signature = signature
        elif identifiers != expected_ids or signature != gold_signature:
            raise ValueError(f"Question IDs or gold metadata differ in {path}.")
        loaded[name] = {
            "label": str(condition["label"]),
            "grounded": bool(condition["grounded"]),
            "path": path,
            "sha256": _sha256(path),
            "rows": by_id,
        }
    for condition in config["conditions"]:
        if condition.get("synthetic") != "always-abstain":
            continue
        if not loaded:
            raise ValueError("The always-abstain control requires one real condition.")
        template_rows = next(iter(loaded.values()))["rows"]
        name = str(condition["id"])
        loaded[name] = {
            "label": str(condition["label"]),
            "grounded": True,
            "path": "synthetic:always-abstain",
            "sha256": None,
            "rows": _always_abstain_rows(template_rows),
        }
    reference_name = str(config["reference_condition"])
    if reference_name not in loaded:
        raise ValueError(f"Unknown reference condition: {reference_name}")
    question_ids = sorted(expected_ids or set())

    conditions: dict[str, Any] = {}
    category_rows: list[dict[str, Any]] = []
    for name, run in loaded.items():
        rows = [run["rows"][question_id] for question_id in question_ids]
        conditions[name] = {
            "label": run["label"],
            "grounded": run["grounded"],
            "predictions": str(run["path"]),
            "predictions_sha256": run["sha256"],
            **_condition_metrics(rows, bootstrap_samples, seed, name),
        }
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[str(row["gold_category"])].append(row)
        for category, items in sorted(grouped.items()):
            supported = [item for item in items if item["scores"]["answer_scorable"]]
            category_rows.append(
                {
                    "condition": name,
                    "category": category,
                    "question_count": len(items),
                    "supported_count": len(supported),
                    "supported_exact": _mean(
                        [float(item["scores"]["answer_exact"]) for item in supported]
                    ),
                    "supported_f1": _mean(
                        [float(item["scores"]["answer_f1"]) for item in supported]
                    ),
                }
            )

    selectors: dict[str, ScoreSelector] = {
        "behavior": lambda row: (
            bool(row["scores"]["behavior_correct"])
            if row["scores"]["behavior_scorable"]
            else None
        ),
        "supported_exact": lambda row: (
            bool(row["scores"]["answer_exact"])
            if row["scores"]["answer_scorable"]
            else None
        ),
        "grounded_abstention": lambda row: row["scores"][
            "correct_grounded_abstention"
        ],
        "clarification": lambda row: row["scores"]["correct_clarification"],
    }
    reference_rows = loaded[reference_name]["rows"]
    comparisons: list[dict[str, Any]] = []
    p_value_families: dict[str, dict[str, float]] = defaultdict(dict)
    for name, run in loaded.items():
        if name == reference_name:
            continue
        metrics: dict[str, Any] = {}
        for metric_name, selector in selectors.items():
            result = _paired_binary(
                reference_rows,
                run["rows"],
                selector,
                bootstrap_samples,
                seed,
                f"{reference_name}:{name}:{metric_name}",
            )
            metrics[metric_name] = result
            if result is not None:
                p_value_families[metric_name][name] = float(result["p_value"])
        metrics["supported_f1"] = _paired_f1(
            reference_rows,
            run["rows"],
            bootstrap_samples,
            seed,
            f"{reference_name}:{name}",
        )
        comparisons.append(
            {"reference": reference_name, "comparator": name, "metrics": metrics}
        )
    adjusted = {
        metric_name: _holm_adjust(p_values)
        for metric_name, p_values in p_value_families.items()
    }
    for comparison in comparisons:
        comparator = str(comparison["comparator"])
        for metric_name, result in comparison["metrics"].items():
            if result is None or "p_value" not in result:
                continue
            result["holm_adjusted_p_value"] = adjusted[metric_name][comparator]
            result["significant_at_0_05"] = (
                result["holm_adjusted_p_value"] < 0.05
            )

    errors: list[dict[str, Any]] = []
    error_counts: Counter[str] = Counter()
    for question_id in question_ids:
        row = reference_rows[question_id]
        error_type = _error_type(row)
        if error_type is None:
            continue
        error_counts[error_type] += 1
        errors.append(
            {
                "question_id": question_id,
                "status": row["gold_status"],
                "category": row["gold_category"],
                "error_type": error_type,
                "decision": row["scores"]["decision"],
                "question": row["question"],
                "reason": row["prediction"].get("reason"),
                "predicted_answer": json.dumps(
                    row["prediction"].get("answer"), ensure_ascii=False
                ),
                "answer_f1": row["scores"].get("answer_f1"),
            }
        )

    report = {
        "protocol": {
            "analysis": "independent_external_qa_paired_test_analysis_v1",
            "config": str(config_file),
            "config_sha256": _sha256(config_file),
            "reference_condition": reference_name,
            "question_count": len(question_ids),
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_seed": seed,
            "confidence_level": 0.95,
            "binary_test": "two_sided_exact_mcnemar",
            "multiple_testing_correction": "holm_within_metric_family",
        },
        "release": release,
        "conditions": conditions,
        "pairwise_comparisons": comparisons,
        "reference_error_analysis": {
            "condition": reference_name,
            "error_count": len(errors),
            "by_type": dict(sorted(error_counts.items())),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "external-qa-analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    condition_rows = [
        {
            "condition": name,
            "label": metrics["label"],
            "behavior_accuracy": metrics["behavior_accuracy"]["value"],
            "behavior_ci95_low": metrics["behavior_accuracy"]["ci95"][0],
            "behavior_ci95_high": metrics["behavior_accuracy"]["ci95"][1],
            "macro_status_behavior_accuracy": metrics[
                "macro_status_behavior_accuracy"
            ],
            "supported_coverage": metrics["supported_answer_coverage"]["value"],
            "supported_exact": metrics["supported_answer_exact_accuracy"]["value"],
            "supported_exact_ci95_low": metrics[
                "supported_answer_exact_accuracy"
            ]["ci95"][0],
            "supported_exact_ci95_high": metrics[
                "supported_answer_exact_accuracy"
            ]["ci95"][1],
            "supported_f1": metrics["supported_macro_f1"]["value"],
            "supported_f1_ci95_low": metrics["supported_macro_f1"]["ci95"][0],
            "supported_f1_ci95_high": metrics["supported_macro_f1"]["ci95"][1],
            "grounded_abstention": metrics["grounded_abstention_accuracy"]["value"],
            "clarification": metrics["clarification_accuracy"]["value"],
        }
        for name, metrics in conditions.items()
    ]
    _write_csv(output_dir / "external-qa-condition-results.csv", condition_rows)
    pairwise_rows: list[dict[str, Any]] = []
    for comparison in comparisons:
        for metric_name, result in comparison["metrics"].items():
            if result is None:
                continue
            pairwise_rows.append(
                {
                    "reference": comparison["reference"],
                    "comparator": comparison["comparator"],
                    "metric": metric_name,
                    "question_count": result["question_count"],
                    "difference": result["difference"],
                    "difference_ci95_low": result["difference_ci95"][0],
                    "difference_ci95_high": result["difference_ci95"][1],
                    "mcnemar_p_value": result.get("p_value"),
                    "holm_adjusted_p_value": result.get(
                        "holm_adjusted_p_value"
                    ),
                    "significant_at_0_05": result.get("significant_at_0_05"),
                }
            )
    _write_csv(output_dir / "external-qa-pairwise-tests.csv", pairwise_rows)
    _write_csv(output_dir / "external-qa-category-results.csv", category_rows)
    _write_csv(
        output_dir / "external-qa-reference-errors.csv",
        errors,
        [
            "question_id",
            "status",
            "category",
            "error_type",
            "decision",
            "question",
            "reason",
            "predicted_answer",
            "answer_f1",
        ],
    )

    total_question_count = report["protocol"]["question_count"]
    ungrounded_metrics = conditions.get("llm_only") or next(
        (metrics for metrics in conditions.values() if not metrics["grounded"]),
        None,
    )
    domain_note = (
        "Grounded-system behavior is computed on all "
        f"{total_question_count} questions."
    )
    if ungrounded_metrics is not None:
        llm_behavior_count = ungrounded_metrics["behavior_accuracy"][
            "question_count"
        ]
        domain_note = (
            "LLM-only behavior is computed on the "
            f"{llm_behavior_count} non-unsupported questions; grounded-system "
            f"behavior is computed on all {total_question_count} questions. "
            "These behavior and macro-status values are therefore not directly "
            "comparable without the paired common-subset analysis below."
        )
    markdown = [
        "# Independent External QA Test Results",
        "",
        domain_note,
        "",
        "| Condition | Behavior (95% CI) | Macro status | Supported coverage | Supported exact (95% CI) | Supported F1 (95% CI) | Abstention | Clarification |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for metrics in conditions.values():
        value = lambda key: metrics[key]["value"]
        markdown.append(
            "| {label} | {behavior} | {macro} | {coverage} | {exact} | {f1} | {abstention} | {clarification} |".format(
                label=metrics["label"],
                behavior=_format_metric_ci(metrics["behavior_accuracy"]),
                macro=_format_metric(metrics["macro_status_behavior_accuracy"]),
                coverage=_format_metric(value("supported_answer_coverage")),
                exact=_format_metric_ci(metrics["supported_answer_exact_accuracy"]),
                f1=_format_metric_ci(metrics["supported_macro_f1"]),
                abstention=_format_metric(value("grounded_abstention_accuracy")),
                clarification=_format_metric(value("clarification_accuracy")),
            )
        )
    markdown.extend(
        [
            "",
            "## Paired Comparisons Against Hybrid KAG",
            "",
            "| Comparator | Metric | N | Difference (95% CI) | Holm-adjusted p | Significant |",
            "|---|---|---:|---:|---:|:---:|",
        ]
    )
    for row in pairwise_rows:
        markdown.append(
            "| {comparator} | {metric} | {count} | {difference:.3f} [{low:.3f}, {high:.3f}] | {p} | {significant} |".format(
                comparator=row["comparator"],
                metric=row["metric"],
                count=row["question_count"],
                difference=row["difference"],
                low=row["difference_ci95_low"],
                high=row["difference_ci95_high"],
                p=(
                    "N/A"
                    if row["holm_adjusted_p_value"] is None
                    else f"{float(row['holm_adjusted_p_value']):.3g}"
                ),
                significant=(
                    "N/A"
                    if row["significant_at_0_05"] is None
                    else "yes" if row["significant_at_0_05"] else "no"
                ),
            )
        )
    markdown.extend(["", "## Reference Error Analysis", ""])
    for error_type, count in sorted(error_counts.items()):
        markdown.append(f"- `{error_type}`: {count}")
    (output_dir / "external-qa-results.md").write_text(
        "\n".join(markdown) + "\n",
        encoding="utf-8",
    )
    return report


def _format_metric(value: float | None) -> str:
    """Format a metric for the generated Markdown table."""
    return "N/A" if value is None else f"{value:.3f}"


def _format_metric_ci(metric: dict[str, Any]) -> str:
    """Format one metric and its confidence interval for Markdown."""
    value = metric["value"]
    interval = metric["ci95"]
    if value is None or interval is None:
        return "N/A"
    return f"{value:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"
