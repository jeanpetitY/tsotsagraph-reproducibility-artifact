"""Reproducible paired analysis for frozen QA experiment predictions."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence


def _sha256(path: Path) -> str:
    """Return the SHA-256 digest of one artifact.

    Args:
        path: Artifact to hash.

    Returns:
        Lowercase hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-empty JSON objects from a JSONL prediction file.

    Args:
        path: Prediction file to parse.

    Returns:
        Prediction rows in file order.
    """
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected object at {path}:{line_number}.")
            rows.append(row)
    return rows


def _mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean or zero for an empty sequence."""
    return sum(values) / len(values) if values else 0.0


def _quantile(sorted_values: Sequence[float], probability: float) -> float:
    """Compute one linearly interpolated empirical quantile."""
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def _bootstrap_mean_ci(
    values: Sequence[float],
    samples: int,
    seed: int,
) -> list[float]:
    """Estimate a percentile confidence interval for a paired mean.

    Args:
        values: Per-question scores or paired score differences.
        samples: Number of bootstrap resamples.
        seed: Deterministic random seed.

    Returns:
        Lower and upper bounds of the 95% percentile interval.
    """
    if samples < 1:
        raise ValueError("bootstrap samples must be positive.")
    if not values:
        return [0.0, 0.0]
    generator = random.Random(seed)
    size = len(values)
    estimates = sorted(
        sum(values[generator.randrange(size)] for _ in range(size)) / size
        for _ in range(samples)
    )
    return [
        round(_quantile(estimates, 0.025), 6),
        round(_quantile(estimates, 0.975), 6),
    ]


def _condition_seed(seed: int, condition: str, metric: str) -> int:
    """Derive an order-independent bootstrap seed for one analysis."""
    token = f"{seed}:{condition}:{metric}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "big")


def _mcnemar_exact(reference: Sequence[bool], comparator: Sequence[bool]) -> dict[str, Any]:
    """Run the two-sided exact McNemar test on paired correctness.

    Args:
        reference: Correctness indicators for the reference method.
        comparator: Correctness indicators for the compared method.

    Returns:
        Discordant counts and exact two-sided binomial p-value.
    """
    reference_only = sum(r and not c for r, c in zip(reference, comparator, strict=True))
    comparator_only = sum(c and not r for r, c in zip(reference, comparator, strict=True))
    discordant = reference_only + comparator_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(discordant, index)
            for index in range(min(reference_only, comparator_only) + 1)
        ) / (2**discordant)
        p_value = min(1.0, 2 * tail)
    return {
        "reference_correct_comparator_wrong": reference_only,
        "reference_wrong_comparator_correct": comparator_only,
        "discordant_pairs": discordant,
        "p_value": p_value,
    }


def _holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Holm's step-down family-wise error correction."""
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(ordered)
    for rank, (name, p_value) in enumerate(ordered):
        running = max(running, min(1.0, (count - rank) * p_value))
        adjusted[name] = running
    return adjusted


def _metrics(rows: Sequence[dict[str, Any]], samples: int, seed: int, name: str) -> dict[str, Any]:
    """Compute aggregate QA metrics and bootstrap intervals."""
    exact = [float(bool(row["scores"]["answer_exact"])) for row in rows]
    f1 = [float(row["scores"]["answer_f1"]) for row in rows]
    answered = [not bool(row["prediction"].get("abstained", False)) for row in rows]
    has_citations = any("citation_present" in row["scores"] for row in rows)
    citations = [float(bool(row["scores"].get("citation_present", False))) for row in rows]
    citation_validity = [float(row["scores"].get("citation_validity", 0.0)) for row in rows]
    evidence = [
        float(
            bool(
                row["scores"].get(
                    "evidence_present",
                    row["scores"].get("citation_present", False),
                )
            )
        )
        for row in rows
    ]
    provenance = [
        float(
            bool(
                row["scores"].get(
                    "retrieval_provenance_complete",
                    row["scores"].get("provenance_complete", False),
                )
            )
        )
        for row in rows
    ]
    return {
        "question_count": len(rows),
        "accuracy": round(_mean(exact), 6),
        "accuracy_ci95": _bootstrap_mean_ci(
            exact, samples, _condition_seed(seed, name, "accuracy")
        ),
        "macro_f1": round(_mean(f1), 6),
        "macro_f1_ci95": _bootstrap_mean_ci(
            f1, samples, _condition_seed(seed, name, "f1")
        ),
        "coverage": round(_mean([float(value) for value in answered]), 6),
        "evidence_coverage": round(_mean(evidence), 6),
        "citation_coverage": round(_mean(citations), 6) if has_citations else None,
        "citation_validity": (
            round(_mean(citation_validity), 6) if has_citations else None
        ),
        "provenance_completeness": round(_mean(provenance), 6),
        "generation_error_count": sum(
            bool(row["prediction"].get("generation_error")) for row in rows
        ),
    }


def _error_type(row: dict[str, Any]) -> str:
    """Classify one incorrect prediction into an auditable error category."""
    if row["scores"]["answer_exact"]:
        return "correct"
    prediction = row["prediction"]
    if prediction.get("generation_error"):
        return "generation_error"
    if prediction.get("abstained"):
        return "abstention"
    if float(row["scores"].get("answer_f1", 0.0)) > 0:
        return "partial_answer"
    return "incorrect_answer"


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    """Write dictionaries to a stable UTF-8 CSV artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def analyze_qa_results(
    config_file: Path,
    output_dir: Path,
    bootstrap_samples: int = 10_000,
    seed: int = 42,
    release: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze aligned frozen QA predictions and write paper-ready artifacts.

    Args:
        config_file: JSON configuration naming the reference and prediction files.
        output_dir: Destination directory for JSON, CSV, and Markdown reports.
        bootstrap_samples: Number of paired percentile-bootstrap resamples.
        seed: Master seed used to derive deterministic per-comparison seeds.
        release: Optional verified release metadata from the CLI.

    Returns:
        Complete statistical analysis report.
    """
    config = json.loads(config_file.read_text(encoding="utf-8"))
    conditions = config["conditions"]
    reference_name = str(config["reference_condition"])
    loaded: dict[str, dict[str, Any]] = {}
    expected_ids: set[str] | None = None
    for condition in conditions:
        name = str(condition["id"])
        path = Path(condition["predictions"])
        rows = _read_jsonl(path)
        by_id = {str(row["question_id"]): row for row in rows}
        if len(by_id) != len(rows):
            raise ValueError(f"Duplicate question IDs in {path}.")
        identifiers = set(by_id)
        if expected_ids is None:
            expected_ids = identifiers
        elif identifiers != expected_ids:
            raise ValueError(f"Question IDs in {path} do not match other runs.")
        loaded[name] = {
            "label": str(condition["label"]),
            "path": path,
            "sha256": _sha256(path),
            "rows": by_id,
        }
    if reference_name not in loaded:
        raise ValueError(f"Unknown reference condition: {reference_name}")
    question_ids = sorted(expected_ids or set())

    condition_results: dict[str, Any] = {}
    category_rows: list[dict[str, Any]] = []
    for name, run in loaded.items():
        rows = [run["rows"][question_id] for question_id in question_ids]
        condition_results[name] = {
            "label": run["label"],
            "predictions": str(run["path"]),
            "predictions_sha256": run["sha256"],
            **_metrics(rows, bootstrap_samples, seed, name),
        }
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[str(row["gold_category"])].append(row)
        for category, items in sorted(grouped.items()):
            category_rows.append(
                {
                    "condition": name,
                    "category": category,
                    "question_count": len(items),
                    "accuracy": round(
                        _mean([float(bool(item["scores"]["answer_exact"])) for item in items]),
                        6,
                    ),
                    "macro_f1": round(
                        _mean([float(item["scores"]["answer_f1"]) for item in items]),
                        6,
                    ),
                }
            )

    reference_rows = loaded[reference_name]["rows"]
    comparisons: list[dict[str, Any]] = []
    p_values: dict[str, float] = {}
    for name, run in loaded.items():
        if name == reference_name:
            continue
        reference_exact = [
            bool(reference_rows[question_id]["scores"]["answer_exact"])
            for question_id in question_ids
        ]
        comparator_exact = [
            bool(run["rows"][question_id]["scores"]["answer_exact"])
            for question_id in question_ids
        ]
        accuracy_differences = [
            float(reference) - float(comparator)
            for reference, comparator in zip(
                reference_exact, comparator_exact, strict=True
            )
        ]
        f1_differences = [
            float(reference_rows[question_id]["scores"]["answer_f1"])
            - float(run["rows"][question_id]["scores"]["answer_f1"])
            for question_id in question_ids
        ]
        mcnemar = _mcnemar_exact(reference_exact, comparator_exact)
        p_values[name] = float(mcnemar["p_value"])
        comparisons.append(
            {
                "reference": reference_name,
                "comparator": name,
                "accuracy_difference": round(_mean(accuracy_differences), 6),
                "accuracy_difference_ci95": _bootstrap_mean_ci(
                    accuracy_differences,
                    bootstrap_samples,
                    _condition_seed(seed, name, "paired_accuracy"),
                ),
                "macro_f1_difference": round(_mean(f1_differences), 6),
                "macro_f1_difference_ci95": _bootstrap_mean_ci(
                    f1_differences,
                    bootstrap_samples,
                    _condition_seed(seed, name, "paired_f1"),
                ),
                **mcnemar,
            }
        )
    adjusted = _holm_adjust(p_values)
    for comparison in comparisons:
        comparator = str(comparison["comparator"])
        comparison["p_value"] = float(comparison["p_value"])
        comparison["holm_adjusted_p_value"] = adjusted[comparator]
        comparison["significant_at_0_05"] = adjusted[comparator] < 0.05

    reference_errors: list[dict[str, Any]] = []
    error_counts: Counter[str] = Counter()
    for question_id in question_ids:
        row = reference_rows[question_id]
        error_type = _error_type(row)
        if error_type == "correct":
            continue
        error_counts[error_type] += 1
        reference_errors.append(
            {
                "question_id": question_id,
                "category": row["gold_category"],
                "error_type": error_type,
                "question": row["question"],
                "abstention_reason": row["prediction"].get("abstention_reason"),
                "predicted_answer": json.dumps(
                    row["prediction"].get("answer"), ensure_ascii=False
                ),
                "answer_f1": row["scores"].get("answer_f1", 0.0),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": {
            "analysis": "paired_final_test_analysis",
            "config": str(config_file),
            "config_sha256": _sha256(config_file),
            "reference_condition": reference_name,
            "question_count": len(question_ids),
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_seed": seed,
            "confidence_level": 0.95,
            "accuracy_test": "two_sided_exact_mcnemar",
            "multiple_testing_correction": "holm",
        },
        "release": release,
        "conditions": condition_results,
        "pairwise_comparisons": comparisons,
        "reference_error_analysis": {
            "condition": reference_name,
            "error_count": len(reference_errors),
            "by_type": dict(sorted(error_counts.items())),
            "errors": reference_errors,
        },
    }
    report_file = output_dir / "qa-results-analysis.json"
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    condition_csv = [
        {
            "condition": name,
            "label": metrics["label"],
            "accuracy": metrics["accuracy"],
            "accuracy_ci95_low": metrics["accuracy_ci95"][0],
            "accuracy_ci95_high": metrics["accuracy_ci95"][1],
            "macro_f1": metrics["macro_f1"],
            "macro_f1_ci95_low": metrics["macro_f1_ci95"][0],
            "macro_f1_ci95_high": metrics["macro_f1_ci95"][1],
            "coverage": metrics["coverage"],
            "evidence_coverage": metrics["evidence_coverage"],
            "citation_validity": metrics["citation_validity"],
            "provenance_completeness": metrics["provenance_completeness"],
            "generation_error_count": metrics["generation_error_count"],
        }
        for name, metrics in condition_results.items()
    ]
    _write_csv(
        output_dir / "qa-condition-results.csv",
        condition_csv,
        list(condition_csv[0]),
    )
    comparison_csv = [
        {
            **comparison,
            "accuracy_difference_ci95": json.dumps(
                comparison["accuracy_difference_ci95"]
            ),
            "macro_f1_difference_ci95": json.dumps(
                comparison["macro_f1_difference_ci95"]
            ),
        }
        for comparison in comparisons
    ]
    _write_csv(
        output_dir / "qa-pairwise-tests.csv",
        comparison_csv,
        list(comparison_csv[0]),
    )
    _write_csv(
        output_dir / "qa-category-results.csv",
        category_rows,
        ["condition", "category", "question_count", "accuracy", "macro_f1"],
    )
    _write_csv(
        output_dir / "qa-reference-errors.csv",
        reference_errors,
        [
            "question_id",
            "category",
            "error_type",
            "question",
            "abstention_reason",
            "predicted_answer",
            "answer_f1",
        ],
    )
    markdown_lines = [
        "# Final QA Results",
        "",
        "| Condition | Accuracy (95% CI) | Macro-F1 (95% CI) | Coverage | Evidence | Citations | Provenance |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for metrics in condition_results.values():
        citation = metrics["citation_validity"]
        markdown_lines.append(
            "| {label} | {accuracy:.2%} [{accuracy_low:.2%}, {accuracy_high:.2%}] "
            "| {f1:.2%} [{f1_low:.2%}, {f1_high:.2%}] | {coverage:.2%} "
            "| {evidence:.2%} | {citation} | {provenance:.2%} |".format(
                label=metrics["label"],
                accuracy=metrics["accuracy"],
                accuracy_low=metrics["accuracy_ci95"][0],
                accuracy_high=metrics["accuracy_ci95"][1],
                f1=metrics["macro_f1"],
                f1_low=metrics["macro_f1_ci95"][0],
                f1_high=metrics["macro_f1_ci95"][1],
                coverage=metrics["coverage"],
                evidence=metrics["evidence_coverage"],
                citation=(
                    "N/A" if citation is None else f"{float(citation):.2%}"
                ),
                provenance=metrics["provenance_completeness"],
            )
        )
    markdown_lines.extend(
        [
            "",
            "## Paired Comparisons Against Hybrid KAG",
            "",
            "| Comparator | Accuracy difference (95% CI) | Exact McNemar p | Holm-adjusted p | Significant |",
            "|---|---:|---:|---:|:---:|",
        ]
    )
    for comparison in comparisons:
        markdown_lines.append(
            "| {comparator} | {difference:.2%} [{low:.2%}, {high:.2%}] "
            "| {p:.3g} | {adjusted:.3g} | {significant} |".format(
                comparator=comparison["comparator"],
                difference=comparison["accuracy_difference"],
                low=comparison["accuracy_difference_ci95"][0],
                high=comparison["accuracy_difference_ci95"][1],
                p=comparison["p_value"],
                adjusted=comparison["holm_adjusted_p_value"],
                significant="yes" if comparison["significant_at_0_05"] else "no",
            )
        )
    (output_dir / "qa-results-table.md").write_text(
        "\n".join(markdown_lines) + "\n",
        encoding="utf-8",
    )
    return report
