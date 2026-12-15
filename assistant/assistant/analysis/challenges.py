"""Paired comparative analysis of frozen QA robustness challenges."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from assistant.analysis.results import (
    _bootstrap_mean_ci,
    _condition_seed,
    _holm_adjust,
    _mcnemar_exact,
    _sha256,
)


def analyze_challenge_results(
    config_file: Path,
    output_dir: Path,
    bootstrap_samples: int = 10_000,
    seed: int = 42,
    release: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare robustness and abstention across frozen QA conditions.

    Args:
        config_file: JSON file naming each condition and challenge artifacts.
        output_dir: Destination for JSON, CSV, and Markdown reports.
        bootstrap_samples: Number of paired percentile-bootstrap samples.
        seed: Deterministic master seed for confidence intervals.
        release: Optional verified graph release metadata.

    Returns:
        Comparative challenge report written beneath ``output_dir``.

    Raises:
        ValueError: If conditions contain different challenge identifiers.
    """
    config = json.loads(config_file.read_text(encoding="utf-8"))
    reference = str(config["reference_condition"])
    loaded: dict[str, dict[str, Any]] = {}
    expected_ids: set[str] | None = None
    for item in config["conditions"]:
        condition = str(item["id"])
        robustness_file = Path(item["robustness_predictions"])
        abstention_file = Path(item["abstention_predictions"])
        summary_file = Path(item["summary"])
        robustness = _read_robustness(robustness_file)
        abstention = _read_abstention(abstention_file)
        identifiers = set(robustness)
        if expected_ids is None:
            expected_ids = identifiers
        elif identifiers != expected_ids:
            raise ValueError(
                f"Robustness identifiers for {condition} differ from other runs."
            )
        loaded[condition] = {
            "label": str(item["label"]),
            "robustness": robustness,
            "abstention": abstention,
            "files": {
                "robustness": str(robustness_file),
                "robustness_sha256": _sha256(robustness_file),
                "abstention": str(abstention_file),
                "abstention_sha256": _sha256(abstention_file),
                "summary": str(summary_file),
                "summary_sha256": _sha256(summary_file),
            },
        }
    if reference not in loaded:
        raise ValueError(f"Unknown reference challenge condition: {reference}")
    identifiers = sorted(expected_ids or set())

    condition_results: dict[str, Any] = {}
    perturbation_rows: list[dict[str, Any]] = []
    for condition, run in loaded.items():
        rows = [run["robustness"][identifier] for identifier in identifiers]
        clean = [float(row["clean_exact"]) for row in rows]
        noisy = [float(row["noisy_exact"]) for row in rows]
        answered = [float(not row["abstained"]) for row in rows]
        appropriate = [
            float(row["appropriate_abstention"])
            for row in run["abstention"].values()
        ]
        condition_results[condition] = {
            "label": run["label"],
            "case_count": len(rows),
            "clean_accuracy": round(_mean(clean), 6),
            "clean_accuracy_ci95": _bootstrap_mean_ci(
                clean,
                bootstrap_samples,
                _condition_seed(seed, condition, "challenge_clean"),
            ),
            "noisy_accuracy": round(_mean(noisy), 6),
            "noisy_accuracy_ci95": _bootstrap_mean_ci(
                noisy,
                bootstrap_samples,
                _condition_seed(seed, condition, "challenge_noisy"),
            ),
            "robustness_drop": round(_mean(clean) - _mean(noisy), 6),
            "noisy_coverage": round(_mean(answered), 6),
            "appropriate_abstention_rate": round(_mean(appropriate), 6),
            "failure_stage_counts": _counts(
                [str(row["failure_stage"]) for row in rows]
            ),
            "files": run["files"],
        }
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[str(row["perturbation_type"])].append(row)
        for perturbation, subset in sorted(grouped.items()):
            perturbation_rows.append(
                {
                    "condition": condition,
                    "perturbation": perturbation,
                    "case_count": len(subset),
                    "clean_accuracy": round(
                        _mean([float(row["clean_exact"]) for row in subset]), 6
                    ),
                    "noisy_accuracy": round(
                        _mean([float(row["noisy_exact"]) for row in subset]), 6
                    ),
                    "coverage": round(
                        _mean([float(not row["abstained"]) for row in subset]), 6
                    ),
                }
            )

    reference_rows = loaded[reference]["robustness"]
    comparisons: list[dict[str, Any]] = []
    p_values: dict[str, float] = {}
    for condition, run in loaded.items():
        if condition == reference:
            continue
        reference_exact = [
            bool(reference_rows[identifier]["noisy_exact"])
            for identifier in identifiers
        ]
        comparator_exact = [
            bool(run["robustness"][identifier]["noisy_exact"])
            for identifier in identifiers
        ]
        differences = [
            float(reference_value) - float(comparator_value)
            for reference_value, comparator_value in zip(
                reference_exact, comparator_exact, strict=True
            )
        ]
        mcnemar = _mcnemar_exact(reference_exact, comparator_exact)
        p_values[condition] = float(mcnemar["p_value"])
        comparisons.append(
            {
                "reference": reference,
                "comparator": condition,
                "noisy_accuracy_difference": round(_mean(differences), 6),
                "difference_ci95": _bootstrap_mean_ci(
                    differences,
                    bootstrap_samples,
                    _condition_seed(seed, condition, "challenge_paired"),
                ),
                **mcnemar,
            }
        )
    adjusted = _holm_adjust(p_values)
    for comparison in comparisons:
        comparator = str(comparison["comparator"])
        comparison["holm_adjusted_p_value"] = adjusted[comparator]
        comparison["significant_at_0_05"] = adjusted[comparator] < 0.05

    report = {
        "protocol": {
            "analysis": "paired_full_pipeline_robustness",
            "config": str(config_file),
            "config_sha256": _sha256(config_file),
            "reference_condition": reference,
            "case_count": len(identifiers),
            "bootstrap_samples": bootstrap_samples,
            "seed": seed,
            "accuracy_test": "two_sided_exact_mcnemar",
            "multiple_testing_correction": "holm",
        },
        "release": release,
        "conditions": condition_results,
        "pairwise_comparisons": comparisons,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "challenge-analysis.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_csv(
        output_dir / "challenge-condition-results.csv",
        [
            {
                "condition": condition,
                "label": metrics["label"],
                "clean_accuracy": metrics["clean_accuracy"],
                "noisy_accuracy": metrics["noisy_accuracy"],
                "robustness_drop": metrics["robustness_drop"],
                "noisy_coverage": metrics["noisy_coverage"],
                "appropriate_abstention_rate": metrics[
                    "appropriate_abstention_rate"
                ],
            }
            for condition, metrics in condition_results.items()
        ],
    )
    _write_csv(output_dir / "challenge-perturbation-results.csv", perturbation_rows)
    _write_csv(
        output_dir / "challenge-pairwise-tests.csv",
        [
            {
                **comparison,
                "difference_ci95": json.dumps(comparison["difference_ci95"]),
            }
            for comparison in comparisons
        ],
    )
    _write_markdown(output_dir / "challenge-results-table.md", condition_results)
    return report


def _read_robustness(path: Path) -> dict[str, dict[str, Any]]:
    """Normalize KG-query or generated-system robustness predictions."""
    normalized: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        identifier = str(row.get("case_id") or row.get("question_id"))
        challenge = row.get("challenge", {})
        scores = row.get("scores", {})
        prediction = row.get("prediction", {})
        normalized[identifier] = {
            "clean_exact": bool(
                challenge.get("clean_answer_exact", scores.get("clean_answer_exact"))
            ),
            "noisy_exact": bool(
                challenge.get("noisy_answer_exact", scores.get("noisy_answer_exact"))
            ),
            "abstained": bool(prediction.get("abstained", False)),
            "perturbation_type": challenge.get(
                "perturbation_type", row.get("perturbation_type")
            ),
            "failure_stage": challenge.get("failure_stage", "not_recorded"),
        }
    return normalized


def _read_abstention(path: Path) -> dict[str, dict[str, Any]]:
    """Normalize KG-query or generated-system unsupported-question outputs."""
    normalized: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        identifier = str(row.get("case_id") or row.get("question_id"))
        challenge = row.get("challenge", {})
        scores = row.get("scores", {})
        normalized[identifier] = {
            "appropriate_abstention": bool(
                challenge.get(
                    "appropriate_abstention",
                    scores.get("appropriate_abstention", False),
                )
            )
        }
    return normalized


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-empty JSON objects from one prediction file."""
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


def _mean(values: list[float]) -> float:
    """Return the arithmetic mean or zero for an empty list."""
    return sum(values) / len(values) if values else 0.0


def _counts(values: list[str]) -> dict[str, int]:
    """Return stable frequency counts for categorical values."""
    return {value: values.count(value) for value in sorted(set(values))}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write one stable CSV table, including when it has no rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as stream:
        if not fields:
            return
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, conditions: dict[str, Any]) -> None:
    """Write a compact paper-facing robustness comparison table."""
    lines = [
        "# Full-Pipeline Robustness Results",
        "",
        "| Condition | Clean accuracy | Noisy accuracy | Drop | Noisy coverage "
        "| Appropriate abstention |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for metrics in conditions.values():
        lines.append(
            "| {label} | {clean:.2%} | {noisy:.2%} | {drop:.2%} | "
            "{coverage:.2%} | {abstention:.2%} |".format(
                label=metrics["label"],
                clean=metrics["clean_accuracy"],
                noisy=metrics["noisy_accuracy"],
                drop=metrics["robustness_drop"],
                coverage=metrics["noisy_coverage"],
                abstention=metrics["appropriate_abstention_rate"],
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
