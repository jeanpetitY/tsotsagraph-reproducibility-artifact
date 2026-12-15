"""Evaluate the three preregistered supported-human QA contrasts.

This script corrects an orchestration mismatch in the original aggregate
analysis configuration: that configuration compared every condition with the
hybrid system, whereas the frozen protocol specifies three named contrasts.
Predictions and per-question scores are consumed unchanged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Sequence


CONTRASTS = (
    ("H1", "hybrid_kag", "semantic_rag", "greater"),
    ("H2", "kg_query_only", "llm_only", "greater"),
    ("H3", "hybrid_kag", "kg_query_only", "two_sided"),
)


def _read_predictions(path: Path) -> dict[str, dict[str, Any]]:
    """Read one JSONL prediction file indexed by question identifier.

    Args:
        path: JSONL file containing frozen per-question predictions and scores.

    Returns:
        Mapping from question identifier to its prediction row.
    """
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            question_id = str(row["question_id"])
            if question_id in rows:
                raise ValueError(f"Duplicate question ID at {path}:{line_number}.")
            rows[question_id] = row
    return rows


def _quantile(values: Sequence[float], probability: float) -> float:
    """Return a linearly interpolated empirical quantile."""
    position = (len(values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def _bootstrap_ci(values: Sequence[float], samples: int, seed: int) -> list[float]:
    """Compute a paired percentile-bootstrap interval for a mean difference."""
    generator = random.Random(seed)
    size = len(values)
    estimates = sorted(
        sum(values[generator.randrange(size)] for _ in range(size)) / size
        for _ in range(samples)
    )
    return [round(_quantile(estimates, 0.025), 6), round(_quantile(estimates, 0.975), 6)]


def _mcnemar_exact(reference: Sequence[bool], comparator: Sequence[bool]) -> dict[str, Any]:
    """Compute the two-sided exact McNemar test for paired correctness."""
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
    """Apply Holm's step-down correction to the confirmatory test family."""
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(ordered)
    for rank, (name, p_value) in enumerate(ordered):
        running = max(running, min(1.0, (count - rank) * p_value))
        adjusted[name] = running
    return adjusted


def evaluate(
    inputs: dict[str, Path],
    output_dir: Path,
    bootstrap_samples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate the frozen H1--H3 contrasts and write reproducible reports.

    Args:
        inputs: Prediction file for each condition referenced by the contrasts.
        output_dir: Directory receiving JSON and CSV reports.
        bootstrap_samples: Number of paired bootstrap resamples.
        seed: Master random seed for deterministic confidence intervals.

    Returns:
        Complete confirmatory-analysis report.
    """
    runs = {name: _read_predictions(path) for name, path in inputs.items()}
    identifier_sets = {frozenset(rows) for rows in runs.values()}
    if len(identifier_sets) != 1:
        raise ValueError("Prediction files do not contain identical question IDs.")
    question_ids = sorted(next(iter(identifier_sets)))

    comparisons: list[dict[str, Any]] = []
    p_values: dict[str, float] = {}
    for hypothesis, reference_name, comparator_name, direction in CONTRASTS:
        reference = [
            bool(runs[reference_name][question_id]["scores"]["answer_exact"])
            for question_id in question_ids
        ]
        comparator = [
            bool(runs[comparator_name][question_id]["scores"]["answer_exact"])
            for question_id in question_ids
        ]
        differences = [
            float(r) - float(c)
            for r, c in zip(reference, comparator, strict=True)
        ]
        comparison = {
            "hypothesis": hypothesis,
            "reference": reference_name,
            "comparator": comparator_name,
            "preregistered_direction": direction,
            "accuracy_difference": round(sum(differences) / len(differences), 6),
            "accuracy_difference_ci95": _bootstrap_ci(
                differences,
                bootstrap_samples,
                seed + int(hashlib.sha256(hypothesis.encode()).hexdigest()[:8], 16),
            ),
            **_mcnemar_exact(reference, comparator),
        }
        p_values[hypothesis] = float(comparison["p_value"])
        comparisons.append(comparison)

    adjusted = _holm_adjust(p_values)
    for comparison in comparisons:
        hypothesis = str(comparison["hypothesis"])
        comparison["holm_adjusted_p_value"] = adjusted[hypothesis]
        comparison["significant_at_0_05"] = adjusted[hypothesis] < 0.05
        difference = float(comparison["accuracy_difference"])
        comparison["hypothesis_supported"] = (
            difference > 0 and adjusted[hypothesis] < 0.05
            if comparison["preregistered_direction"] == "greater"
            else adjusted[hypothesis] < 0.05
        )

    report = {
        "analysis": "preregistered_supported_human_qa_contrasts",
        "question_count": len(question_ids),
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
        "accuracy_test": "two_sided_exact_mcnemar",
        "multiple_testing_correction": "holm_across_H1_H2_H3",
        "implementation_note": (
            "This report executes the three contrasts named in the frozen protocol; "
            "predictions and per-question scores are unchanged."
        ),
        "inputs": {
            name: {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for name, path in inputs.items()
        },
        "comparisons": comparisons,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "confirmatory-comparisons.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "confirmatory-comparisons.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    return report


def main() -> None:
    """Parse command-line arguments and run the confirmatory analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm-only", type=Path, required=True)
    parser.add_argument("--semantic-rag", type=Path, required=True)
    parser.add_argument("--kg-query-only", type=Path, required=True)
    parser.add_argument("--hybrid-kag", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = evaluate(
        {
            "llm_only": args.llm_only,
            "semantic_rag": args.semantic_rag,
            "kg_query_only": args.kg_query_only,
            "hybrid_kag": args.hybrid_kag,
        },
        args.output_dir,
        args.bootstrap_samples,
        args.seed,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
