"""Audit whether known factual errors contaminate frozen QA benchmarks."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


def audit_factual_error_overlap(
    audit_file: Path,
    adjudications_file: Path,
    benchmark_files: tuple[Path, ...],
    output_file: Path,
) -> dict[str, object]:
    """Find direct and food-level overlap between audited errors and QA gold.

    Args:
        audit_file: Primary factual-audit annotation CSV with observation IRIs.
        adjudications_file: Disagreement CSV containing final audit decisions.
        benchmark_files: Frozen benchmark JSONL files to inspect.
        output_file: JSON destination for the reproducible overlap report.

    Returns:
        Counts and identifiers for direct observation and food-only overlaps.
    """
    audit_rows = _read_csv(audit_file)
    adjudications = {
        row["sample_id"]: row["adjudicated_decision"].strip().lower()
        for row in _read_csv(adjudications_file)
        if row.get("adjudicated_decision", "").strip()
    }
    incorrect = []
    for row in audit_rows:
        decision = adjudications.get(
            row["sample_id"], row.get("overall_decision", "").strip().lower()
        )
        if decision == "incorrect":
            incorrect.append(row)

    error_iris = {row["observation_iri"] for row in incorrect}
    error_foods = {row["food_iri"] for row in incorrect}
    benchmark_reports = []
    direct_total = 0
    food_only_total = 0
    for benchmark_file in benchmark_files:
        direct = []
        food_only = []
        with benchmark_file.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                serialized = json.dumps(row, ensure_ascii=False, sort_keys=True)
                direct_hits = sorted(iri for iri in error_iris if iri in serialized)
                food_hits = sorted(error_foods & set(row.get("food_iris", [])))
                record = {
                    "question_id": row["id"],
                    "question": row["question"],
                }
                if direct_hits:
                    direct.append({**record, "observation_iris": direct_hits})
                elif food_hits:
                    food_only.append({**record, "food_iris": food_hits})
        direct_total += len(direct)
        food_only_total += len(food_only)
        benchmark_reports.append(
            {
                "file": str(benchmark_file),
                "sha256": _sha256(benchmark_file),
                "direct_error_overlap_count": len(direct),
                "food_only_overlap_count": len(food_only),
                "direct_error_overlaps": direct,
                "food_only_overlaps": food_only,
            }
        )

    report = {
        "protocol": "qa-known-factual-error-overlap-v1",
        "incorrect_observation_count": len(error_iris),
        "direct_error_overlap_count": direct_total,
        "food_only_overlap_count": food_only_total,
        "qa_gold_contaminated": direct_total > 0,
        "benchmarks": benchmark_reports,
        "inputs": {
            "audit_sha256": _sha256(audit_file),
            "adjudications_sha256": _sha256(adjudications_file),
        },
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Read one UTF-8 CSV file into dictionaries."""
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _sha256(path: Path) -> str:
    """Return one file's SHA-256 digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()
