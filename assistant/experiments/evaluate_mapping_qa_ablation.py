"""Compare frozen KG-QA predictions with and without mapped target terminology."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest of one file.

    Args:
        path: File whose bytes are hashed.

    Returns:
        Lowercase hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_predictions(path: Path) -> dict[str, dict[str, Any]]:
    """Read predictions keyed by unique question identifier.

    Args:
        path: Prediction JSONL file.

    Returns:
        Prediction records keyed by ``question_id``.

    Raises:
        ValueError: If a row lacks an identifier or repeats one.
    """
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            identifier = str(row.get("question_id") or "")
            if not identifier or identifier in rows:
                raise ValueError(f"Missing or duplicate question ID at {path}:{line_number}.")
            rows[identifier] = row
    return rows


def compare_mapping_ablation(
    baseline_file: Path,
    mapped_file: Path,
    mapping_terms: tuple[Path, ...],
) -> dict[str, Any]:
    """Compare answer decisions from baseline and mapping-enabled KG-QA runs.

    Args:
        baseline_file: Frozen KG query-only predictions without external terms.
        mapped_file: Predictions with terms reachable through accepted mappings.
        mapping_terms: Pinned target terminology snapshots exposed to the run.

    Returns:
        Input checksums and exact per-question change counts.

    Raises:
        ValueError: If the two runs do not cover exactly the same questions.
    """
    baseline = _read_predictions(baseline_file)
    mapped = _read_predictions(mapped_file)
    if set(baseline) != set(mapped):
        raise ValueError("Mapping ablation question IDs do not match the baseline.")
    changed = [
        identifier
        for identifier in sorted(baseline)
        if baseline[identifier].get("prediction") != mapped[identifier].get("prediction")
    ]
    changed_full_rows = [
        identifier
        for identifier in sorted(baseline)
        if baseline[identifier] != mapped[identifier]
    ]
    return {
        "schema_version": 1,
        "experiment": "accepted-component-mapping-terminology-qa-ablation",
        "inputs": {
            "baseline": {
                "path": str(baseline_file),
                "sha256": _sha256(baseline_file),
            },
            "mapping_enabled": {
                "path": str(mapped_file),
                "sha256": _sha256(mapped_file),
            },
            "mapping_terms": [
                {"path": str(path), "sha256": _sha256(path)} for path in mapping_terms
            ],
        },
        "question_count": len(baseline),
        "changed_prediction_count": len(changed),
        "changed_prediction_ids": changed,
        "changed_full_row_count": len(changed_full_rows),
        "all_predictions_identical": not changed,
        "all_rows_identical": not changed_full_rows,
        "interpretation": (
            "The frozen external questions do not exercise terminology supplied "
            "through the accepted component mappings; no downstream mapping "
            "benefit is claimed."
        ),
    }


def main() -> None:
    """Parse paths, compare frozen runs, and write a machine-readable report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--mapped", type=Path, required=True)
    parser.add_argument("--mapping-term", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare_mapping_ablation(
        baseline_file=args.baseline,
        mapped_file=args.mapped,
        mapping_terms=tuple(args.mapping_term),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
