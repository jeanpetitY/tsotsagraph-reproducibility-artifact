"""Tests for the accepted-mapping terminology QA ablation."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.evaluate_mapping_qa_ablation import compare_mapping_ablation


def _write(path: Path, answers: tuple[str, ...]) -> None:
    """Write compact prediction fixtures with stable identifiers."""
    with path.open("w", encoding="utf-8") as stream:
        for index, answer in enumerate(answers):
            stream.write(
                json.dumps(
                    {
                        "question_id": f"q{index}",
                        "prediction": {"answer": answer},
                    }
                )
                + "\n"
            )


def test_mapping_ablation_counts_only_changed_predictions(tmp_path: Path) -> None:
    """Report exact paired changes while binding all input checksums."""
    baseline = tmp_path / "baseline.jsonl"
    mapped = tmp_path / "mapped.jsonl"
    terms = tmp_path / "terms.jsonl"
    _write(baseline, ("iron", "zinc"))
    _write(mapped, ("iron", "calcium"))
    terms.write_text('{"iri":"urn:t","label":"Calcium"}\n', encoding="utf-8")

    report = compare_mapping_ablation(baseline, mapped, (terms,))

    assert report["question_count"] == 2
    assert report["changed_prediction_count"] == 1
    assert report["changed_prediction_ids"] == ["q1"]
    assert report["all_predictions_identical"] is False
    assert len(report["inputs"]["mapping_terms"][0]["sha256"]) == 64
