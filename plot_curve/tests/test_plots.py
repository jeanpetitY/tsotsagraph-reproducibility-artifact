"""Tests for frozen-result parsing and publication plot generation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from tsotsa_plot_curve.plots import load_alignment_results, load_qa_summary


def test_load_alignment_results_validates_metric_range(tmp_path: Path) -> None:
    """Reject alignment metrics outside the probability interval."""

    path = tmp_path / "results.csv"
    pd.DataFrame(
        [{"task": "task", "method": "method", "f1": 1.2, "coverage": 1.0}]
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="within"):
        load_alignment_results(path)


def test_load_qa_summary_returns_overall_metrics(tmp_path: Path) -> None:
    """Read only the evaluated overall QA metrics from a summary."""

    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"overall": {"answer_accuracy": 0.75}}), encoding="utf-8")

    assert load_qa_summary(path) == {"answer_accuracy": 0.75}

