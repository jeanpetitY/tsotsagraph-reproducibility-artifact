"""Tests for the preregistered supported-human QA contrast analysis."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "experiments" / "evaluate_supported_confirmatory.py"
SPEC = importlib.util.spec_from_file_location("supported_confirmatory", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _write_predictions(path: Path, exact: list[bool]) -> None:
    """Write minimal scored prediction rows for one test condition."""
    with path.open("w", encoding="utf-8") as stream:
        for index, value in enumerate(exact):
            stream.write(
                json.dumps(
                    {
                        "question_id": f"q{index}",
                        "scores": {"answer_exact": value},
                    }
                )
                + "\n"
            )


def test_evaluate_uses_the_three_preregistered_contrasts(tmp_path: Path) -> None:
    """The report evaluates H1--H3 and applies one three-test Holm family."""
    values = {
        "llm_only": [False, False, False, False],
        "semantic_rag": [True, True, True, False],
        "kg_query_only": [True, True, False, False],
        "hybrid_kag": [True, False, False, False],
    }
    paths: dict[str, Path] = {}
    for name, exact in values.items():
        paths[name] = tmp_path / f"{name}.jsonl"
        _write_predictions(paths[name], exact)

    report = MODULE.evaluate(paths, tmp_path / "output", bootstrap_samples=100, seed=42)

    assert [row["hypothesis"] for row in report["comparisons"]] == ["H1", "H2", "H3"]
    assert report["multiple_testing_correction"] == "holm_across_H1_H2_H3"
    assert (tmp_path / "output" / "confirmatory-comparisons.json").exists()
    assert (tmp_path / "output" / "confirmatory-comparisons.csv").exists()
