"""Tests for deterministic QA experiment artifact construction."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

from assistant.analysis.archive import build_qa_artifact


def _sha256(path: Path) -> str:
    """Hash one test artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_qa_artifact_is_verified_and_deterministic(tmp_path: Path) -> None:
    """Build byte-identical archives and expose an internal hash manifest."""
    benchmark_dir = tmp_path / "data" / "benchmark"
    run_dir = tmp_path / "data" / "runs" / "method"
    analysis_dir = tmp_path / "data" / "analysis"
    experiments_dir = tmp_path / "experiments"
    for directory in (benchmark_dir, run_dir, analysis_dir, experiments_dir):
        directory.mkdir(parents=True, exist_ok=True)
    development = benchmark_dir / "development.jsonl"
    test = benchmark_dir / "test.jsonl"
    predictions = run_dir / "test.predictions.jsonl"
    development.write_text('{"id":"dev"}\n', encoding="utf-8")
    test.write_text('{"id":"test"}\n', encoding="utf-8")
    predictions.write_text('{"question_id":"test"}\n', encoding="utf-8")
    protocol = experiments_dir / "protocol.json"
    protocol.write_text(
        json.dumps(
            {
                "benchmark": {
                    "development_sha256": _sha256(development),
                    "test_sha256": _sha256(test),
                }
            }
        ),
        encoding="utf-8",
    )
    report = analysis_dir / "report.json"
    report.write_text(
        json.dumps(
            {
                "conditions": {
                    "method": {
                        "predictions": "data/runs/method/test.predictions.jsonl",
                        "predictions_sha256": _sha256(predictions),
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    challenge_files = {}
    for artifact in ("robustness", "abstention", "summary"):
        path = run_dir / f"{artifact}.jsonl"
        path.write_text(
            json.dumps({"artifact": artifact}) + "\n", encoding="utf-8"
        )
        challenge_files[artifact] = str(path.relative_to(tmp_path))
        challenge_files[f"{artifact}_sha256"] = _sha256(path)
    challenge_report = analysis_dir / "challenge-report.json"
    challenge_report.write_text(
        json.dumps(
            {"conditions": {"method": {"files": challenge_files}}}
        ),
        encoding="utf-8",
    )
    config = experiments_dir / "artifact.json"
    config.write_text(
        json.dumps(
            {
                "artifact": "test-artifact",
                "release": {"version": "test"},
                "protocol": "experiments/protocol.json",
                "analysis_report": "data/analysis/report.json",
                "challenge_analysis_report": (
                    "data/analysis/challenge-report.json"
                ),
                "benchmark_development": "data/benchmark/development.jsonl",
                "benchmark_test": "data/benchmark/test.jsonl",
                "include": ["experiments/*.json", "data/**/*.json*"],
            }
        ),
        encoding="utf-8",
    )

    first = build_qa_artifact(config, tmp_path / "first.zip", root=tmp_path)
    second = build_qa_artifact(config, tmp_path / "second.zip", root=tmp_path)

    assert first["sha256"] == second["sha256"]
    with zipfile.ZipFile(tmp_path / "first.zip") as archive:
        manifest = json.loads(archive.read("artifact-manifest.json"))
    assert manifest["artifact"] == "test-artifact"
    assert manifest["verification"]["predictions"]["method"] == _sha256(
        predictions
    )
    assert manifest["verification"]["challenges"]["method"][
        "robustness"
    ] == _sha256(run_dir / "robustness.jsonl")
