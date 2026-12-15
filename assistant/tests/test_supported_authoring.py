"""Tests for fact-conditioned independent QA authoring."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from assistant.benchmark.supported_authoring import (
    PACKET_COLUMNS,
    _select_questions,
    finalize_supported_authoring,
    verify_supported_protocol,
)
from assistant.models.schemas import BenchmarkQuestion, GoldAnswer, QuestionCategory


def _question(category: QuestionCategory, index: int) -> BenchmarkQuestion:
    """Create one structurally valid synthetic source benchmark item."""
    return BenchmarkQuestion(
        id=f"{category.value}.item{index}",
        question=f"Source wording {category.value} {index}?",
        category=category,
        difficulty="simple",
        origin="graph-derived",
        split="test",
        answer=GoldAnswer(canonical="answer", entity_iris=[f"urn:answer:{index}"]),
        sparql="SELECT * WHERE { ?s ?p ?o } LIMIT 1",
        supporting_triples=["<urn:s> <urn:p> <urn:o> ."],
        source_iris=["urn:source"],
        food_iris=[f"urn:food:{category.value}:{index}"],
    )


def _write_packet(path: Path, card_id: str, question: str) -> None:
    """Write one completed packet fixture."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PACKET_COLUMNS)
        writer.writeheader()
        writer.writerow(
            {
                "card_id": card_id,
                "question_type": "food_composition",
                "verified_fact": "Food: test | Components: iron",
                "question": question,
                "author_note": "",
            }
        )


def test_selection_is_balanced_disjoint_and_excludes_known_errors() -> None:
    """Select equal category quotas without reused or blocked resources."""
    questions = [
        _question(category, index)
        for category in (
            QuestionCategory.INGREDIENT_RELATION,
            QuestionCategory.GEOGRAPHIC_PROVENANCE,
            QuestionCategory.FOOD_COMPOSITION,
            QuestionCategory.NUTRIENT_LOOKUP,
            QuestionCategory.NUTRIENT_COMPARISON,
        )
        for index in range(4)
    ]
    blocked = {questions[0].food_iris[0]}

    selected = _select_questions(questions, per_category=2, seed=42, blocked_iris=blocked)

    assert len(selected) == 10
    assert blocked.isdisjoint({iri for item in selected for iri in item.food_iris})
    assert len({iri for item in selected for iri in item.food_iris}) == 10
    assert all(
        sum(item.category == category for item in selected) == 2
        for category in (
            QuestionCategory.INGREDIENT_RELATION,
            QuestionCategory.GEOGRAPHIC_PROVENANCE,
            QuestionCategory.FOOD_COMPOSITION,
            QuestionCategory.NUTRIENT_LOOKUP,
            QuestionCategory.NUTRIENT_COMPARISON,
        )
    )


def test_finalization_keeps_gold_hidden_and_replaces_only_question(tmp_path: Path) -> None:
    """Merge human wording while preserving frozen answer, evidence, and query."""
    source = _question(QuestionCategory.FOOD_COMPOSITION, 1)
    key_file = tmp_path / "private-key.jsonl"
    key_file.write_text(
        json.dumps(
            {
                "card_id": "SUP-001",
                "author_code": "author-a",
                "question_type": "food_composition",
                "verified_fact": "Food: test | Components: iron",
                "food_names": ["test food"],
                "source_item": source.model_dump(mode="json"),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    packet = tmp_path / "author-a.csv"
    _write_packet(packet, "SUP-001", "Which nutrients are found in the test food?")
    output = tmp_path / "supported.test.jsonl"
    manifest = tmp_path / "supported.manifest.json"

    summary = finalize_supported_authoring(
        key_file=key_file,
        packet_specs=(("author-a", packet),),
        output_file=output,
        manifest_file=manifest,
        release={"release_version": "v2.1.0"},
    )

    final = BenchmarkQuestion.model_validate_json(output.read_text(encoding="utf-8"))
    assert summary["question_count"] == 1
    assert final.question == "Which nutrients are found in the test food?"
    assert final.origin == "expert-authored"
    assert final.answer == source.answer
    assert final.sparql == source.sparql
    assert final.supporting_triples == source.supporting_triples
    assert "verified_fact" not in output.read_text(encoding="utf-8")


def test_protocol_verifier_rejects_frozen_file_changes(tmp_path: Path) -> None:
    """Detect any post-freeze change to inputs or implementation files."""
    experiments = tmp_path / "experiments"
    experiments.mkdir()
    frozen = tmp_path / "frozen.txt"
    frozen.write_text("original\n", encoding="utf-8")
    package = tmp_path / "author.zip"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("cards.csv", "card_id,question\n")
        archive.writestr("AUTHORING_GUIDELINES.md", "Write one question.\n")
    protocol = experiments / "protocol.json"
    protocol.write_text(
        json.dumps(
            {
                "protocol": "test-protocol",
                "release": {"version": "v2.1.0", "graph_sha256": "graph-digest"},
                "authoring": {"packages": [{"path": "author.zip"}]},
                "frozen_files": [
                    {
                        "path": "frozen.txt",
                        "sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
                    },
                    {
                        "path": "author.zip",
                        "sha256": hashlib.sha256(package.read_bytes()).hexdigest(),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    release = {"release_version": "v2.1.0", "sha256": "graph-digest"}

    assert verify_supported_protocol(protocol, release)["status"] == "verified"
    frozen.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_supported_protocol(protocol, release)
