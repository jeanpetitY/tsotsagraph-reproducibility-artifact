"""Focused tests for release integrity and benchmark eligibility rules."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from rdflib import Graph, Literal, PROV, RDF, RDFS, URIRef, XSD

from assistant.benchmark.audit import audit_benchmark_population
from assistant.benchmark.challenges import (
    generate_abstention_cases,
    generate_robustness_cases,
    validate_challenge_cases,
)
from assistant.benchmark.generator import (
    clean_display_label,
    generate_benchmark_candidates,
    write_benchmark_candidates,
    write_benchmark_splits,
)
from assistant.benchmark.integrity import verify_release_integrity
from assistant.benchmark.validation import validate_benchmark_candidates
from assistant.kg.vocabulary import (
    CONTRIBUTION_CLASS,
    FOOD_CLASS,
    FOOD_INGREDIENT_CLASS,
    FOOD_COMPONENT_NAME_PREDICATE,
    FOOD_COMPONENT_PREDICATE,
    FOOD_COMPONENT_VALUE_PREDICATE,
    COMMON_NAME_PREDICATE,
    GEOGRAPHICAL_AREA_PREDICATE,
    HAS_INGREDIENT_PREDICATE,
    QUANTITY_UNIT_PREDICATE,
    QUANTITY_VALUE_PREDICATE,
    SAMPLE_PREDICATE,
    VALUE_STATUS_PREDICATE,
)
from assistant.models.schemas import BenchmarkQuestion, GoldAnswer


def _write_manifest(path: Path, graph_file: Path, digest: str) -> None:
    """Write a minimal release manifest for integrity tests.

    Args:
        path: Manifest path to create.
        graph_file: Graph file represented by the manifest.
        digest: Expected SHA-256 digest for the graph bytes.
    """
    path.write_text(
        json.dumps(
            {
                "version": "v2.1.0",
                "statistics": {"layers": {"final_triples": 1}},
                "files": [
                    {
                        "path": graph_file.name,
                        "size_bytes": graph_file.stat().st_size,
                        "sha256": digest,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def test_release_integrity_accepts_exact_file(tmp_path: Path) -> None:
    """Accept a graph whose version, size, and checksum match the manifest."""
    graph_file = tmp_path / "graph.ttl"
    graph_file.write_text("<urn:s> <urn:p> <urn:o> .\n", encoding="utf-8")
    digest = hashlib.sha256(graph_file.read_bytes()).hexdigest()
    manifest_file = tmp_path / "manifest.json"
    _write_manifest(manifest_file, graph_file, digest)

    result = verify_release_integrity(graph_file, manifest_file, "v2.1.0")

    assert result.sha256 == digest
    assert result.triple_count == 1


def test_release_integrity_rejects_modified_file(tmp_path: Path) -> None:
    """Reject graph bytes changed after the release manifest was produced."""
    graph_file = tmp_path / "graph.ttl"
    graph_file.write_text("original", encoding="utf-8")
    manifest_file = tmp_path / "manifest.json"
    _write_manifest(
        manifest_file,
        graph_file,
        hashlib.sha256(graph_file.read_bytes()).hexdigest(),
    )
    graph_file.write_text("modified", encoding="utf-8")

    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_release_integrity(graph_file, manifest_file, "v2.1.0")


def test_population_audit_excludes_estimated_and_unitless_values() -> None:
    """Keep only explicit, measured, unit-bearing nutritional facts."""
    graph = Graph()
    food = URIRef("urn:food")
    graph.add((food, RDF.type, FOOD_CLASS))
    graph.add((food, RDF.type, CONTRIBUTION_CLASS))
    graph.add((food, SAMPLE_PREDICATE, Literal("100g")))
    for index, unit, status in (
        (1, "mg", None),
        (2, "mg", "estimated"),
        (3, None, None),
    ):
        component = URIRef(f"urn:component:{index}")
        quantity = URIRef(f"urn:quantity:{index}")
        graph.add((food, FOOD_COMPONENT_PREDICATE, component))
        graph.add((component, FOOD_COMPONENT_NAME_PREDICATE, Literal("Iron")))
        graph.add((component, FOOD_COMPONENT_VALUE_PREDICATE, quantity))
        graph.add((quantity, QUANTITY_VALUE_PREDICATE, Literal("2.5")))
        if unit:
            graph.add((quantity, QUANTITY_UNIT_PREDICATE, Literal(unit)))
        if status:
            graph.add((quantity, VALUE_STATUS_PREDICATE, Literal(status)))

    report = audit_benchmark_population(graph)

    assert report["food_resources"] == 1
    assert report["numeric_component_facts"] == 3
    assert report["eligible_numeric_facts"] == 1
    assert report["exclusions"] == {
        "missing_or_ambiguous_unit": 1,
        "status_estimated": 1,
    }


def test_display_labels_remove_dataset_and_curation_suffixes() -> None:
    """Remove technical suffixes without changing the underlying food identity."""
    assert clean_display_label("celeries_fruitveg81") == "celeries"
    assert (
        clean_display_label("Drumstick,leaves,boiled01")
        == "Drumstick,leaves,boiled"
    )
    assert clean_display_label("chicken_stew_with_vegetables_fao") == (
        "chicken stew with vegetables"
    )


def test_candidate_generation_keeps_evidence_provenance_and_explicit_basis(
    tmp_path: Path,
) -> None:
    """Generate deterministic candidates only from fully grounded graph facts."""
    graph = Graph()
    food = URIRef("urn:food:cassava")
    component = URIRef("urn:component:iron")
    quantity = URIRef("urn:quantity:iron")
    ingredient = URIRef("urn:ingredient:cassava")
    second_ingredient = URIRef("urn:ingredient:leaf")
    area = URIRef("urn:area:cameroon")
    source = URIRef("urn:source:article")
    graph.add((food, RDF.type, FOOD_CLASS))
    graph.add((food, RDF.type, CONTRIBUTION_CLASS))
    graph.add((food, RDFS.label, Literal("cassava_raw")))
    graph.add((food, COMMON_NAME_PREDICATE, Literal("Cassava, raw")))
    graph.add((food, SAMPLE_PREDICATE, Literal("100g")))
    graph.add((food, HAS_INGREDIENT_PREDICATE, ingredient))
    graph.add((food, HAS_INGREDIENT_PREDICATE, second_ingredient))
    graph.add((ingredient, RDF.type, FOOD_INGREDIENT_CLASS))
    graph.add((second_ingredient, RDF.type, FOOD_INGREDIENT_CLASS))
    graph.add((ingredient, RDFS.label, Literal("cassava ingredient")))
    graph.add((second_ingredient, RDFS.label, Literal("leaf ingredient")))
    graph.add((ingredient, COMMON_NAME_PREDICATE, Literal("Cassava paste")))
    graph.add((second_ingredient, COMMON_NAME_PREDICATE, Literal("Green leaves")))
    graph.add((food, GEOGRAPHICAL_AREA_PREDICATE, area))
    graph.add((area, RDFS.label, Literal("Cameroon")))
    graph.add((food, FOOD_COMPONENT_PREDICATE, component))
    graph.add((component, FOOD_COMPONENT_NAME_PREDICATE, Literal("Iron")))
    graph.add((component, FOOD_COMPONENT_VALUE_PREDICATE, quantity))
    graph.add((quantity, QUANTITY_VALUE_PREDICATE, Literal("2.5", datatype=XSD.decimal)))
    graph.add((quantity, QUANTITY_UNIT_PREDICATE, Literal("mg")))
    graph.add((food, PROV.wasDerivedFrom, source))
    graph.add((component, PROV.wasDerivedFrom, source))

    first, first_summary = generate_benchmark_candidates(
        graph, per_category=10, seed=42, development_ratio=0.5
    )
    second, second_summary = generate_benchmark_candidates(
        graph, per_category=10, seed=42, development_ratio=0.5
    )

    assert [item.model_dump() for item in first] == [item.model_dump() for item in second]
    assert first_summary == second_summary
    assert {item.category.value for item in first} == {
        "nutrient_lookup",
        "food_composition",
        "ingredient_relation",
        "geographic_provenance",
    }
    assert all(item.source_iris == [str(source)] for item in first)
    assert all(item.supporting_triples for item in first)
    lookup = next(item for item in first if item.category.value == "nutrient_lookup")
    assert lookup.answer.canonical == "2.5"
    assert lookup.answer.unit == "mg"
    assert "100g basis" in lookup.question
    assert all("TSOTSAGraph" not in item.question for item in first)
    candidate_file = tmp_path / "candidates.jsonl"
    write_benchmark_candidates(first, candidate_file)
    development_file = tmp_path / "benchmark.development.jsonl"
    test_file = tmp_path / "benchmark.test.jsonl"
    split_counts = write_benchmark_splits(
        first,
        development_output=development_file,
        test_output=test_file,
    )
    assert split_counts == {
        "development": sum(item.split == "development" for item in first),
        "test": sum(item.split == "test" for item in first),
    }
    assert all(
        json.loads(line)["split"] == "development"
        for line in development_file.read_text(encoding="utf-8").splitlines()
    )
    assert all(
        json.loads(line)["split"] == "test"
        for line in test_file.read_text(encoding="utf-8").splitlines()
    )
    validation = validate_benchmark_candidates(
        graph=graph,
        questions=first,
        input_file=candidate_file,
    )
    assert validation["valid"] is True
    assert validation["issue_count"] == 0


def test_validation_accepts_supported_benchmark_manifest(tmp_path: Path) -> None:
    """Accept the nested checksum emitted by supported-authoring finalization."""
    benchmark_file = tmp_path / "supported.test.jsonl"
    benchmark_file.write_text("", encoding="utf-8")
    digest = hashlib.sha256(benchmark_file.read_bytes()).hexdigest()
    manifest_file = tmp_path / "supported.manifest.json"
    manifest_file.write_text(
        json.dumps({"benchmark": {"sha256": digest, "question_count": 0}}),
        encoding="utf-8",
    )

    validation = validate_benchmark_candidates(
        graph=Graph(),
        questions=[],
        input_file=benchmark_file,
        manifest_file=manifest_file,
    )

    assert validation["valid"] is True
    assert validation["issue_count"] == 0


def test_challenges_preserve_oracles_and_create_eru_typo() -> None:
    """Pair noisy test questions with unchanged gold data and evidence."""
    graph = Graph()
    food = URIRef("http://orkg.org/orkg/resource/R715068")
    graph.add((food, RDFS.label, Literal("Eru fufu01")))
    questions = [
        BenchmarkQuestion(
            id="food_composition.eru000000000001",
            question="What nutritional components does Eru fufu contain?",
            category="food_composition",
            difficulty="complex",
            origin="graph-derived",
            split="test",
            answer=GoldAnswer(canonical=["iron"]),
            sparql="SELECT ?name WHERE { VALUES ?name { 'iron' } }",
            supporting_triples=[
                '<urn:food> <urn:component> "iron" .'
            ],
            source_iris=["urn:source"],
            food_iris=[str(food)],
        )
    ]

    robustness = generate_robustness_cases(graph, questions, count=1, seed=42)
    abstention = generate_abstention_cases(graph, questions, count=1, seed=42)
    report = validate_challenge_cases(questions, robustness, abstention)

    assert report["valid"] is True
    assert robustness[0].question == (
        "What nutritional components does Eru ffu contain?"
    )
    assert robustness[0].answer == questions[0].answer
    assert robustness[0].sparql == questions[0].sparql
    assert abstention[0].expected_behavior == "abstain"
    assert "Eru fufu" in abstention[0].question
