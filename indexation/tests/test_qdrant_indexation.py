"""Focused tests for release integrity and Qdrant record identity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import PROV, RDF, RDFS

from indexation.config import IndexationSettings
from indexation.extractor import GraphRecordExtractor
from indexation.integrity import verify_release
from indexation.qdrant_store import stable_point_id
from indexation.records import IndexRecord
from indexation.vocabulary import (
    COMMON_NAME_PREDICATE,
    CONTRIBUTION_CLASS,
    FOOD_CLASS,
    FOOD_COMPONENT_NAME_PREDICATE,
    FOOD_COMPONENT_PREDICATE,
    FOOD_COMPONENT_VALUE_PREDICATE,
    GEOGRAPHICAL_AREA_PREDICATE,
    HAS_INGREDIENT_PREDICATE,
    NUMERIC_VALUE_PREDICATE,
    SAMPLE_PREDICATE,
    USDA_FOOD_NAME_PREDICATE,
    UNIT_PREDICATE,
)


def _settings(tmp_path: Path, graph_bytes: bytes) -> IndexationSettings:
    """Create release settings backed by a temporary graph and manifest."""
    graph_file = tmp_path / "graph.ttl"
    graph_file.write_bytes(graph_bytes)
    digest = hashlib.sha256(graph_bytes).hexdigest()
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "version": "v2.1.0",
                "files": [
                    {
                        "path": graph_file.name,
                        "size_bytes": len(graph_bytes),
                        "sha256": digest,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return IndexationSettings(
        graph_file=graph_file,
        release_manifest_file=manifest_file,
        manifest_file=tmp_path / "qdrant_manifest.json",
    )


def test_release_integrity_accepts_exact_graph(tmp_path: Path) -> None:
    """Accept graph bytes matching the pinned release manifest."""
    settings = _settings(tmp_path, b"<urn:s> <urn:p> <urn:o> .\n")

    result = verify_release(settings)

    assert result["version"] == "v2.1.0"
    assert result["graph_sha256"] == hashlib.sha256(
        settings.graph_file.read_bytes()
    ).hexdigest()


def test_release_integrity_rejects_modified_graph(tmp_path: Path) -> None:
    """Reject a graph modified after its release manifest was generated."""
    settings = _settings(tmp_path, b"original")
    settings.graph_file.write_bytes(b"modified")

    with pytest.raises(ValueError, match="mismatch"):
        verify_release(settings)


def test_qdrant_point_ids_are_stable_and_distinct() -> None:
    """Produce deterministic UUID point IDs without record-kind collisions."""
    assert stable_point_id("food:R715068") == stable_point_id("food:R715068")
    assert stable_point_id("food:R715068") != stable_point_id("ingredient:R715068")


def test_vector_metadata_preserves_filterable_arrays() -> None:
    """Keep aliases and RDF classes as native Qdrant payload arrays."""
    record = IndexRecord(
        kind="food",
        iri="http://orkg.org/orkg/resource/R715068",
        label="Eru fufu",
        text="Food: Eru fufu.",
        content_hash="abc",
        aliases=("Eru", "Eru fufu"),
        classes=("Food",),
        metadata={"countries": ["Cameroon"]},
    )

    payload = record.vector_metadata()

    assert payload["aliases"] == ["Eru", "Eru fufu"]
    assert payload["classes"] == ["Food"]
    assert payload["countries"] == ["Cameroon"]


def test_food_sections_have_stable_distinct_ids_and_grounded_text() -> None:
    """Create focused food points with exact nutrition and provenance evidence."""
    graph = Graph()
    food = URIRef("http://orkg.org/orkg/resource/R1")
    common_name = URIRef("http://orkg.org/orkg/resource/R2")
    ingredient = URIRef("http://orkg.org/orkg/resource/R3")
    ingredient_name = URIRef("http://orkg.org/orkg/resource/R4")
    component = URIRef("http://orkg.org/orkg/resource/R5")
    component_name = URIRef("http://orkg.org/orkg/resource/R6")
    quantity = URIRef("http://orkg.org/orkg/resource/R7")
    unit = URIRef("http://orkg.org/orkg/resource/R8")
    sample = URIRef("http://orkg.org/orkg/resource/R9")
    area = URIRef("http://orkg.org/orkg/resource/R10")
    source = URIRef("http://orkg.org/orkg/resource/R11")

    graph.add((food, RDF.type, FOOD_CLASS))
    graph.add((food, RDF.type, CONTRIBUTION_CLASS))
    graph.add((food, RDFS.label, Literal("Eru fufu01")))
    graph.add((food, COMMON_NAME_PREDICATE, common_name))
    graph.add((common_name, RDFS.label, Literal("Eru fufu")))
    graph.add((food, HAS_INGREDIENT_PREDICATE, ingredient))
    graph.add((ingredient, COMMON_NAME_PREDICATE, ingredient_name))
    graph.add((ingredient_name, RDFS.label, Literal("cassava paste meal")))
    graph.add((food, FOOD_COMPONENT_PREDICATE, component))
    graph.add((component, FOOD_COMPONENT_NAME_PREDICATE, component_name))
    graph.add((component_name, RDFS.label, Literal("iron")))
    graph.add((component, FOOD_COMPONENT_VALUE_PREDICATE, quantity))
    graph.add((quantity, NUMERIC_VALUE_PREDICATE, Literal("4.76")))
    graph.add((quantity, UNIT_PREDICATE, unit))
    graph.add((unit, RDFS.label, Literal("mg")))
    graph.add((component, SAMPLE_PREDICATE, sample))
    graph.add((sample, RDFS.label, Literal("Dry matter 100g")))
    graph.add((food, GEOGRAPHICAL_AREA_PREDICATE, area))
    graph.add((area, RDFS.label, Literal("Cameroon")))
    graph.add((food, PROV.wasDerivedFrom, source))
    graph.add((source, RDFS.label, Literal("Source paper")))

    records = list(GraphRecordExtractor(graph).iter_food_records())
    by_section = {record.section: record for record in records}

    assert set(by_section) == {
        "profile",
        "nutrition",
        "ingredients",
        "geography",
        "provenance",
    }
    assert by_section["profile"].label == "Eru fufu"
    assert by_section["nutrition"].vector_id == "food:R1:nutrition"
    assert "iron: 4.76 mg" in by_section["nutrition"].text
    assert "Dry matter 100g" in by_section["nutrition"].text
    assert by_section["nutrition"].metadata["component_iris"] == [str(component)]
    assert by_section["nutrition"].metadata["quantity_iris"] == [str(quantity)]
    assert "cassava paste meal" in by_section["ingredients"].text
    assert by_section["ingredients"].metadata["ingredient_iris"] == [
        str(ingredient)
    ]
    assert by_section["geography"].metadata["geographical_areas"] == ["Cameroon"]
    assert by_section["geography"].metadata["geographical_area_iris"] == [str(area)]
    assert by_section["provenance"].metadata["source_iris"] == [str(source)]


def test_usda_food_name_and_null_unit_are_normalized() -> None:
    """Prefer natural USDA names and omit RDF null-marker unit labels."""
    graph = Graph()
    food = URIRef("http://orkg.org/orkg/resource/R20")
    component = URIRef("http://orkg.org/orkg/resource/R21")
    component_name = URIRef("http://orkg.org/orkg/resource/R22")
    quantity = URIRef("http://orkg.org/orkg/resource/R23")
    unit = URIRef("http://orkg.org/orkg/resource/R24")

    graph.add((food, RDF.type, FOOD_CLASS))
    graph.add((food, RDF.type, CONTRIBUTION_CLASS))
    graph.add((food, RDFS.label, Literal("carambolas_fruitveg81")))
    graph.add((food, USDA_FOOD_NAME_PREDICATE, Literal("Carambola, raw")))
    graph.add((food, FOOD_COMPONENT_PREDICATE, component))
    graph.add((component, FOOD_COMPONENT_NAME_PREDICATE, component_name))
    graph.add((component_name, RDFS.label, Literal("protein")))
    graph.add((component, FOOD_COMPONENT_VALUE_PREDICATE, quantity))
    graph.add((quantity, NUMERIC_VALUE_PREDICATE, Literal("1.04")))
    graph.add((quantity, UNIT_PREDICATE, unit))
    graph.add((unit, RDFS.label, Literal("None")))

    records = list(GraphRecordExtractor(graph).iter_food_records())
    by_section = {record.section: record for record in records}

    assert by_section["profile"].label == "Carambola, raw"
    assert "protein: 1.04" in by_section["nutrition"].text
    assert "1.04 None" not in by_section["nutrition"].text


def test_long_nutrition_sections_are_chunked_without_losing_facts() -> None:
    """Keep every nutrition fact searchable when a food profile is long."""
    facts = tuple(
        {
            "name": f"component-{index}",
            "value": str(index),
            "unit": "mg",
            "sample": None,
            "text": f"component-{index}: {index} mg and supporting detail",
        }
        for index in range(20)
    )

    chunks = GraphRecordExtractor.chunk_nutrition_facts(
        "Example food", facts, max_chars=180
    )

    assert len(chunks) > 1
    assert [fact for chunk in chunks for fact in chunk] == list(facts)


def test_case_equivalent_ingredients_are_ordered_deterministically() -> None:
    """Use original spelling to break case-folding ties across RDF parse orders."""
    def ingredient_record(labels: tuple[str, ...]) -> IndexRecord:
        """Build one ingredient section from labels inserted in a chosen order."""
        graph = Graph()
        food = URIRef("http://orkg.org/orkg/resource/R30")
        graph.add((food, RDF.type, FOOD_CLASS))
        graph.add((food, RDF.type, CONTRIBUTION_CLASS))
        graph.add((food, RDFS.label, Literal("Example food")))
        for index, label in enumerate(labels):
            ingredient = URIRef(f"http://orkg.org/orkg/resource/R3{index + 1}")
            ingredient_name = URIRef(
                f"http://orkg.org/orkg/resource/R4{index + 1}"
            )
            graph.add((food, HAS_INGREDIENT_PREDICATE, ingredient))
            graph.add((ingredient, COMMON_NAME_PREDICATE, ingredient_name))
            graph.add((ingredient_name, RDFS.label, Literal(label)))
        return next(
            record
            for record in GraphRecordExtractor(graph).iter_food_records()
            if record.section == "ingredients"
        )

    first = ingredient_record(("salt", "Salt"))
    second = ingredient_record(("Salt", "salt"))

    assert first.text == second.text == "Ingredients of Example food: Salt, salt."
    assert first.content_hash == second.content_hash
