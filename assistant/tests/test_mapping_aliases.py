"""Tests for mapping-mediated component terminology."""

from __future__ import annotations

from pathlib import Path

from rdflib import RDF, Graph, URIRef

from assistant.kg.mappings import load_component_mapping_aliases


def test_load_component_mapping_aliases_requires_release_mapping(
    tmp_path: Path,
) -> None:
    """Expose external synonyms only for targets linked in the release."""
    source = URIRef("https://example.org/component")
    target = URIRef("http://purl.obolibrary.org/obo/NCIT_C1")
    graph = Graph()
    graph.add((source, RDF.type, target))
    terms = tmp_path / "terms.jsonl"
    terms.write_text(
        '{"iri":"http://purl.obolibrary.org/obo/NCIT_C1",'
        '"label":"Dietary Test","aliases":["Test nutrient"]}\n'
        '{"iri":"http://purl.obolibrary.org/obo/NCIT_C2",'
        '"label":"Unmapped","aliases":[]}\n',
        encoding="utf-8",
    )

    aliases = load_component_mapping_aliases(graph, [terms])

    assert aliases[str(source)] == ("Dietary Test", "Test nutrient")
    assert all("Unmapped" not in values for values in aliases.values())
