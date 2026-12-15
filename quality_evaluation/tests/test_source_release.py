from pathlib import Path

from rdflib import DCTERMS, Graph, Literal, OWL, RDF, RDFS, SKOS, URIRef

from tsotsa_quality_evaluation.source_release import audit_source_release


ORKG = "http://orkg.org/orkg/"


def test_audit_source_release_reports_capability_deltas(tmp_path: Path) -> None:
    source_file = tmp_path / "source.ttl"
    release_file = tmp_path / "release.ttl"
    source = Graph()
    contribution = URIRef(f"{ORKG}resource/paper")
    food = URIRef(f"{ORKG}resource/food")
    relation = URIRef(f"{ORKG}predicate/P31")
    source.add((contribution, RDFS.label, Literal("Paper")))
    source.add((contribution, relation, food))
    dataset = URIRef(f"{ORKG}resource/dataset")
    dataset_relation = URIRef(f"{ORKG}predicate/P183197")
    source.add((dataset, RDFS.label, Literal("Dataset")))
    source.add((dataset, dataset_relation, food))
    source.serialize(source_file, format="turtle")

    release = Graph()
    for triple in source:
        release.add(triple)
    quantity = URIRef("https://tsotsa.org/resource/quantity-value/q1")
    release.add((quantity, URIRef(f"{ORKG}predicate/P45075"), Literal(1.0)))
    release.add((quantity, URIRef(f"{ORKG}predicate/P45076"), URIRef("https://tsotsa.org/resource/unit/g")))
    release.add((food, DCTERMS.source, contribution))
    release.add((food, SKOS.exactMatch, URIRef("https://example.org/food")))
    release.add((food, RDF.type, OWL.NamedIndividual))
    release.serialize(release_file, format="turtle")

    output_dir = tmp_path / "reports"
    summary = audit_source_release(source_file, release_file, output_dir)

    assert summary["contribution_count"] == 1
    assert summary["dataset_source_count"] == 1
    assert summary["source_entity_count"] == 2
    assert summary["contribution_food_link_count"] == 1
    assert summary["dataset_source_food_link_count"] == 1
    assert summary["other_source_food_link_count"] == 0
    assert summary["food_link_count"] == 2
    assert (output_dir / "source-release-audit.json").is_file()
    assert (output_dir / "source-release-audit.md").is_file()
    assert (output_dir / "source-contributions.csv").is_file()
    assert (output_dir / "SHA256SUMS").is_file()
