"""Compare query-enabling capabilities of an ORKG snapshot and its release."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Callable

from rdflib import DCTERMS, Graph, OWL, PROV, RDF, RDFS, SKOS, URIRef


PREDICATE = "http://orkg.org/orkg/predicate/"
NUMERIC_VALUE = URIRef(f"{PREDICATE}P45075")
UNIT = URIRef(f"{PREDICATE}P45076")
SOURCE_RELATIONS = (
    URIRef(f"{PREDICATE}P31"),
    URIRef(f"{PREDICATE}P182001"),
    URIRef(f"{PREDICATE}P183197"),
)
SHAPE_PREFIX = "https://tsotsa.org/shape/food-kg/"
EXTERNAL_CLASS_PREFIXES = (
    "http://purl.obolibrary.org/obo/FOODON_",
    "http://purl.obolibrary.org/obo/CHEBI_",
    "http://purl.obolibrary.org/obo/NCIT_",
)


def audit_source_release(
    source_file: Path,
    release_file: Path,
    output_dir: Path,
    progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Compare query-enabling capabilities and document source contributions.

    Args:
        source_file: Frozen source-only ORKG Turtle graph.
        release_file: Enriched immutable release Turtle graph.
        output_dir: Directory receiving JSON, Markdown, and CSV artifacts.
        progress: Optional callback receiving phase-level status messages.

    Returns:
        Machine-readable summary and paths of generated artifacts.
    """
    emit = progress or (lambda message: None)
    emit(f"Parsing source graph {source_file}")
    source = _parse_graph(source_file)
    emit(f"Parsing release graph {release_file}")
    release = _parse_graph(release_file)

    source_metrics = _capability_metrics(source)
    release_metrics = _capability_metrics(release)
    contributions = _source_contributions(source)
    contribution_food_links = sum(
        row["food_links"]
        for row in contributions
        if row["relation_iri"] == f"{PREDICATE}P31"
    )
    dataset_source_food_links = sum(
        row["food_links"]
        for row in contributions
        if row["relation_iri"] == f"{PREDICATE}P183197"
    )
    other_source_food_links = sum(
        row["food_links"]
        for row in contributions
        if row["relation_iri"] == f"{PREDICATE}P182001"
    )
    report = {
        "schema_version": 1,
        "source": _identity(source_file, source),
        "release": _identity(release_file, release),
        "capabilities": {
            name: {
                "source": source_metrics[name],
                "release": release_metrics[name],
                "delta": release_metrics[name] - source_metrics[name],
            }
            for name in source_metrics
        },
        "source_contributions": {
            "source_entity_count": len(contributions),
            "contribution_count": sum(
                row["relation_iri"] == f"{PREDICATE}P31" for row in contributions
            ),
            "dataset_source_count": sum(
                row["relation_iri"] == f"{PREDICATE}P183197"
                for row in contributions
            ),
            "contribution_food_link_count": contribution_food_links,
            "dataset_source_food_link_count": dataset_source_food_links,
            "other_source_food_link_count": other_source_food_links,
            "food_link_count": (
                contribution_food_links
                + dataset_source_food_links
                + other_source_food_links
            ),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_file = output_dir / "source-release-audit.json"
    markdown_file = output_dir / "source-release-audit.md"
    contributions_file = output_dir / "source-contributions.csv"
    checksums_file = output_dir / "SHA256SUMS"
    json_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(markdown_file, report)
    _write_contributions(contributions_file, contributions)
    _write_checksums(
        checksums_file,
        [json_file, markdown_file, contributions_file],
    )
    emit(f"Reports written to {output_dir}")
    return {
        **report["source_contributions"],
        "artifacts": [
            str(json_file),
            str(markdown_file),
            str(contributions_file),
            str(checksums_file),
        ],
    }


def _parse_graph(path: Path) -> Graph:
    """Parse one Turtle graph after validating its path."""
    if not path.is_file():
        raise FileNotFoundError(f"RDF graph does not exist: {path}")
    return Graph().parse(path, format="turtle")


def _identity(path: Path, graph: Graph) -> dict[str, object]:
    """Return the immutable identity and triple count of an RDF artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "file": str(path),
        "sha256": digest.hexdigest(),
        "triple_count": len(graph),
    }


def _capability_metrics(graph: Graph) -> dict[str, int]:
    """Count graph patterns corresponding to directly queryable capabilities."""
    numeric_value_unit_pairs = sum(
        1
        for subject in set(graph.subjects(NUMERIC_VALUE, None))
        if any(graph.objects(subject, UNIT))
    )
    standard_provenance_subjects = len(
        set(graph.subjects(DCTERMS.source, None))
        | set(graph.subjects(PROV.wasDerivedFrom, None))
    )
    external_links = sum(
        1
        for subject, predicate, target in graph
        if isinstance(subject, URIRef)
        and isinstance(target, URIRef)
        and (
            predicate in {SKOS.exactMatch, SKOS.closeMatch}
            or (
                predicate == RDF.type
                and str(target).startswith(EXTERNAL_CLASS_PREFIXES)
            )
        )
    )
    shape_triples = sum(
        1
        for subject, predicate, target in graph
        if any(
            isinstance(term, URIRef) and str(term).startswith(SHAPE_PREFIX)
            for term in (subject, predicate, target)
        )
    )
    return {
        "numeric_value_unit_pairs": numeric_value_unit_pairs,
        "standard_provenance_subjects": standard_provenance_subjects,
        "reviewed_external_link_assertions": external_links,
        "shacl_shape_triples": shape_triples,
        "declared_object_properties": sum(
            1 for _ in graph.subjects(RDF.type, OWL.ObjectProperty)
        ),
        "declared_datatype_properties": sum(
            1 for _ in graph.subjects(RDF.type, OWL.DatatypeProperty)
        ),
        "declared_named_individuals": sum(
            1 for _ in graph.subjects(RDF.type, OWL.NamedIndividual)
        ),
    }


def _source_contributions(graph: Graph) -> list[dict[str, object]]:
    """List labeled ORKG contributions that point to exported food resources."""
    rows: list[dict[str, object]] = []
    for relation in SOURCE_RELATIONS:
        for source in set(graph.subjects(relation, None)):
            targets = set(graph.objects(source, relation))
            labels = sorted(str(label) for label in graph.objects(source, RDFS.label))
            rows.append(
                {
                    "source_iri": str(source),
                    "label": labels[0] if labels else "",
                    "relation_iri": str(relation),
                    "food_links": len(targets),
                }
            )
    return sorted(rows, key=lambda row: (str(row["source_iri"]), str(row["relation_iri"])))


def _write_contributions(path: Path, rows: list[dict[str, object]]) -> None:
    """Write source contribution counts as a stable CSV table."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["source_iri", "label", "relation_iri", "food_links"],
        )
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, report: dict[str, object]) -> None:
    """Write a concise human-readable source-to-release comparison."""
    capabilities = report["capabilities"]
    lines = [
        "# Source-to-release capability audit",
        "",
        "| Capability | ORKG source | Release | Delta |",
        "|---|---:|---:|---:|",
    ]
    for name, values in capabilities.items():
        lines.append(
            f"| {name.replace('_', ' ')} | {values['source']:,} | "
            f"{values['release']:,} | {values['delta']:+,} |"
        )
    summary = report["source_contributions"]
    lines.extend(
        [
            "",
            "## Source contributions",
            "",
            f"- ORKG contributions: {summary['contribution_count']:,}",
            f"- Dataset sources: {summary['dataset_source_count']:,}",
            f"- Distinct source rows: {summary['source_entity_count']:,}",
            f"- Scientific-contribution food links: "
            f"{summary['contribution_food_link_count']:,}",
            f"- Dataset-source food links: "
            f"{summary['dataset_source_food_link_count']:,}",
            f"- Other-source food links: "
            f"{summary['other_source_food_link_count']:,}",
            f"- Food links across all source relations: "
            f"{summary['food_link_count']:,}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_checksums(path: Path, artifacts: list[Path]) -> None:
    """Write SHA-256 checksums for the frozen report artifacts."""
    lines = []
    for artifact in artifacts:
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        lines.append(f"{digest}  {artifact.name}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
