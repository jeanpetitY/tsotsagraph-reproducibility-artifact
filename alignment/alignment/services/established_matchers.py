"""Prepare auditable proxy datasets for established ontology matchers."""

from __future__ import annotations

import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

from rdflib import Namespace

from alignment.context.evaluation import load_gold
from alignment.context.splits import load_split_subjects
from alignment.kg.chebi import load_terms_snapshot
from alignment.kg.tsotsa import extract_tsotsa_terms
from alignment.utils.terms import Term


PROXY = Namespace("https://w3id.org/tsotsa/experiment/alignment-proxy/")


def prepare_established_matcher_proxy(
    graph_file: Path,
    graph_format: str,
    target_terms_file: Path,
    target_kind: str,
    gold_file: Path,
    split_file: Path,
    output_dir: Path,
    partition: str = "test",
) -> dict[str, object]:
    """Create a reversible class-to-class proxy alignment benchmark.

    Role:
        Adapt TSOTSA individual-to-class normalization to the homogeneous
        class-to-class interface expected by established ontology matchers.
        The transformation preserves labels and aliases but does not claim
        that the original individuals are ontology classes or equivalent to
        their targets.

    Args:
        graph_file: Frozen TSOTSAGraph RDF snapshot.
        graph_format: RDFLib format of the TSOTSAGraph snapshot.
        target_terms_file: Frozen target lexical snapshot in JSONL format.
        target_kind: Target term kind retained in the proxy ontology.
        gold_file: Expert-reviewed source-target decisions.
        split_file: Leakage-safe development/test split manifest.
        output_dir: Destination for ontologies, reference, maps, and manifest.
        partition: Split partition represented by source proxy classes.

    Returns:
        Counts, transformation disclosure, checksums, and artifact paths.

    Raises:
        ValueError: If split sources, accepted targets, or target terms are
            missing from the frozen inputs.
    """
    subjects = load_split_subjects(split_file, partition)
    source_terms = {
        term.iri: term
        for term in extract_tsotsa_terms(graph_file, graph_format)
        if term.iri in subjects
    }
    missing_sources = subjects - set(source_terms)
    if missing_sources:
        raise ValueError(
            f"{len(missing_sources)} split sources are absent from TSOTSAGraph"
        )

    target_terms = {
        term.iri: term
        for term in load_terms_snapshot(target_terms_file)
        if term.kind == target_kind
    }
    if not target_terms:
        raise ValueError(f"No target terms found for kind {target_kind!r}")

    gold = load_gold(gold_file)
    accepted_pairs = sorted(
        (source, target)
        for source in subjects
        for target, status in gold.get(source, {}).items()
        if status == "accepted"
    )
    missing_targets = {
        target for _, target in accepted_pairs if target not in target_terms
    }
    if missing_targets:
        raise ValueError(
            f"{len(missing_targets)} accepted targets are absent from target terms"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    source_file = output_dir / "source-proxy.owl"
    target_file = output_dir / "target-proxy.owl"
    reference_file = output_dir / "reference.tsv"
    oaei_reference_file = output_dir / "reference.rdf"
    entity_map_file = output_dir / "entity-map.csv"
    manifest_file = output_dir / "manifest.json"

    source_map = _write_proxy_ontology(
        source_file, source_terms.values(), "source", "TSOTSA source proxy"
    )
    target_map = _write_proxy_ontology(
        target_file, target_terms.values(), "target", "External target proxy"
    )
    _write_reference(reference_file, accepted_pairs, source_map, target_map)
    _write_oaei_reference(
        oaei_reference_file,
        accepted_pairs,
        source_map,
        target_map,
    )
    _write_entity_map(entity_map_file, source_terms, target_terms, source_map, target_map)

    manifest: dict[str, object] = {
        "schema_version": 1,
        "partition": partition,
        "source_count": len(source_terms),
        "target_count": len(target_terms),
        "accepted_reference_count": len(accepted_pairs),
        "target_kind": target_kind,
        "task_semantics": "TSOTSA individual-to-external-class rdf:type prediction",
        "proxy_semantics": "class-to-class equivalence used only as matcher I/O",
        "limitations": [
            "Proxy owl:Class declarations do not change the source KG semantics.",
            "Matcher equivalence output is mapped back to rdf:type for evaluation.",
            "The proxy preserves labels and aliases but not full graph structure.",
        ],
        "inputs": {
            "graph": _file_record(graph_file),
            "target_terms": _file_record(target_terms_file),
            "gold": _file_record(gold_file),
            "split": _file_record(split_file),
        },
        "artifacts": {},
    }
    artifacts = [
        source_file,
        target_file,
        reference_file,
        oaei_reference_file,
        entity_map_file,
    ]
    manifest["artifacts"] = {
        path.name: _file_record(path) for path in artifacts
    }
    manifest_file.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {**manifest, "manifest": str(manifest_file)}


def _write_proxy_ontology(
    path: Path,
    terms: object,
    side: str,
    title: str,
) -> dict[str, str]:
    """Serialize one lexical proxy ontology and return its reversible map.

    Args:
        path: Destination RDF/XML file.
        terms: Iterable of canonical terms.
        side: Proxy namespace segment, either source or target.
        title: Human-readable ontology label.

    Returns:
        Mapping from original entity IRI to proxy class IRI.
    """
    rdf_ns = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
    owl_ns = "http://www.w3.org/2002/07/owl#"
    rdfs_ns = "http://www.w3.org/2000/01/rdf-schema#"
    skos_ns = "http://www.w3.org/2004/02/skos/core#"
    prov_ns = "http://www.w3.org/ns/prov#"
    ET.register_namespace("rdf", rdf_ns)
    ET.register_namespace("owl", owl_ns)
    ET.register_namespace("rdfs", rdfs_ns)
    ET.register_namespace("skos", skos_ns)
    ET.register_namespace("prov", prov_ns)
    root = ET.Element(f"{{{rdf_ns}}}RDF")
    ontology = ET.SubElement(
        root,
        f"{{{owl_ns}}}Ontology",
        {f"{{{rdf_ns}}}about": f"{PROXY}{side}"},
    )
    ontology_label = ET.SubElement(ontology, f"{{{rdfs_ns}}}label")
    ontology_label.set("{http://www.w3.org/XML/1998/namespace}lang", "en")
    ontology_label.text = title
    mapping = {}
    for term in sorted(terms, key=lambda value: value.iri):
        proxy_iri = f"{PROXY}{side}/{quote(term.iri, safe='')}"
        mapping[term.iri] = proxy_iri
        element = ET.SubElement(
            root,
            f"{{{owl_ns}}}Class",
            {f"{{{rdf_ns}}}about": proxy_iri},
        )
        ET.SubElement(element, f"{{{rdfs_ns}}}label").text = term.label
        ET.SubElement(
            element,
            f"{{{prov_ns}}}wasDerivedFrom",
            {f"{{{rdf_ns}}}resource": term.iri},
        )
        for alias in sorted(set(term.aliases)):
            if alias and alias != term.label:
                ET.SubElement(element, f"{{{skos_ns}}}altLabel").text = alias
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return mapping


def _write_reference(
    path: Path,
    pairs: list[tuple[str, str]],
    source_map: dict[str, str],
    target_map: dict[str, str],
) -> None:
    """Write accepted proxy correspondences as a neutral TSV reference.

    Args:
        path: Destination TSV file.
        pairs: Accepted original source-target pairs.
        source_map: Original-to-proxy source IRI map.
        target_map: Original-to-proxy target IRI map.

    Returns:
        None.
    """
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("source_proxy_iri", "target_proxy_iri", "relation"))
        for source, target in pairs:
            writer.writerow((source_map[source], target_map[target], "="))


def _write_oaei_reference(
    path: Path,
    pairs: list[tuple[str, str]],
    source_map: dict[str, str],
    target_map: dict[str, str],
) -> None:
    """Write accepted correspondences in the OAEI Alignment RDF format.

    Args:
        path: Destination RDF/XML alignment file.
        pairs: Accepted original source-target pairs.
        source_map: Original-to-proxy source IRI map.
        target_map: Original-to-proxy target IRI map.

    Returns:
        None.
    """
    alignment_ns = "http://knowledgeweb.semanticweb.org/heterogeneity/alignment#"
    rdf_ns = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
    xsd_ns = "http://www.w3.org/2001/XMLSchema#"
    ET.register_namespace("", alignment_ns)
    ET.register_namespace("rdf", rdf_ns)
    root = ET.Element(f"{{{rdf_ns}}}RDF")
    alignment = ET.SubElement(root, f"{{{alignment_ns}}}Alignment")
    ET.SubElement(alignment, f"{{{alignment_ns}}}xml").text = "yes"
    ET.SubElement(alignment, f"{{{alignment_ns}}}level").text = "0"
    ET.SubElement(alignment, f"{{{alignment_ns}}}type").text = "??"
    for source, target in pairs:
        mapping = ET.SubElement(alignment, f"{{{alignment_ns}}}map")
        cell = ET.SubElement(mapping, f"{{{alignment_ns}}}Cell")
        ET.SubElement(
            cell,
            f"{{{alignment_ns}}}entity1",
            {f"{{{rdf_ns}}}resource": source_map[source]},
        )
        ET.SubElement(
            cell,
            f"{{{alignment_ns}}}entity2",
            {f"{{{rdf_ns}}}resource": target_map[target]},
        )
        ET.SubElement(cell, f"{{{alignment_ns}}}relation").text = "="
        measure = ET.SubElement(
            cell,
            f"{{{alignment_ns}}}measure",
            {f"{{{rdf_ns}}}datatype": f"{xsd_ns}float"},
        )
        measure.text = "1.0"
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _write_entity_map(
    path: Path,
    source_terms: dict[str, Term],
    target_terms: dict[str, Term],
    source_map: dict[str, str],
    target_map: dict[str, str],
) -> None:
    """Write the complete reversible map between proxy and original entities.

    Args:
        path: Destination CSV file.
        source_terms: Source terms keyed by original IRI.
        target_terms: Target terms keyed by original IRI.
        source_map: Original-to-proxy source IRI map.
        target_map: Original-to-proxy target IRI map.

    Returns:
        None.
    """
    fields = ("side", "proxy_iri", "original_iri", "label", "kind")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for side, terms, mapping in (
            ("source", source_terms, source_map),
            ("target", target_terms, target_map),
        ):
            for iri, term in sorted(terms.items()):
                writer.writerow({
                    "side": side,
                    "proxy_iri": mapping[iri],
                    "original_iri": iri,
                    "label": term.label,
                    "kind": term.kind,
                })


def _file_record(path: Path) -> dict[str, object]:
    """Return path, byte size, and SHA-256 for an artifact.

    Args:
        path: Existing input or generated file.

    Returns:
        File provenance record.
    """
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
