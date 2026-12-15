import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Sequence

from rdflib import BNode, Graph, Literal, RDF, RDFS, OWL, URIRef
from rdflib.compare import to_canonical_graph
from rdflib.plugins.serializers.turtle import TurtleSerializer
from rdflib.term import Node

from fao_observations import add_fao_observation_layer
from retrieve import (
    LOCAL_CLASS_CONSTRAINTS,
    DCTERMS_SOURCE_IRI,
    GENERATED_OWL_DECLARATION_TYPES,
    OWL_DISJOINT_WITH_IRI,
    ORKG_CLASS_PREFIX,
    ORKG_PREDICATE_PREFIX,
    PROPERTY_SCHEMA,
    PROV_WAS_DERIVED_FROM_IRI,
    RDFLIB_FORMATS,
    SHACL_PREFIX,
    TEMPLATE_CONSTRAINTS,
    TSOTSA_AXIOM_PREFIX,
    TSOTSA_DATASET_SOURCE_PREFIX,
    TSOTSA_GRAPH_IRI,
    TSOTSA_NAME_VALUE_PREFIX,
    TSOTSA_QUANTITY_VALUE_PREFIX,
    TSOTSA_SHAPE_PREFIX,
    TSOTSA_UNIT_PREFIX,
    RetrieveService,
)
from src.core.config import Settings


RELEASE_FORMATS = ["ttl", "nt", "rdf", "owl", "jsonld"]
RELEASES_DIR = Path(__file__).resolve().parent / "releases"
SOURCE_FORMAT_BY_SUFFIX = {
    ".ttl": "turtle",
    ".nt": "nt",
    ".rdf": "xml",
    ".owl": "xml",
    ".jsonld": "json-ld",
}
MAPPING_FILE_SUFFIXES = set(SOURCE_FORMAT_BY_SUFFIX)


class DeterministicTurtleSerializer(TurtleSerializer):
    """Serialize Turtle object lists in a stable RDF-term order."""

    def objectList(self, objects: Sequence[Node]) -> None:
        """Write predicate objects in deterministic lexical order.

        Args:
            objects: RDF objects associated with the current subject and predicate.
        """
        super().objectList(sorted(objects, key=lambda term: term.n3()))


def normalize_version(version: str) -> str:
    """Return a canonical release version prefixed with ``v``."""
    clean_version = version.strip()
    if not clean_version:
        raise ValueError("Release version must not be empty.")
    return clean_version if clean_version.startswith("v") else f"v{clean_version}"


def file_sha256(path: Path) -> str:
    """Compute the SHA-256 checksum of a file without loading it fully in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_entry(path: Path, release_dir: Path) -> dict:
    """Build manifest metadata for one release artifact."""
    return {
        "path": str(path.relative_to(release_dir)),
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def canonical_serialization_graph(graph: Graph) -> Graph:
    """Return a canonical graph with deterministic blank nodes and namespaces.

    Args:
        graph: RDF graph whose semantics must be preserved for serialization.

    Returns:
        Independent graph prepared for stable byte-level serialization.
    """
    has_blank_nodes = any(
        isinstance(term, BNode)
        for triple in graph
        for term in triple
    )
    canonical = to_canonical_graph(graph) if has_blank_nodes else graph
    prepared = Graph()

    for prefix, namespace in sorted(
        graph.namespaces(), key=lambda item: (item[0] or "", str(item[1]))
    ):
        prepared.bind(prefix, namespace, replace=True)

    for triple in canonical:
        prepared.add(triple)

    uri_terms = {
        term
        for triple in prepared
        for term in triple
        if isinstance(term, URIRef)
    }
    for term in sorted(uri_terms, key=str):
        try:
            prepared.compute_qname(term)
        except ValueError:
            # Some valid absolute IRIs, such as a namespace root, have no
            # splittable local name and must remain serialized in full.
            continue

    return prepared


def serialize_snapshot(graph: Graph, output_path: Path, rdf_format: str) -> None:
    """Serialize an RDF graph deterministically to one release artifact.

    Args:
        graph: In-memory RDF graph to serialize without semantic modification.
        output_path: Destination file for the release artifact.
        rdf_format: Release format key defined in ``RDFLIB_FORMATS``.
    """
    rdflib_format = RDFLIB_FORMATS[rdf_format]
    prepared = canonical_serialization_graph(graph)
    if rdflib_format == "turtle":
        with output_path.open("wb") as output_stream:
            DeterministicTurtleSerializer(prepared).serialize(
                output_stream,
                encoding="utf-8",
            )
        return

    prepared.serialize(destination=output_path, format=rdflib_format)


def write_json(path: Path, data: dict) -> None:
    """Write a JSON document with stable UTF-8 formatting."""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_checksums(release_dir: Path, files: list[Path]) -> Path:
    """Write SHA-256 checksums for release files and return the checksum path."""
    checksum_path = release_dir / "SHA256SUMS"
    lines = [
        f"{file_sha256(path)}  {path.relative_to(release_dir)}"
        for path in sorted(files)
    ]
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checksum_path


def validate_release_snapshot(stats: dict) -> None:
    """Reject releases that contain generated schema but no ORKG source data."""
    food_resources = stats["food_stats"]["food_entities"]["food_resources"]
    source_assertions = stats["graph_stats"]["triple_origin"]["source_assertions"]

    if food_resources == 0 or source_assertions == 0:
        raise RuntimeError(
            "Release snapshot does not contain ORKG source data "
            f"(food_resources={food_resources}, source_assertions={source_assertions}). "
            "Aborting to avoid publishing a schema-only release."
        )


def parse_snapshot(snapshot_file: Path) -> Graph:
    """Parse an existing RDF snapshot using its file extension."""
    if not snapshot_file.exists():
        raise FileNotFoundError(f"Snapshot file not found at {snapshot_file}.")

    source_format = SOURCE_FORMAT_BY_SUFFIX.get(snapshot_file.suffix.lower())
    if source_format is None:
        supported_extensions = ", ".join(sorted(SOURCE_FORMAT_BY_SUFFIX))
        raise ValueError(
            f"Unsupported snapshot extension '{snapshot_file.suffix}'. "
            f"Use one of: {supported_extensions}."
        )

    graph = Graph()
    graph.parse(snapshot_file, format=source_format)
    return graph


def parse_mapping_graph(mapping_file: Path) -> Graph:
    """Parse an RDF mapping file using its file extension."""
    return parse_snapshot(mapping_file)


def discover_mapping_files(
    mappings_dir: Path | None = None,
    mapping_files: list[Path] | None = None,
) -> list[Path]:
    """Return sorted RDF mapping files from a directory plus explicit files."""
    discovered_files = []

    if mappings_dir is not None:
        if not mappings_dir.exists():
            raise FileNotFoundError(f"Mappings directory not found at {mappings_dir}.")
        if not mappings_dir.is_dir():
            raise ValueError(f"Mappings path is not a directory: {mappings_dir}.")
        discovered_files.extend(
            path
            for path in mappings_dir.iterdir()
            if path.is_file() and path.suffix.lower() in MAPPING_FILE_SUFFIXES
        )

    if mapping_files:
        discovered_files.extend(mapping_files)

    unique_files = {path.resolve(): path for path in discovered_files}
    return sorted(unique_files.values(), key=lambda path: str(path))


def load_mapping_layers(mapping_files: list[Path]) -> tuple[Graph, list[dict]]:
    """Load mapping RDF files and return their union plus per-file metadata."""
    mapping_graph = Graph()
    mapping_layers = []

    for mapping_file in mapping_files:
        graph = parse_mapping_graph(mapping_file)
        for triple in graph:
            mapping_graph.add(triple)
        mapping_layers.append(
            {
                "source_file": str(mapping_file),
                "filename": mapping_file.name,
                "triples": len(graph),
            }
        )

    return mapping_graph, mapping_layers


def create_live_snapshot(service: RetrieveService, ttl_path: Path) -> Graph:
    """Download a live source-only ORKG snapshot and parse it as Turtle."""
    service.export_orkg_source_graph(output_file=ttl_path, rdf_format="ttl")
    graph = Graph()
    graph.parse(ttl_path, format="turtle")
    return graph


def copy_graph(graph: Graph) -> Graph:
    """Return an independent in-memory copy of an RDF graph."""
    copied_graph = Graph()
    for triple in graph:
        copied_graph.add(triple)
    return copied_graph


def add_graph_metadata(graph: Graph) -> None:
    """Add TSOTSA graph identity and provenance metadata."""
    graph.add((TSOTSA_GRAPH_IRI, RDF.type, OWL.Ontology))
    graph.add((TSOTSA_GRAPH_IRI, RDFS.label, Literal("TSOTSA Food Knowledge Graph")))
    graph.add((TSOTSA_GRAPH_IRI, URIRef(DCTERMS_SOURCE_IRI), URIRef("https://orkg.org/triplestore")))
    graph.add((TSOTSA_GRAPH_IRI, URIRef(PROV_WAS_DERIVED_FROM_IRI), URIRef("https://orkg.org/")))


def add_property_schema(graph: Graph) -> None:
    """Add generated domain/range axioms for core TSOTSA food properties."""
    for item in PROPERTY_SCHEMA:
        predicate = item["predicate"]
        domain = item["domain"]
        range_ = item["range"]

        graph.add((predicate, RDFS.domain, domain))
        graph.add((predicate, RDFS.range, range_))
        graph.add((domain, RDF.type, OWL.Class))
        graph.add((domain, RDFS.label, Literal(item["domain_label"])))
        graph.add((range_, RDFS.label, Literal(item["range_label"])))
        if str(range_).startswith(ORKG_CLASS_PREFIX):
            graph.add((range_, RDF.type, OWL.Class))


def add_template_constraints(graph: Graph) -> None:
    """Add generated SHACL constraints that mirror ORKG food templates."""
    sh_node_shape = URIRef(f"{SHACL_PREFIX}NodeShape")
    sh_property_shape = URIRef(f"{SHACL_PREFIX}PropertyShape")
    sh_target_class = URIRef(f"{SHACL_PREFIX}targetClass")
    sh_property = URIRef(f"{SHACL_PREFIX}property")
    sh_path = URIRef(f"{SHACL_PREFIX}path")
    sh_class = URIRef(f"{SHACL_PREFIX}class")
    sh_datatype = URIRef(f"{SHACL_PREFIX}datatype")
    sh_node_kind = URIRef(f"{SHACL_PREFIX}nodeKind")
    sh_min_count = URIRef(f"{SHACL_PREFIX}minCount")
    sh_max_count = URIRef(f"{SHACL_PREFIX}maxCount")

    for item in TEMPLATE_CONSTRAINTS:
        node_shape = URIRef(f"{TSOTSA_SHAPE_PREFIX}{item['shape']}")
        property_shape = URIRef(f"{TSOTSA_SHAPE_PREFIX}{item['property_shape']}")
        target_class = item["target_class"]
        predicate = item["predicate"]
        value = item["value"]

        graph.add((node_shape, RDF.type, sh_node_shape))
        graph.add((node_shape, RDFS.label, Literal(item["target_label"])))
        graph.add((node_shape, sh_target_class, target_class))
        graph.add((node_shape, sh_property, property_shape))
        graph.add((property_shape, RDF.type, sh_property_shape))
        graph.add((property_shape, RDFS.label, Literal(item["predicate_label"])))
        graph.add((property_shape, sh_path, predicate))
        graph.add((property_shape, sh_min_count, Literal(item["min_count"])))
        graph.add((target_class, RDF.type, OWL.Class))
        graph.add((target_class, RDFS.label, Literal(item["target_label"])))
        graph.add((predicate, RDFS.label, Literal(item["predicate_label"])))

        if item["max_count"] is not None:
            graph.add((property_shape, sh_max_count, Literal(item["max_count"])))
        if item["value_kind"] == "class":
            graph.add((property_shape, sh_class, value))
            graph.add((value, RDF.type, OWL.Class))
            graph.add((value, RDFS.label, Literal(item["value_label"])))
        elif item["value_kind"] == "datatype":
            graph.add((property_shape, sh_datatype, value))
        elif item["value_kind"] == "node":
            graph.add((property_shape, sh_node_kind, value))


def add_local_constraints(graph: Graph) -> None:
    """Add TSOTSA-local OWL quality constraints to the release graph."""
    owl_disjoint_with = URIRef(OWL_DISJOINT_WITH_IRI)
    for constraint in LOCAL_CLASS_CONSTRAINTS:
        classes = constraint["classes"]
        for left_index, left_class in enumerate(classes):
            graph.add((left_class, RDF.type, OWL.Class))
            for right_class in classes[left_index + 1:]:
                graph.add((right_class, RDF.type, OWL.Class))
                graph.add((left_class, owl_disjoint_with, right_class))


def remove_generated_release_layers(graph: Graph) -> int:
    """Remove prior TSOTSA enrichment before rebuilding the final layer.

    The immutable input artifact is copied before this function is called. This
    cleanup therefore affects only the new final graph and makes releases built
    from an older enriched snapshot idempotent.

    Args:
        graph: Mutable copy used to construct the final release graph.

    Returns:
        Number of prior generated triples removed.
    """
    removed = set()
    for subject in set(graph.subjects()):
        subject_text = str(subject)
        if (
            subject == TSOTSA_GRAPH_IRI
            or subject_text.startswith(TSOTSA_SHAPE_PREFIX)
            or subject_text.startswith(TSOTSA_AXIOM_PREFIX)
        ):
            removed.update(graph.triples((subject, None, None)))

    for predicate in set(graph.predicates()):
        if not str(predicate).startswith(ORKG_PREDICATE_PREFIX):
            continue
        removed.update(graph.triples((predicate, RDFS.domain, None)))
        removed.update(graph.triples((predicate, RDFS.range, None)))

    for declaration_type in GENERATED_OWL_DECLARATION_TYPES:
        removed.update(graph.triples((None, RDF.type, URIRef(declaration_type))))

    disjoint = URIRef(OWL_DISJOINT_WITH_IRI)
    for constraint in LOCAL_CLASS_CONSTRAINTS:
        classes = constraint["classes"]
        for left_index, left_class in enumerate(classes):
            for right_class in classes[left_index + 1:]:
                triple = (left_class, disjoint, right_class)
                if triple in graph:
                    removed.add(triple)

    for triple in removed:
        graph.remove(triple)
    return len(removed)


def build_release_layer_stats(
    source_graph: Graph,
    final_graph: Graph,
    mapping_graph: Graph | None = None,
) -> dict:
    """Build exact source/addition counters for a release graph."""
    generated_graph = final_graph - source_graph
    removed_graph = source_graph - final_graph
    mapping_triples = len(mapping_graph or Graph())
    layer_counts = {
        "metadata_triples": 0,
        "property_schema_triples": 0,
        "orkg_template_constraint_triples": 0,
        "tsotsa_local_constraint_triples": 0,
        "normalization_triples": 0,
        "entity_provenance_triples": 0,
        "provenance_metadata_triples": 0,
        "mapping_triples": mapping_triples,
        "other_generated_triples": 0,
    }

    for subject, predicate, obj in generated_graph:
        if mapping_graph is not None and (subject, predicate, obj) in mapping_graph:
            continue

        subject_text = str(subject)
        predicate_text = str(predicate)
        if subject_text == str(TSOTSA_GRAPH_IRI):
            layer_counts["metadata_triples"] += 1
        elif subject_text.startswith(
            (TSOTSA_QUANTITY_VALUE_PREFIX, TSOTSA_NAME_VALUE_PREFIX, TSOTSA_UNIT_PREFIX)
        ) or str(obj).startswith(
            (TSOTSA_QUANTITY_VALUE_PREFIX, TSOTSA_NAME_VALUE_PREFIX, TSOTSA_UNIT_PREFIX)
        ):
            layer_counts["normalization_triples"] += 1
        elif predicate_text == PROV_WAS_DERIVED_FROM_IRI:
            layer_counts["entity_provenance_triples"] += 1
        elif subject_text.startswith(TSOTSA_DATASET_SOURCE_PREFIX):
            layer_counts["provenance_metadata_triples"] += 1
        elif predicate_text in {
            "http://www.w3.org/2000/01/rdf-schema#domain",
            "http://www.w3.org/2000/01/rdf-schema#range",
        }:
            layer_counts["property_schema_triples"] += 1
        elif subject_text.startswith(TSOTSA_SHAPE_PREFIX) or predicate_text.startswith(SHACL_PREFIX):
            layer_counts["orkg_template_constraint_triples"] += 1
        elif (
            subject_text.startswith(TSOTSA_AXIOM_PREFIX)
            or predicate_text == OWL_DISJOINT_WITH_IRI
        ):
            layer_counts["tsotsa_local_constraint_triples"] += 1
        else:
            layer_counts["other_generated_triples"] += 1

    return {
        "orkg_source_triples": len(source_graph),
        "generated_triples": len(generated_graph),
        "removed_or_rewritten_source_triples": len(removed_graph),
        "final_triples": len(final_graph),
        **layer_counts,
    }


def build_release(
    version: str,
    output_dir: Path = RELEASES_DIR,
    snapshot_file: Path | None = None,
    foodon_mappings_file: Path | None = None,
    mappings_dir: Path | None = None,
    provenance_file: Path | None = None,
    fao_source_dir: Path | None = None,
    all_formats: bool = False,
) -> Path:
    """Create an immutable release directory from a live or local RDF snapshot.

    Args:
        version: Semantic release identifier, with or without a leading ``v``.
        output_dir: Parent directory receiving the immutable release folder.
        snapshot_file: Optional frozen ORKG RDF input instead of a live export.
        foodon_mappings_file: Deprecated single-file mapping input.
        mappings_dir: Optional directory containing reviewed RDF mappings.
        provenance_file: Optional frozen incoming ORKG provenance supplement.
        fao_source_dir: Optional grouped FAO JSON source used to add row-level
            composition observations and preserve measurement context.
        all_formats: Serialize every supported RDF format instead of Turtle only.

    Returns:
        Path to the completed immutable release directory.
    """
    release_version = normalize_version(version)
    release_dir = output_dir / release_version
    temp_dir = output_dir / f".{release_version}.tmp"

    if release_dir.exists():
        raise FileExistsError(
            f"Release {release_version} already exists at {release_dir}. "
            "Release directories are immutable."
        )
    if temp_dir.exists():
        shutil.rmtree(temp_dir)

    temp_dir.mkdir(parents=True)
    service = RetrieveService()
    settings = Settings.from_env()
    created_at = datetime.now(UTC).isoformat()

    try:
        source_ttl_path = temp_dir / f"tsotsa_food_kg_{release_version}.source.orkg.ttl"
        ttl_path = temp_dir / f"tsotsa_food_kg_{release_version}.ttl"
        input_snapshot_output = None
        archived_fao_sources: list[Path] = []
        if snapshot_file is None:
            source_graph = create_live_snapshot(service, source_ttl_path)
            source = {
                "type": "live_orkg_sparql",
                "orkg_sparql_endpoint": settings.orkg_sparql_endpoint,
            }
        else:
            source_graph = parse_snapshot(snapshot_file)
            input_snapshot_dir = temp_dir / "inputs"
            input_snapshot_dir.mkdir()
            input_snapshot_output = input_snapshot_dir / snapshot_file.name
            shutil.copy2(snapshot_file, input_snapshot_output)
            source = {
                "type": "local_snapshot_file",
                "snapshot_file": str(snapshot_file),
            }

        source_cleanup_removed_triples = remove_generated_release_layers(source_graph)

        provenance_output_file = None
        if provenance_file is not None:
            provenance_graph = parse_snapshot(provenance_file)
            for triple in provenance_graph:
                source_graph.add(triple)
            provenance_output_dir = temp_dir / "provenance"
            provenance_output_dir.mkdir()
            provenance_output_file = provenance_output_dir / provenance_file.name
            shutil.copy2(provenance_file, provenance_output_file)
            source["provenance_snapshot_file"] = str(provenance_file)
            source["provenance_snapshot_triples"] = len(provenance_graph)
        serialize_snapshot(source_graph, source_ttl_path, "ttl")

        explicit_mapping_files = [foodon_mappings_file] if foodon_mappings_file else []
        mapping_files = discover_mapping_files(
            mappings_dir=mappings_dir,
            mapping_files=explicit_mapping_files,
        )
        mapping_graph, mapping_layers = load_mapping_layers(mapping_files)
        mapping_output_files = []
        if mapping_files:
            mappings_output_dir = temp_dir / "mappings"
            mappings_output_dir.mkdir()
            for mapping_file in mapping_files:
                mapping_output_path = mappings_output_dir / mapping_file.name
                shutil.copy2(mapping_file, mapping_output_path)
                mapping_output_files.append(mapping_output_path)

        graph = copy_graph(source_graph)
        refreshed_generated_triples = remove_generated_release_layers(graph)
        add_graph_metadata(graph)
        add_property_schema(graph)
        add_template_constraints(graph)
        add_local_constraints(graph)
        if mapping_graph:
            for triple in mapping_graph:
                graph.add(triple)
        normalization_stats = service.normalize_template_values(graph)
        normalization_stats["refreshed_generated_triples"] = refreshed_generated_triples
        fao_observation_stats = None
        if fao_source_dir is not None:
            fao_observation_stats = add_fao_observation_layer(graph, fao_source_dir)
            fao_input_dir = temp_dir / "inputs" / "fao-west-africa-2019"
            fao_input_dir.mkdir(parents=True, exist_ok=True)
            for source_file in sorted(fao_source_dir.glob("*.json")):
                archived_source = fao_input_dir / source_file.name
                shutil.copy2(source_file, archived_source)
                archived_fao_sources.append(archived_source)
        service.normalize_owl_compatibility(graph)
        serialize_snapshot(graph, ttl_path, "ttl")

        layer_stats = build_release_layer_stats(source_graph, graph, mapping_graph)
        layer_stats["prior_generated_triples_removed_from_input"] = (
            source_cleanup_removed_triples
        )
        stats = {
            "version": release_version,
            "created_at": created_at,
            "layers": layer_stats,
            "normalization": normalization_stats,
            "source": {
                "food_stats": service.build_food_stats(source_graph),
                "graph_stats": service.build_graph_stats(source_graph),
            },
            "final": {
                "food_stats": service.build_food_stats(graph),
                "graph_stats": service.build_graph_stats(graph),
            },
        }
        validate_release_snapshot(stats["final"])

        graph_files = [source_ttl_path, ttl_path]
        if input_snapshot_output is not None:
            graph_files.append(input_snapshot_output)
        if provenance_output_file is not None:
            graph_files.append(provenance_output_file)
        graph_files.extend(mapping_output_files)
        graph_files.extend(archived_fao_sources)
        release_formats = RELEASE_FORMATS if all_formats else ["ttl"]
        for rdf_format in release_formats:
            if rdf_format == "ttl":
                continue
            extension = {
                "nt": ".nt",
                "rdf": ".rdf",
                "owl": ".owl",
                "jsonld": ".jsonld",
            }[rdf_format]
            output_path = temp_dir / f"tsotsa_food_kg_{release_version}{extension}"
            serialize_snapshot(graph, output_path, rdf_format)
            graph_files.append(output_path)

        stats_path = temp_dir / "stats.json"
        write_json(stats_path, stats)

        manifest = {
            "version": release_version,
            "created_at": created_at,
            "source": source,
            "corpus_provenance": {
                "orkg_contributions": {
                    "origin": "scientific articles curated in ORKG",
                    "incoming_source_relations": ["P31", "P182001", "P183197"],
                },
                "fao_west_africa": {
                    "origin": "West African Food Composition Table 2019",
                    "orkg_article": "http://orkg.org/orkg/resource/R708567",
                    "orkg_dataset": "http://orkg.org/orkg/resource/R1696184",
                },
                "orkg_usda_collection": {
                    "orkg_class": "http://orkg.org/orkg/class/C123036",
                    "orkg_collection": "http://orkg.org/orkg/resource/wikidata:Q7866384",
                    "underlying_image_datasets": [
                        "FruitVeg81",
                        "Food-101",
                        "UEC FOOD 256",
                    ],
                    "semantic_note": (
                        "The legacy ORKG USDA grouping identifies an image-label "
                        "collection; it is not provenance from USDA FoodData Central."
                    ),
                },
            },
            "alignment": {
                "mappings_dir": str(mappings_dir) if mappings_dir else None,
                "legacy_foodon_mappings_file": (
                    str(foodon_mappings_file) if foodon_mappings_file else None
                ),
                "mapping_file_count": len(mapping_layers),
                "mapping_triples": len(mapping_graph),
                "mapping_layers": mapping_layers,
            },
            "fao_observation_layer": {
                "enabled": fao_observation_stats is not None,
                "source_dir": str(fao_source_dir) if fao_source_dir else None,
                "statistics": fao_observation_stats,
                "semantic_note": (
                    "Row-level observations preserve food-component-value-area "
                    "associations from the FAO/INFOODS source table."
                    if fao_observation_stats is not None
                    else None
                ),
            },
            "export_policy": {
                "all_formats": all_formats,
                "root_classes": [
                    "orkgc:C34019",
                    "orkgc:C34009",
                ],
                "selection_groups": service.food_selection_groups,
                "resource_batch_size": 25,
                "linked_resource_depth": 2,
                "notes": [
                    "The release contains a source-only ORKG snapshot and a final enriched graph.",
                    "By default only Turtle is generated; pass --all to generate every configured RDF serialization.",
                    "When --all is used, other serializations are derived from the final enriched RDF graph.",
                    "The export follows direct linked ORKG resources and their ORKG neighbors up to depth 2.",
                    "Domain and range axioms are generated for key TSOTSA food properties.",
                    "ORKG template constraints are represented as generated SHACL shapes.",
                    "Literal template values are normalized only in the enriched graph; the source snapshot is preserved unchanged.",
                    "A supplied input snapshot is archived byte-for-byte under inputs/; the source-only layer is a cleaned derivative with frozen provenance merged in.",
                    "Incoming ORKG article and dataset links are materialized as entity-level PROV-O derivations.",
                    "TSOTSA local quality constraints are reported separately in stats.layers.",
                    "Reviewed mappings are included only when mapping files are provided.",
                    "Row-level FAO observations are generated only when --fao-source-dir is provided.",
                ],
            },
            "statistics": stats,
            "files": [file_entry(path, temp_dir) for path in graph_files + [stats_path]],
        }
        manifest_path = temp_dir / "manifest.json"
        write_json(manifest_path, manifest)

        checksum_path = write_checksums(temp_dir, graph_files + [stats_path, manifest_path])
        manifest["checksum_file"] = str(checksum_path.relative_to(temp_dir))
        write_json(manifest_path, manifest)
        write_checksums(temp_dir, graph_files + [stats_path, manifest_path])

        temp_dir.rename(release_dir)
        return release_dir
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def main() -> None:
    """Parse command-line arguments and create a release."""
    parser = argparse.ArgumentParser(description="Create an immutable TSOTSA graph release.")
    parser.add_argument("--version", required=True, help="Release version, for example 1.0.0")
    parser.add_argument(
        "--output-dir",
        default=str(RELEASES_DIR),
        help="Directory where immutable release folders are created.",
    )
    parser.add_argument(
        "--snapshot-file",
        type=Path,
        help="Existing RDF snapshot to release instead of querying the live ORKG triplestore.",
    )
    parser.add_argument(
        "--foodon-mappings",
        type=Path,
        help="Deprecated alias for a single reviewed FoodOn mapping RDF file.",
    )
    parser.add_argument(
        "--mappings-dir",
        type=Path,
        help="Directory containing reviewed RDF mapping files to include in the final release graph.",
    )
    parser.add_argument(
        "--provenance-file",
        type=Path,
        help="Frozen RDF supplement containing incoming ORKG article/dataset links.",
    )
    parser.add_argument(
        "--fao-source-dir",
        type=Path,
        help=(
            "Grouped FAO JSON source directory used to generate row-level "
            "food-composition observations."
        ),
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate all RDF serializations. By default only Turtle artifacts are created.",
    )
    args = parser.parse_args()

    release_dir = build_release(
        version=args.version,
        output_dir=Path(args.output_dir),
        snapshot_file=args.snapshot_file,
        foodon_mappings_file=args.foodon_mappings,
        mappings_dir=args.mappings_dir,
        provenance_file=args.provenance_file,
        fao_source_dir=args.fao_source_dir,
        all_formats=args.all,
    )
    print(f"Release created at {release_dir}")


if __name__ == "__main__":
    main()
