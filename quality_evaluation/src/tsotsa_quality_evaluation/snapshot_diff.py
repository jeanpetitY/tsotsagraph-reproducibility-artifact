import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable

from rdflib import Graph, RDF, RDFS, URIRef

from tsotsa_quality_evaluation.vocabulary import (
    CORE_POPULATIONS,
    ORKG_CLASS_PREFIX,
    ORKG_CONTRIBUTION_CLASS,
    ORKG_PREDICATE_PREFIX,
    ORKG_RESOURCE_PREFIX,
    RAW_FOOD_CLASS,
    SOURCE_CLASSES,
)


RDF_FORMATS = {
    ".ttl": "turtle",
    ".nt": "nt",
    ".rdf": "xml",
    ".owl": "xml",
    ".jsonld": "json-ld",
}
PROV_WAS_DERIVED_FROM = URIRef("http://www.w3.org/ns/prov#wasDerivedFrom")


def compare_snapshots(
    baseline_file: Path,
    candidate_file: Path,
    output_dir: Path,
    mappings_dir: Path | None = None,
    curation_review: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Compare a frozen alignment snapshot with a candidate release snapshot.

    Args:
        baseline_file: RDF snapshot used to generate alignment candidates.
        candidate_file: New RDF snapshot considered for the curated release.
        output_dir: Directory receiving JSON, Markdown, and CSV reports.
        mappings_dir: Optional directory containing exported RDF mappings.
        curation_review: Optional reviewed CSV declaring expected deletions.
        progress: Optional callback receiving phase-level progress messages.

    Returns:
        Summary of food deltas, curation checks, and mapping compatibility.
    """
    emit = progress or (lambda message: None)
    emit(f"Parsing baseline snapshot {baseline_file}")
    baseline = _parse_graph(baseline_file)
    emit(f"Parsing candidate snapshot {candidate_file}")
    candidate = _parse_graph(candidate_file)

    baseline_foods = _selected_foods(baseline)
    candidate_foods = _selected_foods(candidate)
    added_foods = candidate_foods - baseline_foods
    removed_foods = baseline_foods - candidate_foods
    expected_deleted = _expected_deletions(curation_review)
    expected_removed = removed_foods & expected_deleted
    expected_still_present = candidate_foods & expected_deleted
    unexpected_removed = removed_foods - expected_deleted

    emit("Checking reviewed mapping source resources")
    mapping_files = _mapping_files(mappings_dir)
    mapped_sources = _mapped_orkg_sources(mapping_files)
    candidate_subjects = {
        subject
        for subject in candidate.subjects()
        if isinstance(subject, URIRef)
        and str(subject).startswith(ORKG_RESOURCE_PREFIX)
    }
    dangling_mapping_sources = mapped_sources - candidate_subjects
    surviving_mapping_sources = mapped_sources & candidate_subjects
    changed_mapping_sources = {
        source
        for source in surviving_mapping_sources
        if _entity_fingerprint(baseline, source)
        != _entity_fingerprint(candidate, source)
    }

    requires_alignment_delta = bool(added_foods)
    ready_for_linked_release = not (
        expected_still_present
        or unexpected_removed
        or dangling_mapping_sources
        or changed_mapping_sources
        or requires_alignment_delta
    )
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "baseline": _graph_identity(baseline_file, baseline),
        "candidate": _graph_identity(candidate_file, candidate),
        "food_delta": {
            "baseline_foods": len(baseline_foods),
            "candidate_foods": len(candidate_foods),
            "added_foods": len(added_foods),
            "removed_foods": len(removed_foods),
        },
        "curation": {
            "expected_deletions": len(expected_deleted),
            "expected_deletions_removed": len(expected_removed),
            "expected_deletions_still_present": len(expected_still_present),
            "unexpected_removed_foods": len(unexpected_removed),
        },
        "mappings": {
            "mapping_files": len(mapping_files),
            "mapped_orkg_sources": len(mapped_sources),
            "surviving_mapped_sources": len(surviving_mapping_sources),
            "dangling_mapped_sources": len(dangling_mapping_sources),
            "changed_mapped_sources": len(changed_mapping_sources),
        },
        "decision": {
            "requires_alignment_delta": requires_alignment_delta,
            "ready_for_linked_release": ready_for_linked_release,
            "notice": (
                "Existing reviews remain tied to the baseline checksum. Only "
                "added or changed surviving entities require new alignment work."
            ),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    added_file = output_dir / "added-foods.csv"
    removed_file = output_dir / "removed-foods.csv"
    mappings_file = output_dir / "mapping-compatibility.csv"
    report_file = output_dir / "snapshot-diff.json"
    markdown_file = output_dir / "snapshot-diff.md"
    _write_resource_rows(
        added_file,
        candidate,
        added_foods,
        set(),
        set(),
        "added_food",
    )
    _write_resource_rows(
        removed_file,
        baseline,
        removed_foods,
        expected_deleted,
        expected_still_present,
        "unexpected_removal",
    )
    _write_mapping_rows(
        mappings_file,
        baseline,
        candidate,
        mapped_sources,
        dangling_mapping_sources,
        changed_mapping_sources,
    )
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(markdown_file, report)
    emit(f"Snapshot comparison reports written to {output_dir}")
    return {
        "ready_for_linked_release": ready_for_linked_release,
        "requires_alignment_delta": requires_alignment_delta,
        "added_foods": len(added_foods),
        "removed_foods": len(removed_foods),
        "dangling_mapped_sources": len(dangling_mapping_sources),
        "changed_mapped_sources": len(changed_mapping_sources),
        "artifacts": [
            str(report_file),
            str(markdown_file),
            str(added_file),
            str(removed_file),
            str(mappings_file),
        ],
    }


def _parse_graph(path: Path) -> Graph:
    """Parse one supported RDF snapshot.

    Args:
        path: RDF file to parse.

    Returns:
        Parsed RDF graph.
    """
    if not path.is_file():
        raise FileNotFoundError(f"RDF snapshot does not exist: {path}")
    rdf_format = RDF_FORMATS.get(path.suffix.lower())
    if rdf_format is None:
        raise ValueError(f"Unsupported RDF snapshot extension: {path.suffix}")
    return Graph().parse(path, format=rdf_format)


def _sha256(path: Path) -> str:
    """Calculate a streaming SHA-256 checksum.

    Args:
        path: File whose bytes are hashed.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _graph_identity(path: Path, graph: Graph) -> dict[str, object]:
    """Describe an immutable RDF input artifact.

    Args:
        path: Input artifact path.
        graph: Parsed graph for triple counting.

    Returns:
        Path, size, checksum, and unique triple count.
    """
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "triples": len(graph),
    }


def _selected_foods(graph: Graph) -> set[URIRef]:
    """Return foods selected by the TSOTSAGraph export policy.

    Args:
        graph: Parsed baseline or candidate graph.

    Returns:
        Food contributions plus explicit source/raw-food populations.
    """
    food_class = CORE_POPULATIONS["food"]
    foods = {
        resource
        for resource in graph.subjects(RDF.type, food_class)
        if isinstance(resource, URIRef)
        and (resource, RDF.type, ORKG_CONTRIBUTION_CLASS) in graph
    }
    for source_class in (*SOURCE_CLASSES.values(), RAW_FOOD_CLASS):
        foods.update(
            resource
            for resource in graph.subjects(RDF.type, source_class)
            if isinstance(resource, URIRef)
        )
    return foods


def _expected_deletions(review_file: Path | None) -> set[URIRef]:
    """Read reviewed ORKG deletions from the curation CSV.

    Args:
        review_file: Optional curation review path.

    Returns:
        Resource IRIs whose reviewed ORKG action is ``deleted``.
    """
    if review_file is None:
        return set()
    if not review_file.is_file():
        raise FileNotFoundError(f"Curation review does not exist: {review_file}")
    with review_file.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        return {
            URIRef(row["source_uri"].strip())
            for row in rows
            if row.get("orkg_action", "").strip().casefold() == "deleted"
            and row.get("source_uri", "").strip()
        }


def _mapping_files(mappings_dir: Path | None) -> list[Path]:
    """Discover supported RDF mapping files.

    Args:
        mappings_dir: Optional mapping artifact directory.

    Returns:
        Sorted RDF files, or an empty list when no directory is supplied.
    """
    if mappings_dir is None:
        return []
    if not mappings_dir.is_dir():
        raise FileNotFoundError(f"Mappings directory does not exist: {mappings_dir}")
    return sorted(
        path
        for path in mappings_dir.iterdir()
        if path.is_file() and path.suffix.lower() in RDF_FORMATS
    )


def _mapped_orkg_sources(mapping_files: list[Path]) -> set[URIRef]:
    """Extract TSOTSAGraph source IRIs from mapping provenance.

    Args:
        mapping_files: Reviewed mapping RDF artifacts.

    Returns:
        ORKG resource IRIs referenced by ``prov:wasDerivedFrom``.
    """
    sources = set()
    for path in mapping_files:
        graph = _parse_graph(path)
        sources.update(
            obj
            for obj in graph.objects(None, PROV_WAS_DERIVED_FROM)
            if isinstance(obj, URIRef) and str(obj).startswith(ORKG_RESOURCE_PREFIX)
        )
    return sources


def _entity_fingerprint(graph: Graph, resource: URIRef) -> frozenset[tuple[str, str]]:
    """Build a stable source-level fingerprint for a mapped ORKG entity.

    Args:
        graph: Snapshot containing the entity.
        resource: ORKG source entity IRI.

    Returns:
        Relevant outgoing predicate/object pairs, excluding generated OWL data.
    """
    pairs = set()
    for predicate, obj in graph.predicate_objects(resource):
        predicate_text = str(predicate)
        if predicate_text.startswith(ORKG_PREDICATE_PREFIX):
            pairs.add((predicate_text, obj.n3()))
        elif predicate == RDFS.label:
            pairs.add((predicate_text, obj.n3()))
        elif (
            predicate == RDF.type
            and isinstance(obj, URIRef)
            and str(obj).startswith(ORKG_CLASS_PREFIX)
        ):
            pairs.add((predicate_text, obj.n3()))
    return frozenset(pairs)


def _labels(graph: Graph, resource: URIRef) -> str:
    """Join deterministic labels for one resource.

    Args:
        graph: Graph containing optional labels.
        resource: Resource whose labels are requested.

    Returns:
        Pipe-separated sorted labels.
    """
    return " | ".join(sorted({str(label) for label in graph.objects(resource, RDFS.label)}))


def _types(graph: Graph, resource: URIRef) -> str:
    """Join deterministic ORKG class memberships for one resource.

    Args:
        graph: Graph containing type assertions.
        resource: Resource whose classes are requested.

    Returns:
        Pipe-separated sorted ORKG class IRIs.
    """
    return " | ".join(
        sorted(
            str(type_)
            for type_ in graph.objects(resource, RDF.type)
            if isinstance(type_, URIRef) and str(type_).startswith(ORKG_CLASS_PREFIX)
        )
    )


def _write_resource_rows(
    path: Path,
    graph: Graph,
    resources: set[URIRef],
    expected_deleted: set[URIRef],
    expected_still_present: set[URIRef],
    default_status: str,
) -> None:
    """Write auditable added or removed food rows.

    Args:
        path: Destination CSV file.
        graph: Snapshot providing labels and types.
        resources: Food resources represented by the report.
        expected_deleted: Reviewed deletion IRIs.
        expected_still_present: Expected deletions still found in the candidate.
        default_status: Status used when no expected-deletion rule applies.

    Returns:
        None. The destination is replaced by this run.
    """
    fieldnames = ("resource_uri", "labels", "rdf_types", "change_status")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for resource in sorted(resources, key=str):
            if resource in expected_still_present:
                status = "expected_deletion_still_present"
            elif resource in expected_deleted:
                status = "expected_removal"
            else:
                status = default_status
            writer.writerow(
                {
                    "resource_uri": resource,
                    "labels": _labels(graph, resource),
                    "rdf_types": _types(graph, resource),
                    "change_status": status,
                }
            )


def _write_mapping_rows(
    path: Path,
    baseline: Graph,
    candidate: Graph,
    mapped_sources: set[URIRef],
    dangling: set[URIRef],
    changed: set[URIRef],
) -> None:
    """Write one compatibility record per mapped ORKG source entity.

    Args:
        path: Destination CSV file.
        baseline: Alignment-source graph.
        candidate: Candidate release graph.
        mapped_sources: Source IRIs extracted from reviewed mappings.
        dangling: Mapped sources absent from the candidate graph.
        changed: Surviving mapped sources with changed source fingerprints.

    Returns:
        None. The destination is replaced by this run.
    """
    fieldnames = (
        "source_uri",
        "baseline_labels",
        "candidate_labels",
        "status",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for source in sorted(mapped_sources, key=str):
            if source in dangling:
                status = "missing_from_candidate"
            elif source in changed:
                status = "source_context_changed"
            else:
                status = "compatible"
            writer.writerow(
                {
                    "source_uri": source,
                    "baseline_labels": _labels(baseline, source),
                    "candidate_labels": _labels(candidate, source),
                    "status": status,
                }
            )


def _write_markdown(path: Path, report: dict[str, object]) -> None:
    """Write a concise snapshot-comparison summary.

    Args:
        path: Destination Markdown file.
        report: Complete comparison report.

    Returns:
        None. The destination is replaced by this run.
    """
    food = report["food_delta"]
    curation = report["curation"]
    mappings = report["mappings"]
    decision = report["decision"]
    lines = [
        "# TSOTSAGraph Snapshot Comparison",
        "",
        f"- Baseline SHA-256: `{report['baseline']['sha256']}`",
        f"- Candidate SHA-256: `{report['candidate']['sha256']}`",
        f"- Added foods: {food['added_foods']}",
        f"- Removed foods: {food['removed_foods']}",
        f"- Expected deletions removed: {curation['expected_deletions_removed']}",
        f"- Expected deletions still present: {curation['expected_deletions_still_present']}",
        f"- Unexpected removed foods: {curation['unexpected_removed_foods']}",
        f"- Dangling mapped sources: {mappings['dangling_mapped_sources']}",
        f"- Changed mapped sources: {mappings['changed_mapped_sources']}",
        f"- Requires alignment delta: {decision['requires_alignment_delta']}",
        f"- Ready for linked release: {decision['ready_for_linked_release']}",
        "",
        decision["notice"],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
