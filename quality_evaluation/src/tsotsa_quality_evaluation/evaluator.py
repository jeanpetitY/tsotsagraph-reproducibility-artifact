import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from time import perf_counter
from typing import Callable

from pyshacl import validate
from rdflib import BNode, Graph, Literal, OWL, RDF, RDFS, URIRef
from rdflib.term import Node

from tsotsa_quality_evaluation.vocabulary import (
    CORE_POPULATIONS,
    ORKG_CONTRIBUTION_CLASS,
    ORKG_PREDICATE_PREFIX,
    ORKG_RESOURCE_PREFIX,
    ORKG_SOURCE_RELATIONS,
    PROVENANCE_PREDICATES,
    SH,
    SOURCE_CLASSES,
    RAW_FOOD_CLASS,
    TSOTSA_DATASET_SOURCE_PREFIX,
    TSOTSA_GENERATED_RESOURCE_PREFIX,
    XSD_PREFIX,
)


RDF_FORMATS = {
    ".ttl": "turtle",
    ".nt": "nt",
    ".rdf": "xml",
    ".owl": "xml",
    ".jsonld": "json-ld",
}


def evaluate_graph(
    graph_file: Path,
    output_dir: Path,
    profile: str = "core",
    release_manifest: Path | None = None,
    run_shacl: bool = True,
    progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Evaluate the intrinsic quality of one immutable RDF graph artifact.

    Args:
        graph_file: Core or linked RDF graph to evaluate.
        output_dir: Directory receiving machine- and human-readable reports.
        profile: Evaluation profile, either ``core`` or ``linked``.
        release_manifest: Optional release manifest associated with the graph.
        run_shacl: Whether to execute embedded SHACL shapes using PySHACL.
        progress: Optional callback receiving phase-level progress messages.

    Returns:
        Summary containing graph identity, issue counts, and report paths.
    """
    if profile not in {"core", "linked"}:
        raise ValueError("profile must be either 'core' or 'linked'")
    if not graph_file.is_file():
        raise FileNotFoundError(f"RDF graph does not exist: {graph_file}")
    rdf_format = RDF_FORMATS.get(graph_file.suffix.lower())
    if rdf_format is None:
        raise ValueError(f"Unsupported RDF extension: {graph_file.suffix}")

    emit = progress or (lambda message: None)
    started = perf_counter()
    emit(f"Parsing {graph_file} as {rdf_format}")
    graph = Graph()
    graph.parse(graph_file, format=rdf_format)
    emit(f"Parsed {len(graph):,} unique triples")

    issues: list[dict[str, object]] = []
    emit("Computing structural and vocabulary metrics")
    structure = _structure_metrics(graph)
    vocabulary = _vocabulary_metrics(graph, issues)
    labels = _label_metrics(graph)

    emit("Checking schema declarations, domains, ranges, and disjointness")
    schema = _schema_metrics(graph, issues)
    disjointness = _disjointness_metrics(graph, issues)

    emit("Computing SHACL-driven property completeness")
    completeness = _shape_completeness(graph)
    provenance = _provenance_metrics(graph, issues)

    shacl = {"executed": False, "conforms": None, "result_count": None}
    shacl_graph_file = output_dir / "shacl-results.ttl"
    output_dir.mkdir(parents=True, exist_ok=True)
    if run_shacl:
        emit("Running normative SHACL validation")
        shacl = _run_shacl(graph, shacl_graph_file, issues)
        emit(
            "SHACL validation completed: "
            f"conforms={shacl['conforms']}, results={shacl['result_count']}"
        )

    manifest_data = None
    if release_manifest is not None:
        emit("Verifying release manifest")
        manifest_data = _load_manifest(release_manifest, graph_file, issues)

    elapsed = perf_counter() - started
    report = {
        "schema_version": 2,
        "generated_at": datetime.now(UTC).isoformat(),
        "profile": profile,
        "input": {
            "path": str(graph_file.resolve()),
            "size_bytes": graph_file.stat().st_size,
            "sha256": _sha256(graph_file),
            "rdf_format": rdf_format,
            "release_manifest": manifest_data,
        },
        "dimensions": {
            "structure": structure,
            "vocabulary": vocabulary,
            "labels": labels,
            "schema_consistency": schema,
            "disjointness": disjointness,
            "property_completeness": completeness,
            "provenance": provenance,
            "shacl": shacl,
        },
        "issue_summary": dict(sorted(Counter(item["code"] for item in issues).items())),
        "issue_count": len(issues),
        "elapsed_seconds": round(elapsed, 3),
        "interpretation": {
            "open_world_notice": (
                "Missing explicit domain or range types are coverage indicators, "
                "not OWL inconsistency claims."
            ),
            "correctness_notice": (
                "Automated conformance does not establish factual correctness; "
                "correctness evidence is documented separately through the "
                "upstream ORKG curation protocol."
            ),
            "shacl_scope_notice": (
                "SHACL conformance verifies the declared constraints. Properties "
                "with minCount 0 remain optional, so their absence is reported as "
                "coverage rather than a validation violation."
            ),
        },
    }
    report_file = output_dir / "quality-report.json"
    issues_file = output_dir / "quality-issues.csv"
    curation_file = output_dir / "curation-review.csv"
    markdown_file = output_dir / "quality-report.md"
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_issues(issues_file, issues)
    _write_curation_review(curation_file, graph, issues)
    _write_markdown(markdown_file, report)
    emit(f"Reports written to {output_dir}")
    return {
        "graph_file": str(graph_file),
        "graph_sha256": report["input"]["sha256"],
        "triple_count": structure["triples"],
        "profile": profile,
        "issue_count": len(issues),
        "shacl_conforms": shacl["conforms"],
        "elapsed_seconds": report["elapsed_seconds"],
        "artifacts": [
            str(report_file),
            str(issues_file),
            str(curation_file),
            str(markdown_file),
            *([str(shacl_graph_file)] if run_shacl else []),
        ],
    }


def _structure_metrics(graph: Graph) -> dict[str, int]:
    """Count RDF terms and basic graph structures.

    Args:
        graph: Parsed RDF graph.

    Returns:
        Counts of triples, terms, IRIs, blank nodes, and literals.
    """
    subjects = set(graph.subjects())
    predicates = set(graph.predicates())
    objects = set(graph.objects())
    all_terms = subjects | predicates | objects
    return {
        "triples": len(graph),
        "unique_subjects": len(subjects),
        "unique_predicates": len(predicates),
        "unique_objects": len(objects),
        "iri_terms": sum(isinstance(term, URIRef) for term in all_terms),
        "blank_node_terms": sum(isinstance(term, BNode) for term in all_terms),
        "literal_terms": sum(isinstance(term, Literal) for term in all_terms),
        "typed_literal_occurrences": sum(
            isinstance(obj, Literal) and obj.datatype is not None
            for obj in graph.objects()
        ),
        "language_literal_occurrences": sum(
            isinstance(obj, Literal) and obj.language is not None
            for obj in graph.objects()
        ),
    }


def _vocabulary_metrics(
    graph: Graph,
    issues: list[dict[str, object]],
) -> dict[str, object]:
    """Measure class/property declarations and illegal property punning.

    Args:
        graph: Parsed RDF graph.
        issues: Mutable issue collection populated with detected problems.

    Returns:
        Vocabulary counts and lists of conflicting property declarations.
    """
    classes = set(graph.subjects(RDF.type, OWL.Class))
    object_properties = set(graph.subjects(RDF.type, OWL.ObjectProperty))
    datatype_properties = set(graph.subjects(RDF.type, OWL.DatatypeProperty))
    annotation_properties = set(graph.subjects(RDF.type, OWL.AnnotationProperty))
    rdf_properties = set(graph.subjects(RDF.type, RDF.Property))
    used_classes = set(graph.objects(None, RDF.type))
    punning = sorted(map(str, object_properties & datatype_properties))
    for predicate in punning:
        issues.append(
            _issue(
                "error",
                "illegal_object_datatype_punning",
                predicate=predicate,
                message="Property is declared as both owl:ObjectProperty and owl:DatatypeProperty.",
            )
        )
    return {
        "declared_classes": len(classes),
        "used_classes": len(used_classes),
        "declared_object_properties": len(object_properties),
        "declared_datatype_properties": len(datatype_properties),
        "declared_annotation_properties": len(annotation_properties),
        "declared_rdf_properties": len(rdf_properties),
        "object_datatype_punning_count": len(punning),
        "object_datatype_punning": punning,
    }


def _label_metrics(graph: Graph) -> dict[str, object]:
    """Calculate explicit RDFS-label coverage for core ORKG resources.

    Args:
        graph: Parsed RDF graph.

    Returns:
        Resource counts and label coverage with exact denominators.
    """
    resources = {
        term for term in set(graph.subjects()) | set(graph.objects())
        if isinstance(term, URIRef) and str(term).startswith(ORKG_RESOURCE_PREFIX)
    }
    labelled = {resource for resource in resources if (resource, RDFS.label, None) in graph}
    missing = sorted(resources - labelled, key=str)
    return {
        "population": "ORKG resource IRIs occurring as subject or object",
        "resource_count": len(resources),
        "resources_with_label": len(labelled),
        "resources_without_label": len(missing),
        "resources_without_label_iris": list(map(str, missing)),
        "coverage": _ratio(len(labelled), len(resources)),
    }


def _schema_metrics(
    graph: Graph,
    issues: list[dict[str, object]],
) -> dict[str, object]:
    """Check property object kinds, declarations, and explicit typing coverage.

    Args:
        graph: Parsed RDF graph.
        issues: Mutable issue collection populated with declaration mismatches.

    Returns:
        Per-property usage plus domain and range coverage indicators.
    """
    object_properties = set(graph.subjects(RDF.type, OWL.ObjectProperty))
    datatype_properties = set(graph.subjects(RDF.type, OWL.DatatypeProperty))
    rdf_properties = set(graph.subjects(RDF.type, RDF.Property))
    properties = sorted(
        {
            predicate for predicate in graph.predicates()
            if str(predicate).startswith(ORKG_PREDICATE_PREFIX)
        },
        key=str,
    )
    rows = []
    mixed = []
    generic_mixed = []
    undeclared = []
    for predicate in properties:
        triples = list(graph.triples((None, predicate, None)))
        literal_count = sum(isinstance(obj, Literal) for _, _, obj in triples)
        resource_count = len(triples) - literal_count
        declarations = []
        if predicate in object_properties:
            declarations.append("object")
        if predicate in datatype_properties:
            declarations.append("datatype")
        if predicate in rdf_properties:
            declarations.append("rdf")
        if literal_count and resource_count:
            mixed.append(str(predicate))
            if predicate in rdf_properties:
                generic_mixed.append(str(predicate))
        if not declarations:
            undeclared.append(str(predicate))
            issues.append(
                _issue(
                    "warning",
                    "undeclared_orkg_property",
                    predicate=str(predicate),
                    message="Used ORKG predicate has no RDF or OWL property declaration.",
                )
            )
        if predicate in object_properties and literal_count:
            issues.append(
                _issue(
                    "error",
                    "object_property_used_with_literal",
                    predicate=str(predicate),
                    count=literal_count,
                    message="Declared object property has literal objects.",
                )
            )
        if predicate in datatype_properties and resource_count:
            issues.append(
                _issue(
                    "error",
                    "datatype_property_used_with_resource",
                    predicate=str(predicate),
                    count=resource_count,
                    message="Declared datatype property has resource objects.",
                )
            )
        rows.append(
            {
                "predicate": str(predicate),
                "triples": len(triples),
                "literal_objects": literal_count,
                "resource_objects": resource_count,
                "declarations": declarations,
                "domains": _typing_coverage(graph, predicate, RDFS.domain, subject=True),
                "ranges": _typing_coverage(graph, predicate, RDFS.range, subject=False),
            }
        )
    return {
        "property_count": len(properties),
        "mixed_literal_resource_property_count": len(mixed),
        "mixed_literal_resource_properties": mixed,
        "generic_mixed_property_count": len(generic_mixed),
        "generic_mixed_properties": generic_mixed,
        "undeclared_property_count": len(undeclared),
        "undeclared_properties": undeclared,
        "properties": rows,
    }


def _typing_coverage(
    graph: Graph,
    predicate: URIRef,
    axiom: URIRef,
    subject: bool,
) -> list[dict[str, object]]:
    """Measure explicit class/datatype coverage for a domain or range axiom.

    Args:
        graph: Parsed RDF graph.
        predicate: Property whose usage is inspected.
        axiom: ``rdfs:domain`` or ``rdfs:range``.
        subject: Whether to inspect triple subjects instead of objects.

    Returns:
        Coverage records for every declared domain or range.
    """
    targets = list(graph.objects(predicate, axiom))
    values = [s if subject else o for s, _, o in graph.triples((None, predicate, None))]
    result = []
    for target in targets:
        if str(target).startswith(XSD_PREFIX) or target == RDFS.Literal:
            conforming = sum(
                isinstance(value, Literal)
                and (target == RDFS.Literal or value.datatype == target)
                for value in values
            )
        else:
            conforming = sum((value, RDF.type, target) in graph for value in values)
        result.append(
            {
                "class_or_datatype": str(target),
                "value_occurrences": len(values),
                "explicitly_conforming_occurrences": conforming,
                "coverage": _ratio(conforming, len(values)),
            }
        )
    return result


def _disjointness_metrics(
    graph: Graph,
    issues: list[dict[str, object]],
) -> dict[str, object]:
    """Detect explicit individuals belonging to disjoint class pairs.

    Args:
        graph: Parsed RDF graph.
        issues: Mutable issue collection populated with contradictions.

    Returns:
        Number of disjoint pairs and explicit membership conflicts.
    """
    pairs = set()
    conflicts = []
    for left, right in graph.subject_objects(OWL.disjointWith):
        pair = tuple(sorted((str(left), str(right))))
        if pair in pairs:
            continue
        pairs.add(pair)
        left_instances = set(graph.subjects(RDF.type, URIRef(pair[0])))
        right_instances = set(graph.subjects(RDF.type, URIRef(pair[1])))
        for resource in sorted(left_instances & right_instances, key=str):
            conflict = {
                "resource": str(resource),
                "left_class": pair[0],
                "right_class": pair[1],
            }
            conflicts.append(conflict)
            issues.append(
                _issue(
                    "error",
                    "disjoint_class_membership",
                    subject=str(resource),
                    message=f"Resource is explicitly typed as disjoint classes {pair[0]} and {pair[1]}.",
                )
            )
    return {
        "disjoint_class_pairs": len(pairs),
        "explicit_conflict_count": len(conflicts),
        "conflicts": conflicts,
    }


def _shape_completeness(graph: Graph) -> dict[str, object]:
    """Compute property presence and cardinality from embedded SHACL shapes.

    Args:
        graph: Parsed RDF graph containing data and SHACL shapes.

    Returns:
        Per-class and per-property completeness indicators.
    """
    shapes = []
    for shape in set(graph.subjects(RDF.type, SH.NodeShape)):
        target_classes = list(graph.objects(shape, SH.targetClass))
        property_shapes = list(graph.objects(shape, SH.property))
        for target_class in target_classes:
            class_closure = {
                resource
                for resource in _instances_of(graph, target_class)
                if str(resource).startswith(ORKG_RESOURCE_PREFIX)
            }
            populations = [("class_closure", class_closure)]
            if target_class == CORE_POPULATIONS["food"]:
                populations.append(
                    ("selected_food_resources", _selected_food_resources(graph))
                )
            for population_scope, instances in populations:
                shapes.append(
                    {
                        "node_shape": str(shape),
                        "target_class": str(target_class),
                        "population_scope": population_scope,
                        "instance_count": len(instances),
                        "properties": _property_coverage_rows(
                            graph,
                            instances,
                            property_shapes,
                        ),
                    }
                )
    return {
        "node_shape_target_count": len(shapes),
        "shapes": sorted(
            shapes,
            key=lambda row: (
                row["target_class"],
                row["node_shape"],
                row["population_scope"],
            ),
        ),
    }


def _property_coverage_rows(
    graph: Graph,
    instances: set[Node],
    property_shapes: list[Node],
) -> list[dict[str, object]]:
    """Calculate SHACL-property availability for one explicit population.

    Args:
        graph: Parsed graph containing data and SHACL declarations.
        instances: Resources forming the reported population denominator.
        property_shapes: Property shapes attached to the evaluated node shape.

    Returns:
        Sorted property-presence and cardinality records.
    """
    properties = []
    for property_shape in property_shapes:
        paths = list(graph.objects(property_shape, SH.path))
        if len(paths) != 1 or not isinstance(paths[0], URIRef):
            continue
        path = paths[0]
        counts = [len(set(graph.objects(instance, path))) for instance in instances]
        present = sum(count > 0 for count in counts)
        min_count = _single_integer(graph, property_shape, SH.minCount)
        max_count = _single_integer(graph, property_shape, SH.maxCount)
        properties.append(
            {
                "property_shape": str(property_shape),
                "path": str(path),
                "instance_count": len(instances),
                "present_count": present,
                "missing_count": len(instances) - present,
                "presence_coverage": _ratio(present, len(instances)),
                "min_count": min_count,
                "min_count_violations": (
                    sum(count < min_count for count in counts)
                    if min_count is not None else None
                ),
                "max_count": max_count,
                "max_count_violations": (
                    sum(count > max_count for count in counts)
                    if max_count is not None else None
                ),
            }
        )
    return sorted(properties, key=lambda row: row["path"])


def _provenance_metrics(
    graph: Graph,
    issues: list[dict[str, object]],
) -> dict[str, object]:
    """Measure graph-, entity-, and ORKG-structure provenance indicators.

    Args:
        graph: Parsed RDF graph.
        issues: Mutable issue collection populated with provenance gaps.

    Returns:
        Separate coverage for ontology artifacts, direct entity provenance,
        ORKG contribution typing, and explicit dataset-source classes.
    """
    populations = {
        name: set(graph.subjects(RDF.type, class_))
        for name, class_ in CORE_POPULATIONS.items()
    }
    populations["food"] = _selected_food_resources(graph)
    populations["all_orkg_subject_resources"] = {
        subject for subject in graph.subjects()
        if isinstance(subject, URIRef) and str(subject).startswith(ORKG_RESOURCE_PREFIX)
    }
    direct_results = {}
    for name, resources in populations.items():
        with_provenance = {
            resource for resource in resources
            if any((resource, predicate, None) in graph for predicate in PROVENANCE_PREDICATES)
        }
        direct_results[name] = {
            "resource_count": len(resources),
            "resources_with_standard_provenance": len(with_provenance),
            "resources_without_standard_provenance": len(resources - with_provenance),
            "coverage": _ratio(len(with_provenance), len(resources)),
        }
    ontology_resources = set(graph.subjects(RDF.type, OWL.Ontology))
    traceable_ontologies = {
        resource for resource in ontology_resources
        if any((resource, predicate, None) in graph for predicate in PROVENANCE_PREDICATES)
    }
    foods = populations["food"]
    contribution_foods = {
        resource for resource in foods
        if (resource, RDF.type, ORKG_CONTRIBUTION_CLASS) in graph
    }
    source_classes = {}
    for name, class_ in SOURCE_CLASSES.items():
        resources = foods & set(graph.subjects(RDF.type, class_))
        source_classes[name] = {
            "class": str(class_),
            "food_resources": len(resources),
            "coverage_of_food_population": _ratio(len(resources), len(foods)),
        }
    incoming_sources = {
        food: {
            source
            for source_relation in ORKG_SOURCE_RELATIONS
            for source in graph.subjects(source_relation, food)
            if isinstance(source, URIRef)
        }
        for food in foods
    }
    foods_with_incoming_source = {
        food for food, sources in incoming_sources.items() if sources
    }
    foods_with_direct_provenance = {
        food
        for food in foods
        if any((food, predicate, None) in graph for predicate in PROVENANCE_PREDICATES)
    }
    foods_without_source = foods - foods_with_incoming_source - foods_with_direct_provenance
    for food in sorted(foods_without_source, key=str):
        issues.append(
            _issue(
                "warning",
                "food_without_source_provenance",
                subject=str(food),
                message=(
                    "Selected food has neither an incoming ORKG article/dataset "
                    "relation nor a direct standard provenance assertion."
                ),
            )
        )
    dataset_sources = {
        source
        for source in graph.subjects()
        if isinstance(source, URIRef)
        and str(source).startswith(TSOTSA_DATASET_SOURCE_PREFIX)
    }
    return {
        "predicates": list(map(str, PROVENANCE_PREDICATES)),
        "scope_notice": (
            "Direct entity provenance counts only dcterms:source and "
            "prov:wasDerivedFrom assertions. ORKG Contribution typing and "
            "dataset-source classes are reported separately and are not treated "
            "as equivalent to standard provenance links."
        ),
        "graph_artifacts": {
            "ontology_count": len(ontology_resources),
            "ontologies_with_standard_provenance": len(traceable_ontologies),
            "coverage": _ratio(len(traceable_ontologies), len(ontology_resources)),
        },
        "direct_entity_provenance": direct_results,
        "orkg_structure": {
            "food_resources": len(foods),
            "foods_typed_as_contribution": len(contribution_foods),
            "contribution_typing_coverage": _ratio(len(contribution_foods), len(foods)),
            "dataset_source_classes": source_classes,
            "foods_with_incoming_orkg_source": len(foods_with_incoming_source),
            "incoming_orkg_source_coverage": _ratio(
                len(foods_with_incoming_source), len(foods)
            ),
            "generated_dataset_source_count": len(dataset_sources),
            "foods_without_source_provenance": len(foods_without_source),
        },
    }


def _instances_of(graph: Graph, class_: URIRef) -> set[URIRef]:
    """Return explicit instances of a class and its transitive subclasses.

    Args:
        graph: RDF graph containing class and instance assertions.
        class_: Root class whose instance closure is requested.

    Returns:
        URI resources explicitly typed by the root or a descendant class.
    """
    classes = {class_}
    changed = True
    while changed:
        changed = False
        for child, parent in graph.subject_objects(RDFS.subClassOf):
            if parent in classes and isinstance(child, URIRef) and child not in classes:
                classes.add(child)
                changed = True
    return {
        resource
        for candidate in classes
        for resource in graph.subjects(RDF.type, candidate)
        if isinstance(resource, URIRef)
        and not str(resource).startswith(TSOTSA_GENERATED_RESOURCE_PREFIX)
    }


def _run_shacl(
    graph: Graph,
    output_file: Path,
    issues: list[dict[str, object]],
) -> dict[str, object]:
    """Run embedded SHACL shapes and summarize validation results.

    Args:
        graph: Data graph that also contains its SHACL shapes.
        output_file: Destination for the complete SHACL result graph.
        issues: Mutable issue collection populated with SHACL results.

    Returns:
        Conformance, result counts, severities, and constraint components.
    """
    conforms, results_graph, _ = validate(
        data_graph=graph,
        shacl_graph=graph,
        inference="none",
        advanced=True,
        abort_on_first=False,
        allow_infos=True,
        allow_warnings=True,
    )
    if not isinstance(results_graph, Graph):
        raise RuntimeError("PySHACL did not return an RDF validation graph")
    results_graph.serialize(destination=output_file, format="turtle")
    validation_results = set(results_graph.subjects(RDF.type, SH.ValidationResult))
    severity_counts = Counter()
    component_counts = Counter()
    path_counts = Counter()
    finding_counts = Counter()
    for result in validation_results:
        severity = str(results_graph.value(result, SH.resultSeverity) or "unknown")
        component = str(results_graph.value(result, SH.sourceConstraintComponent) or "unknown")
        focus = str(results_graph.value(result, SH.focusNode) or "")
        path = str(results_graph.value(result, SH.resultPath) or "")
        message = str(results_graph.value(result, SH.resultMessage) or "SHACL violation")
        severity_counts[severity] += 1
        component_counts[component] += 1
        path_counts[path or "(node shape)"] += 1
        finding_counts[(path or "(node shape)", component, message)] += 1
        issue_severity = {
            str(SH.Info): "info",
            str(SH.Warning): "warning",
            str(SH.Violation): "error",
        }.get(severity, "error")
        issues.append(
            _issue(
                issue_severity,
                "shacl_validation_result",
                subject=focus,
                predicate=path,
                message=message,
            )
        )
    return {
        "executed": True,
        "conforms": bool(conforms),
        "result_count": len(validation_results),
        "severity_counts": dict(sorted(severity_counts.items())),
        "constraint_component_counts": dict(sorted(component_counts.items())),
        "path_counts": dict(sorted(path_counts.items())),
        "findings": [
            {
                "path": path,
                "constraint_component": component,
                "message": message,
                "count": count,
            }
            for (path, component, message), count in sorted(
                finding_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )
        ],
        "results_graph": str(output_file),
        "results_graph_sha256": _sha256(output_file),
    }


def _load_manifest(
    manifest_file: Path,
    graph_file: Path,
    issues: list[dict[str, object]],
) -> dict[str, object]:
    """Load a release manifest and verify the graph hash when discoverable.

    Args:
        manifest_file: Release JSON manifest.
        graph_file: Evaluated RDF artifact.
        issues: Mutable issue collection populated on checksum mismatch.

    Returns:
        Manifest provenance and checksum verification status.
    """
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Release manifest does not exist: {manifest_file}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    expected = None
    artifacts = manifest.get("files", manifest.get("artifacts", []))
    for artifact in artifacts:
        if Path(str(artifact.get("path", ""))).name == graph_file.name:
            expected = artifact.get("sha256")
            break
    actual = _sha256(graph_file)
    verified = expected == actual if expected else None
    if verified is False:
        issues.append(
            _issue(
                "error",
                "release_checksum_mismatch",
                message="Graph SHA-256 differs from its release manifest entry.",
            )
        )
    return {
        "path": str(manifest_file.resolve()),
        "sha256": _sha256(manifest_file),
        "graph_expected_sha256": expected,
        "graph_checksum_verified": verified,
        "release_version": manifest.get("version"),
        "release_layers": manifest.get("statistics", {}).get("layers"),
    }


def _single_integer(graph: Graph, subject: Node, predicate: URIRef) -> int | None:
    """Read one optional integer-valued RDF property.

    Args:
        graph: Parsed RDF graph.
        subject: Resource carrying the value.
        predicate: Integer-valued predicate.

    Returns:
        Integer value or ``None`` when absent.
    """
    value = graph.value(subject, predicate)
    return int(value) if value is not None else None


def _issue(
    severity: str,
    code: str,
    subject: str = "",
    predicate: str = "",
    count: int | str = "",
    message: str = "",
) -> dict[str, object]:
    """Construct one normalized quality issue record.

    Args:
        severity: Error, warning, or informational level.
        code: Stable machine-readable issue category.
        subject: Optional affected RDF subject.
        predicate: Optional affected RDF predicate.
        count: Optional number of affected assertions.
        message: Human-readable explanation.

    Returns:
        Dictionary suitable for CSV and JSON serialization.
    """
    return {
        "severity": severity,
        "code": code,
        "subject": subject,
        "predicate": predicate,
        "count": count,
        "message": message,
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    """Calculate a rounded ratio with an explicit empty-population result.

    Args:
        numerator: Number of covered items.
        denominator: Population size.

    Returns:
        Six-decimal ratio or ``None`` when the population is empty.
    """
    return round(numerator / denominator, 6) if denominator else None


def _write_issues(output_file: Path, issues: list[dict[str, object]]) -> None:
    """Write normalized quality issues to CSV.

    Args:
        output_file: Destination CSV file.
        issues: Issue dictionaries to serialize.

    Returns:
        None. The destination is replaced by this run.
    """
    fieldnames = ("severity", "code", "subject", "predicate", "count", "message")
    with output_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(issues)


def _selected_food_resources(graph: Graph) -> set[Node]:
    """Return the food population selected by the release evaluation policy.

    Args:
        graph: Parsed TSOTSAGraph release.

    Returns:
        ORKG contributions and explicit raw-food or dataset food resources.
    """
    food_class = CORE_POPULATIONS["food"]
    foods = {
        resource
        for resource in graph.subjects(RDF.type, food_class)
        if (resource, RDF.type, ORKG_CONTRIBUTION_CLASS) in graph
    }
    for source_class in (*SOURCE_CLASSES.values(), RAW_FOOD_CLASS):
        foods.update(graph.subjects(RDF.type, source_class))
    return foods


def _curation_label(value: str) -> str:
    """Normalize an ORKG label for duplicate-oriented curation diagnostics.

    Args:
        value: Human-readable resource label.

    Returns:
        Lowercase ASCII tokens without known temporary import suffixes.
    """
    normalized = unicodedata.normalize("NFKD", value)
    normalized = normalized.encode("ascii", "ignore").decode().casefold()
    normalized = re.sub(r"(?:_energy|-calcium)$", "", normalized)
    normalized = re.sub(r"(?:0+1|0{2,})$", "", normalized)
    return re.sub(r"[^a-z0-9]+", " ", normalized).strip()


def _suggest_curation_action(label: str, similarity: float) -> str:
    """Suggest a non-destructive curation action for expert review.

    Args:
        label: Label of the resource without explicit provenance.
        similarity: Best lexical similarity to a sourced food resource.

    Returns:
        Machine-readable suggestion that never changes the RDF graph.
    """
    normalized = _curation_label(label)
    food_groups = {
        "cereals",
        "fruits vegetables and oilseeds",
        "oils and fats",
        "meat poultry and eggs",
        "fish",
        "milk and milk products",
        "beverages",
        "sugar and cocoa products",
    }
    if "test" in normalized:
        return "delete_test_resource"
    if normalized.startswith("contribution "):
        return "inspect_placeholder_resource"
    if label.casefold().endswith(("_energy", "-calcium")):
        return "retype_food_component"
    if normalized in food_groups:
        return "retype_food_group"
    if similarity == 1.0:
        return "merge_exact_duplicate"
    if similarity >= 0.9:
        return "review_possible_duplicate"
    return "manual_review"


def _write_curation_review(
    output_file: Path,
    graph: Graph,
    issues: list[dict[str, object]],
) -> None:
    """Write an expert-review sheet for food provenance curation problems.

    Args:
        output_file: Destination CSV file.
        graph: Parsed graph used to retrieve labels, types, and candidates.
        issues: Quality issues from which provenance gaps are selected.

    Returns:
        None. Suggestions are diagnostic and never mutate the graph.
    """
    missing_resources = {
        URIRef(str(issue["subject"]))
        for issue in issues
        if issue["code"] == "food_without_source_provenance" and issue["subject"]
    }
    foods = _selected_food_resources(graph)
    sourced_foods = {
        resource
        for resource in foods
        if any(
            (resource, predicate, None) in graph
            for predicate in PROVENANCE_PREDICATES
        )
    }

    def label_for(resource: Node) -> str:
        labels = sorted(str(label) for label in graph.objects(resource, RDFS.label))
        return labels[0] if labels else ""

    candidate_labels = {
        resource: label_for(resource)
        for resource in sourced_foods
        if resource not in missing_resources
    }
    fieldnames = (
        "source_uri",
        "source_label",
        "rdf_types",
        "suggested_action",
        "candidate_uri",
        "candidate_label",
        "lexical_similarity",
        "semantic_decision",
        "orkg_action",
        "reviewer",
        "notes",
    )
    with output_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for resource in sorted(missing_resources, key=str):
            source_label = label_for(resource)
            source_key = _curation_label(source_label)
            ranked = sorted(
                (
                    (
                        SequenceMatcher(
                            None,
                            source_key,
                            _curation_label(candidate_label),
                        ).ratio(),
                        candidate,
                        candidate_label,
                    )
                    for candidate, candidate_label in candidate_labels.items()
                    if candidate != resource
                ),
                key=lambda item: (-item[0], str(item[1])),
            )
            similarity, candidate, candidate_label = (
                ranked[0] if ranked else (0.0, "", "")
            )
            suggested_action = _suggest_curation_action(source_label, similarity)
            if suggested_action not in {
                "merge_exact_duplicate",
                "review_possible_duplicate",
            }:
                candidate = ""
                candidate_label = ""
                similarity = 0.0
            rdf_types = "|".join(
                sorted(str(type_) for type_ in graph.objects(resource, RDF.type))
            )
            writer.writerow(
                {
                    "source_uri": resource,
                    "source_label": source_label,
                    "rdf_types": rdf_types,
                    "suggested_action": suggested_action,
                    "candidate_uri": candidate,
                    "candidate_label": candidate_label,
                    "lexical_similarity": round(similarity, 6),
                    "semantic_decision": "",
                    "orkg_action": "",
                    "reviewer": "",
                    "notes": "",
                }
            )


def _write_markdown(output_file: Path, report: dict[str, object]) -> None:
    """Write a concise, paper-oriented quality summary.

    Args:
        output_file: Destination Markdown file.
        report: Complete quality report dictionary.

    Returns:
        None. The destination is replaced by this run.
    """
    dimensions = report["dimensions"]
    structure = dimensions["structure"]
    vocabulary = dimensions["vocabulary"]
    labels = dimensions["labels"]
    disjointness = dimensions["disjointness"]
    shacl = dimensions["shacl"]
    lines = [
        "# TSOTSAGraph Intrinsic Quality Report",
        "",
        f"- Profile: `{report['profile']}`",
        f"- Input SHA-256: `{report['input']['sha256']}`",
        f"- Triples: {structure['triples']:,}",
        f"- ORKG predicates: {dimensions['schema_consistency']['property_count']:,}",
        f"- Object/datatype property punning: {vocabulary['object_datatype_punning_count']:,}",
        f"- Explicit disjoint-class conflicts: {disjointness['explicit_conflict_count']:,}",
        f"- ORKG-resource label coverage: {labels['resources_with_label']:,} / "
        f"{labels['resource_count']:,} ({_display_ratio(labels['coverage'])})",
        f"- SHACL conforms: {shacl['conforms']}",
        f"- SHACL results: {shacl['result_count']}",
        f"- Recorded issues: {report['issue_count']:,}",
        "",
        "## Provenance Coverage",
        "",
        dimensions["provenance"]["scope_notice"],
        "",
        "| Population | Resources | With standard provenance | Coverage |",
        "|---|---:|---:|---:|",
    ]
    for name, row in dimensions["provenance"]["direct_entity_provenance"].items():
        lines.append(
            f"| {name} | {row['resource_count']} | "
            f"{row['resources_with_standard_provenance']} | "
            f"{_display_ratio(row['coverage'])} |"
        )
    graph_provenance = dimensions["provenance"]["graph_artifacts"]
    orkg_structure = dimensions["provenance"]["orkg_structure"]
    lines.extend(
        [
            "",
            f"- Ontology artifact provenance coverage: "
            f"{_display_ratio(graph_provenance['coverage'])}",
            f"- Foods typed as ORKG contributions: "
            f"{orkg_structure['foods_typed_as_contribution']} / "
            f"{orkg_structure['food_resources']} "
            f"({_display_ratio(orkg_structure['contribution_typing_coverage'])})",
            f"- Foods with an incoming ORKG article/dataset source: "
            f"{orkg_structure['foods_with_incoming_orkg_source']} / "
            f"{orkg_structure['food_resources']} "
            f"({_display_ratio(orkg_structure['incoming_orkg_source_coverage'])})",
            f"- Generated image-dataset source resources: "
            f"{orkg_structure['generated_dataset_source_count']}",
            f"- Foods without source provenance: "
            f"{orkg_structure['foods_without_source_provenance']}",
        ]
    )
    for name, row in orkg_structure["dataset_source_classes"].items():
        lines.append(
            f"- `{name}`: {row['food_resources']} foods "
            f"({_display_ratio(row['coverage_of_food_population'])})"
        )
    lines.extend(
        [
            "",
            "## Property Coverage",
            "",
            "`class_closure` follows the SHACL target class and all its subclasses. "
            "`selected_food_resources` reports the release's primary food population "
            "separately.",
            "",
            "| Scope | Target class | Property path | Present | Population | Coverage |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for shape in dimensions["property_completeness"]["shapes"]:
        for row in shape["properties"]:
            lines.append(
                f"| {shape['population_scope']} | {shape['target_class']} | "
                f"{row['path']} | "
                f"{row['present_count']} | {row['instance_count']} | "
                f"{_display_ratio(row['presence_coverage'])} |"
            )
    lines.extend(
        [
            "",
            "## Explicit Schema-Typing Coverage Gaps",
            "",
            "These are Open World coverage indicators, not logical violations.",
            "",
            "| Predicate | Axiom | Expected type | Conforming | Occurrences | Coverage |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for property_row in dimensions["schema_consistency"]["properties"]:
        for axiom_name, coverage_rows in (
            ("domain", property_row["domains"]),
            ("range", property_row["ranges"]),
        ):
            for coverage_row in coverage_rows:
                if coverage_row["coverage"] in {None, 1.0}:
                    continue
                lines.append(
                    f"| {property_row['predicate']} | {axiom_name} | "
                    f"{coverage_row['class_or_datatype']} | "
                    f"{coverage_row['explicitly_conforming_occurrences']} | "
                    f"{coverage_row['value_occurrences']} | "
                    f"{_display_ratio(coverage_row['coverage'])} |"
                )
    lines.extend(
        [
            "",
            "## SHACL Findings",
            "",
            "| Property path | Constraint | Results |",
            "|---|---|---:|",
        ]
    )
    for finding in shacl.get("findings", []):
        lines.append(
            f"| {finding['path']} | {finding['message']} | {finding['count']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- {report['interpretation']['open_world_notice']}",
            f"- {report['interpretation']['shacl_scope_notice']}",
            f"- {report['interpretation']['correctness_notice']}",
            "",
        ]
    )
    output_file.write_text("\n".join(lines), encoding="utf-8")


def _display_ratio(value: float | None) -> str:
    """Format an optional ratio as a percentage.

    Args:
        value: Ratio between zero and one, or ``None``.

    Returns:
        Percentage with three decimal places or ``NA``.
    """
    return "NA" if value is None else f"{100 * value:.3f}%"


def _sha256(path: Path) -> str:
    """Calculate a file SHA-256 digest without loading it into memory.

    Args:
        path: File to hash.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
