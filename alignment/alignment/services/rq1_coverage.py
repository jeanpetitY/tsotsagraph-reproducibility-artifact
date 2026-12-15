"""Reproducible coverage analysis for the TSOTSAGraph RQ1 evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from rdflib import Graph, RDF, RDFS, URIRef
from rdflib.namespace import PROV


ORKG_CLASS = "http://orkg.org/orkg/class/"
ORKG_PREDICATE = "http://orkg.org/orkg/predicate/"
FAO_WEST_AFRICA_CLASS = URIRef(f"{ORKG_CLASS}C133000")
PROPERTY_SPECS = {
    "label": RDFS.label,
    "rdf_type": RDF.type,
    "local_name": URIRef(f"{ORKG_PREDICATE}P142020"),
    "food_type": URIRef(f"{ORKG_PREDICATE}P142021"),
    "food_form": URIRef(f"{ORKG_PREDICATE}P142022"),
    "scientific_name": URIRef(f"{ORKG_PREDICATE}P142023"),
    "common_name": URIRef(f"{ORKG_PREDICATE}P142024"),
    "food_image": URIRef(f"{ORKG_PREDICATE}P142026"),
    "description": URIRef(f"{ORKG_PREDICATE}P20098"),
    "sample_basis": URIRef(f"{ORKG_PREDICATE}P20080"),
    "ingredient": URIRef(f"{ORKG_PREDICATE}P6003"),
    "food_component": URIRef(f"{ORKG_PREDICATE}P62073"),
    "food_group": URIRef(f"{ORKG_PREDICATE}P62002"),
    "geographical_area": URIRef(f"{ORKG_PREDICATE}P135009"),
    "eaten_with": URIRef(f"{ORKG_PREDICATE}P151019"),
    "provenance": PROV.wasDerivedFrom,
}
COMPONENT_NAME = URIRef(f"{ORKG_PREDICATE}P62093")
COMPONENT_VALUE = URIRef(f"{ORKG_PREDICATE}P5086")
NUMERIC_VALUE = URIRef(f"{ORKG_PREDICATE}P45075")
UNIT = URIRef(f"{ORKG_PREDICATE}P45076")
PRIMARY_RELATIONS = {
    "foodon": {"rdf:type"},
    "foodkg": {"skos:exactMatch", "skos:closeMatch"},
}


def evaluate_rq1_coverage(
    graph_file: Path,
    output_dir: Path,
    graph_format: str = "ttl",
    mapping_files: dict[str, Path] | None = None,
    end_to_end_reports: dict[str, Path] | None = None,
) -> dict[str, object]:
    """Measure FAO-food description and external-link coverage for RQ1.

    Role:
        Analyze the explicitly typed FAO West Africa subset in one frozen
        TSOTSAGraph release. Internal descriptive coverage is kept separate
        from historical reviewed mappings and optional adjudicated end-to-end
        estimates so that candidate-constrained links are never interpreted as
        proof that an external resource lacks a corresponding entity.

    Args:
        graph_file: Frozen linked TSOTSAGraph RDF release.
        output_dir: Directory receiving JSON, CSV, and Markdown artifacts.
        graph_format: RDFLib parser format for ``graph_file``.
        mapping_files: Optional reviewed mapping CSV files keyed by target name.
        end_to_end_reports: Optional adjudicated ``evaluation.json`` files keyed
            by target name. Reports without a ``final`` section are rejected.

    Returns:
        Summary containing the evaluated population, descriptive coverage,
        historical lower bounds, optional sample estimates, and output files.

    Raises:
        ValueError: If the graph has no explicit FAO population, a target name
            is unsupported, or an end-to-end report is not adjudicated.
    """
    graph = Graph()
    graph.parse(graph_file, format=graph_format)
    foods = sorted(
        {
            subject
            for subject in graph.subjects(RDF.type, FAO_WEST_AFRICA_CLASS)
            if isinstance(subject, URIRef)
        },
        key=str,
    )
    if not foods:
        raise ValueError("The graph contains no explicitly typed FAO West Africa food")

    rows = [_food_row(graph, food) for food in foods]
    population_count = len(rows)
    property_coverage = {
        name: _coverage_summary(rows, f"{name}_count")
        for name in PROPERTY_SPECS
    }
    ingredient_counts = [int(row["ingredient_count"]) for row in rows]
    component_counts = [int(row["food_component_count"]) for row in rows]
    component_observations = sum(component_counts)
    component_quality = _component_quality(graph, foods)

    report: dict[str, object] = {
        "schema_version": 1,
        "study": "RQ1 African-food representation coverage",
        "population_definition": {
            "criterion": "explicit rdf:type ORKG FAO West Africa class",
            "class_iri": str(FAO_WEST_AFRICA_CLASS),
            "food_count": population_count,
        },
        "descriptive_coverage": property_coverage,
        "neighbourhood_richness": {
            "ingredient_links": sum(ingredient_counts),
            "unique_ingredient_resources": len(
                {
                    str(value)
                    for food in foods
                    for value in graph.objects(food, PROPERTY_SPECS["ingredient"])
                }
            ),
            "ingredients_per_food": _distribution(ingredient_counts),
            "component_observation_links": component_observations,
            "unique_component_observations": len(
                {
                    str(value)
                    for food in foods
                    for value in graph.objects(
                        food, PROPERTY_SPECS["food_component"]
                    )
                }
            ),
            "components_per_food": _distribution(component_counts),
            "component_observation_completeness": component_quality,
        },
        "historical_mapping_lower_bounds": {},
        "end_to_end_sample_estimates": {},
        "interpretation": {
            "internal": (
                "Descriptive coverage is computed over all explicitly typed "
                "FAO West Africa foods in the frozen release. Direct template "
                "properties and rdf:type classification are reported separately."
            ),
            "historical_mappings": (
                "Reviewed historical mappings are candidate-constrained lower "
                "bounds, not estimates of target-resource absence."
            ),
            "end_to_end": (
                "Sample estimates are included only from completed, adjudicated "
                "end-to-end reports."
            ),
        },
        "provenance": {
            "graph": _file_record(graph_file),
            "mapping_files": {},
            "end_to_end_reports": {},
        },
    }

    for target, path in sorted((mapping_files or {}).items()):
        _validate_target(target)
        report["historical_mapping_lower_bounds"][target] = _historical_links(
            path, {str(food) for food in foods}, population_count, target
        )
        report["provenance"]["mapping_files"][target] = _file_record(path)

    for target, path in sorted((end_to_end_reports or {}).items()):
        _validate_target(target)
        report["end_to_end_sample_estimates"][target] = _end_to_end_estimate(
            path
        )
        report["provenance"]["end_to_end_reports"][target] = _file_record(path)

    output_dir.mkdir(parents=True, exist_ok=True)
    food_csv = output_dir / "fao-food-coverage.csv"
    _write_food_rows(food_csv, rows)
    report["artifacts"] = {
        "food_level_csv": str(food_csv),
        "report_json": str(output_dir / "rq1-coverage-report.json"),
        "paper_table_markdown": str(output_dir / "rq1-coverage-table.md"),
    }
    report_file = output_dir / "rq1-coverage-report.json"
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_file = output_dir / "rq1-coverage-table.md"
    markdown_file.write_text(_markdown_report(report), encoding="utf-8")
    return {
        "output_dir": str(output_dir),
        "fao_food_count": population_count,
        "graph_sha256": report["provenance"]["graph"]["sha256"],
        "artifacts": [str(report_file), str(food_csv), str(markdown_file)],
    }


def _food_row(graph: Graph, food: URIRef) -> dict[str, object]:
    """Build count-based descriptive features for one FAO food.

    Args:
        graph: Parsed frozen TSOTSAGraph release.
        food: Explicitly typed FAO food resource.

    Returns:
        Flat row containing the food identity and direct property counts.
    """
    row: dict[str, object] = {
        "food_iri": str(food),
        "food_label": str(graph.value(food, RDFS.label) or ""),
    }
    for name, predicate in PROPERTY_SPECS.items():
        row[f"{name}_count"] = len(set(graph.objects(food, predicate)))
    return row


def _coverage_summary(rows: list[dict[str, object]], column: str) -> dict[str, object]:
    """Summarize source-level presence for one property-count column.

    Args:
        rows: Food-level count records.
        column: Count column to aggregate.

    Returns:
        Number and proportion of foods with at least one value, plus assertions.
    """
    present = sum(int(row[column]) > 0 for row in rows)
    return {
        "foods_with_value": present,
        "food_count": len(rows),
        "coverage": present / len(rows),
        "assertion_count": sum(int(row[column]) for row in rows),
    }


def _distribution(values: list[int]) -> dict[str, float | int]:
    """Return deterministic descriptive statistics for integer counts.

    Args:
        values: Per-food non-negative counts.

    Returns:
        Minimum, quartiles, median, maximum, and arithmetic mean.
    """
    ordered = sorted(values)
    return {
        "minimum": ordered[0],
        "q1": _percentile(ordered, 0.25),
        "median": _percentile(ordered, 0.5),
        "q3": _percentile(ordered, 0.75),
        "maximum": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def _percentile(values: list[int], probability: float) -> float:
    """Compute a linearly interpolated percentile on sorted values.

    Args:
        values: Sorted numeric observations.
        probability: Quantile probability between zero and one.

    Returns:
        Interpolated percentile value.
    """
    position = (len(values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(values[lower])
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def _component_quality(graph: Graph, foods: list[URIRef]) -> dict[str, object]:
    """Measure explicit fields present on linked component observations.

    Args:
        graph: Parsed frozen TSOTSAGraph release.
        foods: Complete FAO-food population.

    Returns:
        Coverage of component names and normalized quantity values/units.
    """
    observations = {
        value
        for food in foods
        for value in graph.objects(food, PROPERTY_SPECS["food_component"])
    }
    with_name = sum((observation, COMPONENT_NAME, None) in graph for observation in observations)
    with_value = sum((observation, COMPONENT_VALUE, None) in graph for observation in observations)
    quantity_nodes = {
        quantity
        for observation in observations
        for quantity in graph.objects(observation, COMPONENT_VALUE)
    }
    with_numeric = sum((quantity, NUMERIC_VALUE, None) in graph for quantity in quantity_nodes)
    with_unit = sum((quantity, UNIT, None) in graph for quantity in quantity_nodes)
    return {
        "observation_count": len(observations),
        "with_component_name": _ratio(with_name, len(observations)),
        "with_quantity_value": _ratio(with_value, len(observations)),
        "quantity_node_count": len(quantity_nodes),
        "quantity_nodes_with_numeric_value": _ratio(with_numeric, len(quantity_nodes)),
        "quantity_nodes_with_unit": _ratio(with_unit, len(quantity_nodes)),
    }


def _ratio(count: int, denominator: int) -> dict[str, float | int | None]:
    """Represent a count, denominator, and safe proportion together.

    Args:
        count: Number of observed successes.
        denominator: Population size.

    Returns:
        Count, denominator, and proportion or ``None`` for an empty population.
    """
    return {
        "count": count,
        "denominator": denominator,
        "coverage": count / denominator if denominator else None,
    }


def _historical_links(
    path: Path,
    population: set[str],
    population_count: int,
    target: str,
) -> dict[str, object]:
    """Count accepted historical mappings for the evaluated FAO population.

    Args:
        path: Reviewed mapping CSV.
        population: FAO food IRIs in the frozen release.
        population_count: Denominator for source coverage.
        target: Target resource controlling primary relation semantics.

    Returns:
        Unique accepted subjects, relation counts, and lower-bound coverage.
    """
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    accepted = [
        row
        for row in rows
        if row.get("status", "").strip().lower() == "accepted"
        and row.get("subject_iri", "").strip() in population
    ]
    primary = [
        row
        for row in accepted
        if row.get("final_relation", "").strip() in PRIMARY_RELATIONS[target]
    ]
    accepted_subjects = {row["subject_iri"].strip() for row in accepted}
    primary_subjects = {row["subject_iri"].strip() for row in primary}
    return {
        "interpretation": "candidate-constrained historical lower bound",
        "accepted_mapping_rows": len(accepted),
        "accepted_subject_count": len(accepted_subjects),
        "primary_subject_count": len(primary_subjects),
        "primary_population_coverage_lower_bound": len(primary_subjects) / population_count,
        "relation_counts": dict(
            sorted(Counter(row.get("final_relation", "").strip() for row in accepted).items())
        ),
    }


def _end_to_end_estimate(path: Path) -> dict[str, object]:
    """Load sample estimates from an adjudicated end-to-end report.

    Args:
        path: End-to-end ``evaluation.json`` containing a ``final`` section.
    Returns:
        Primary alignment prevalence and confidence interval in the evaluated
        historically unlinked sample.

    Raises:
        ValueError: If the report lacks completed adjudication metrics.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    final = payload.get("final")
    if not isinstance(final, dict):
        raise ValueError(f"End-to-end report is not adjudicated: {path}")
    interval = final.get("confidence_intervals_95", {}).get("primary_alignment_yield")
    if (
        not isinstance(interval, (list, tuple))
        or len(interval) != 2
        or not all(isinstance(value, (int, float)) for value in interval)
    ):
        raise ValueError(f"End-to-end report lacks a primary-yield interval: {path}")
    return {
        "sample_source_count": int(final["source_count"]),
        "primary_alignment_count": int(final["primary_alignment_link_count"]),
        "primary_alignment_yield": float(final["primary_alignment_yield"]),
        "confidence_interval_95": {
            "lower": float(interval[0]),
            "upper": float(interval[1]),
        },
        "interpretation": (
            "adjudicated estimate for the historically unlinked sample; no "
            "direct projection to the full FAO population"
        ),
    }


def _validate_target(target: str) -> None:
    """Reject target names without defined primary-relation semantics.

    Args:
        target: External resource identifier.

    Returns:
        None when the target is supported.

    Raises:
        ValueError: If no primary relation set is defined.
    """
    if target not in PRIMARY_RELATIONS:
        raise ValueError(f"Unsupported RQ1 target: {target}")


def _write_food_rows(path: Path, rows: list[dict[str, object]]) -> None:
    """Write deterministic food-level evidence for independent inspection.

    Args:
        path: Destination CSV file.
        rows: Food-level descriptive records.

    Returns:
        None.
    """
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _markdown_report(report: dict[str, object]) -> str:
    """Render concise paper-oriented tables from the machine report.

    Args:
        report: Complete RQ1 evaluation report.

    Returns:
        Markdown tables for descriptive and external-link coverage.
    """
    population = report["population_definition"]["food_count"]
    lines = [
        "# RQ1 Coverage Report",
        "",
        f"Population: {population:,} explicitly typed FAO West Africa foods.",
        "",
        "Direct template properties and `rdf:type` classification are reported "
        "separately; zero use of a direct property does not imply missing class "
        "membership.",
        "",
        "## Descriptive coverage",
        "",
        "| Field | Foods with value | Coverage | Assertions |",
        "|---|---:|---:|---:|",
    ]
    for name, metric in report["descriptive_coverage"].items():
        lines.append(
            f"| {name.replace('_', ' ')} | {metric['foods_with_value']:,} / "
            f"{metric['food_count']:,} | {metric['coverage']:.1%} | "
            f"{metric['assertion_count']:,} |"
        )
    historical = report["historical_mapping_lower_bounds"]
    if historical:
        lines.extend([
            "",
            "## Historical reviewed mappings",
            "",
            "| Target | Primary linked foods | Lower-bound coverage |",
            "|---|---:|---:|",
        ])
        for target, metric in historical.items():
            lines.append(
                f"| {target} | {metric['primary_subject_count']:,} / {population:,} | "
                f"{metric['primary_population_coverage_lower_bound']:.2%} |"
            )
    estimates = report["end_to_end_sample_estimates"]
    if estimates:
        lines.extend([
            "",
            "## Adjudicated end-to-end estimates",
            "",
            "| Target | Evaluated foods | Sample yield | 95% CI |",
            "|---|---:|---:|---:|",
        ])
        for target, metric in estimates.items():
            interval = metric["confidence_interval_95"]
            lines.append(
                f"| {target} | {metric['sample_source_count']:,} | "
                f"{metric['primary_alignment_yield']:.1%} | "
                f"{interval['lower']:.1%}--{interval['upper']:.1%} |"
            )
    lines.extend([
        "",
        "> Historical mapping coverage is a candidate-constrained lower bound. "
        "It must not be interpreted as evidence that unmatched foods are absent "
        "from the external resource.",
        "",
    ])
    return "\n".join(lines)


def _file_record(path: Path) -> dict[str, object]:
    """Describe one immutable analysis input.

    Args:
        path: Existing input artifact.

    Returns:
        Path, byte size, and SHA-256 checksum.
    """
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
