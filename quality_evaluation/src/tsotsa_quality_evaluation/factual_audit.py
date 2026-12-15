import csv
import hashlib
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable, Iterable

from rdflib import Graph, RDF, RDFS, URIRef

from tsotsa_quality_evaluation.vocabulary import (
    FAO_WEST_AFRICA_DATASET,
    FAO_WEST_AFRICA_FOOD_CLASS,
    FOOD_COMPONENT_NAME_PREDICATE,
    FOOD_COMPONENT_PREDICATE,
    FOOD_COMPONENT_VALUE_PREDICATE,
    NUMERIC_VALUE_PREDICATE,
    PROV,
    SAMPLE_BASIS_PREDICATE,
    UNIT_PREDICATE,
    USDA_FOOD_CLASS,
)


AUDIT_FIELDS = (
    "sample_id",
    "stratum",
    "nutrient_group",
    "observation_iri",
    "food_iri",
    "food_label",
    "component_iri",
    "component_label",
    "graph_value",
    "graph_unit",
    "graph_basis",
    "graph_preparation",
    "source_iri",
    "source_label",
    "source_row_code",
    "source_food_label",
    "source_component_label",
    "source_value",
    "source_unit",
    "source_table_location",
    "auditor_code",
    "food_identity_decision",
    "component_identity_decision",
    "value_decision",
    "unit_decision",
    "basis_decision",
    "preparation_decision",
    "overall_decision",
    "evidence_note",
)

DECISION_FIELDS = (
    "food_identity_decision",
    "component_identity_decision",
    "value_decision",
    "unit_decision",
    "basis_decision",
    "preparation_decision",
)

VALID_FIELD_DECISIONS = {"correct", "incorrect", "not_applicable", "unverifiable"}
VALID_OVERALL_DECISIONS = {
    "correct",
    "correct_after_normalization",
    "incorrect",
    "unverifiable",
}

ERRATA_FIELDS = (
    "sample_id",
    "observation_iri",
    "food_iri",
    "food_label",
    "component_iri",
    "component_label",
    "published_value",
    "published_unit",
    "incorrect_fields",
    "recommended_action",
    "source_iri",
    "source_location",
    "source_value",
    "source_unit",
    "final_evidence_note",
    "evidence_note",
    "adjudication_note",
    "status",
)


def generate_audit_sample(
    graph_file: Path,
    fao_source_dir: Path,
    output_dir: Path,
    per_stratum: int = 100,
    overlap_per_stratum: int = 20,
    seed: int = 42,
    progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Create a frozen, stratified factual-audit sample and blind sheets.

    Args:
        graph_file: Immutable Turtle release artifact to audit.
        fao_source_dir: Directory containing the exact grouped FAO import JSON files.
        output_dir: Directory receiving the sample, sheets, manifest, and checksums.
        per_stratum: Number of observations selected from each source stratum.
        overlap_per_stratum: Number of rows per stratum assigned to annotator B.
        seed: Fixed random seed controlling all selections.
        progress: Optional callback receiving phase-level progress messages.

    Returns:
        Summary of population sizes, selected rows, and generated artifacts.
    """
    if per_stratum < 1:
        raise ValueError("per_stratum must be positive")
    if overlap_per_stratum < 1 or overlap_per_stratum > per_stratum:
        raise ValueError("overlap_per_stratum must be between 1 and per_stratum")
    if not graph_file.is_file():
        raise FileNotFoundError(f"Graph does not exist: {graph_file}")
    if not fao_source_dir.is_dir():
        raise FileNotFoundError(f"FAO source directory does not exist: {fao_source_dir}")

    emit = progress or (lambda message: None)
    emit(f"Parsing immutable graph {graph_file}")
    graph = Graph()
    graph.parse(graph_file, format="turtle")
    emit(f"Parsed {len(graph):,} triples")

    fao_rows = _load_fao_rows(fao_source_dir)
    fao_index = _index_fao_rows(fao_rows)
    emit(f"Loaded {len(fao_rows):,} FAO source rows")

    observations, ambiguous_fao = _extract_observations(graph, fao_index)
    eligible_populations = {
        stratum: len({row["food_iri"] for row in rows})
        for stratum, rows in observations.items()
    }
    randomizer = random.Random(seed)
    selected: list[dict[str, str]] = []
    for stratum in ("fao", "scholarly"):
        rows = _balanced_food_sample(
            observations.get(stratum, []), per_stratum, randomizer
        )
        if len(rows) < per_stratum:
            raise ValueError(
                f"Only {len(rows)} eligible {stratum} foods; {per_stratum} required."
            )
        selected.extend(rows)

    selected.sort(key=lambda row: (row["stratum"], row["food_iri"]))
    for number, row in enumerate(selected, start=1):
        row["sample_id"] = f"AUD-{number:03d}"
    ambiguous_fao.sort(
        key=lambda row: (
            row["food_iri"], row["component_label"], row["source_row_code"]
        )
    )
    for number, row in enumerate(ambiguous_fao, start=1):
        row["sample_id"] = f"TGT-{number:03d}"

    output_dir.mkdir(parents=True, exist_ok=True)
    sample_file = output_dir / "frozen-sample.csv"
    annotator_a_file = output_dir / "annotator-a.csv"
    annotator_b_file = output_dir / "annotator-b.csv"
    targeted_file = output_dir / "merged-fortified-flour-audit.csv"
    _write_csv(sample_file, selected)
    _write_csv(annotator_a_file, _blind_rows(selected, "A"))

    overlap: list[dict[str, str]] = []
    for stratum in ("fao", "scholarly"):
        candidates = [row for row in selected if row["stratum"] == stratum]
        overlap.extend(randomizer.sample(candidates, overlap_per_stratum))
    overlap.sort(key=lambda row: row["sample_id"])
    _write_csv(annotator_b_file, _blind_rows(overlap, "B"))
    _write_csv(targeted_file, ambiguous_fao)

    artifacts = [sample_file, annotator_a_file, annotator_b_file, targeted_file]
    manifest = {
        "schema_version": 1,
        "graph": {
            "path": str(graph_file),
            "sha256": _sha256(graph_file),
            "triples": len(graph),
        },
        "fao_source": {
            "path": str(fao_source_dir),
            "json_files": len(list(fao_source_dir.glob("*.json"))),
            "rows": len(fao_rows),
            "sha256": _directory_sha256(fao_source_dir),
        },
        "sampling": {
            "seed": seed,
            "per_stratum": per_stratum,
            "overlap_per_stratum": overlap_per_stratum,
            "one_observation_per_food": True,
            "strata": ["fao", "scholarly"],
            "nutrient_groups": ["macronutrient", "mineral", "vitamin", "other"],
            "release_fao_foods": len(
                set(graph.subjects(RDF.type, FAO_WEST_AFRICA_FOOD_CLASS))
            ),
            "eligible_population_foods": eligible_populations,
            "selected_observations": dict(Counter(row["stratum"] for row in selected)),
            "selected_nutrient_groups": dict(
                sorted(Counter(row["nutrient_group"] for row in selected).items())
            ),
            "double_annotated_observations": len(overlap),
            "ambiguous_merged_fao_observations": len(ambiguous_fao),
        },
        "decision_vocabulary": {
            "field": sorted(VALID_FIELD_DECISIONS),
            "overall": sorted(VALID_OVERALL_DECISIONS),
        },
        "artifacts": {},
    }
    manifest_file = output_dir / "manifest.json"
    for artifact in artifacts:
        manifest["artifacts"][artifact.name] = {
            "sha256": _sha256(artifact),
            "rows": _csv_row_count(artifact),
        }
    manifest_file.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    checksums_file = output_dir / "SHA256SUMS"
    checksum_artifacts = [*artifacts, manifest_file]
    checksums_file.write_text(
        "".join(f"{_sha256(path)}  {path.name}\n" for path in checksum_artifacts),
        encoding="utf-8",
    )
    emit(f"Audit package written to {output_dir}")
    return {
        "graph_sha256": manifest["graph"]["sha256"],
        "release_fao_foods": manifest["sampling"]["release_fao_foods"],
        "eligible_population_foods": eligible_populations,
        "selected_observations": len(selected),
        "double_annotated_observations": len(overlap),
        "targeted_merged_flour_observations": len(ambiguous_fao),
        "output_dir": str(output_dir),
        "artifacts": [str(path) for path in [*checksum_artifacts, checksums_file]],
    }


def evaluate_audit(
    annotator_a_file: Path,
    annotator_b_file: Path,
    output_dir: Path,
    adjudications_file: Path | None = None,
) -> dict[str, object]:
    """Evaluate factual correctness and agreement from completed audit sheets.

    Args:
        annotator_a_file: Completed sheet containing every sampled observation.
        annotator_b_file: Completed blind overlap sheet from the second annotator.
        output_dir: Directory receiving JSON, Markdown, and disagreement reports.
        adjudications_file: Optional completed disagreement CSV used to compute
            final adjudicated correctness without changing either annotation sheet.

    Returns:
        Summary containing correctness, verifiability, agreement, and artifacts.
    """
    rows_a = _read_annotated_rows(annotator_a_file, require_complete=True)
    rows_b = _read_annotated_rows(annotator_b_file, require_complete=True)
    by_id_a = {row["sample_id"]: row for row in rows_a}
    unknown = sorted({row["sample_id"] for row in rows_b} - set(by_id_a))
    if unknown:
        raise ValueError(f"Annotator B contains unknown sample IDs: {unknown}")

    disagreements = _disagreement_rows(by_id_a, rows_b)
    adjudications = (
        _read_adjudications(adjudications_file, disagreements)
        if adjudications_file is not None
        else {}
    )
    final_rows = [row.copy() for row in rows_a]
    for row in final_rows:
        decision = adjudications.get(row["sample_id"])
        if decision is not None:
            row["overall_decision"] = decision["adjudicated_decision"]

    report = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "annotator_a": _correctness_metrics(rows_a),
        "adjudicated": _correctness_metrics(final_rows) if adjudications else None,
        "by_stratum": {
            stratum: _correctness_metrics(
                [row for row in rows_a if row["stratum"] == stratum]
            )
            for stratum in sorted({row["stratum"] for row in rows_a})
        },
        "adjudicated_by_stratum": {
            stratum: _correctness_metrics(
                [row for row in final_rows if row["stratum"] == stratum]
            )
            for stratum in sorted({row["stratum"] for row in final_rows})
        } if adjudications else None,
        "field_accuracy": {
            field: _field_metrics(rows_a, field) for field in DECISION_FIELDS
        },
        "agreement": _agreement_metrics(by_id_a, rows_b),
        "inputs": {
            "annotator_a": {
                "path": str(annotator_a_file.resolve()),
                "sha256": _sha256(annotator_a_file),
            },
            "annotator_b": {
                "path": str(annotator_b_file.resolve()),
                "sha256": _sha256(annotator_b_file),
            },
        },
    }
    if adjudications_file is not None:
        report["inputs"]["adjudications"] = {
            "path": str(adjudications_file.resolve()),
            "sha256": "",
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_file = output_dir / "factual-audit-report.json"
    markdown_file = output_dir / "factual-audit-report.md"
    disagreements_file = output_dir / "factual-audit-disagreements.csv"
    errata_file = output_dir / "factual-audit-errata.csv"
    for row in disagreements:
        row.update(adjudications.get(row["sample_id"], {}))
    _write_dict_csv(disagreements_file, disagreements)
    errata = _errata_rows(final_rows, disagreements)
    _write_dict_csv(errata_file, errata, fields=ERRATA_FIELDS)
    report["known_errors"] = {
        "count": len(errata),
        "errata_file": str(errata_file),
        "immutable_release_modified": False,
    }
    if adjudications_file is not None:
        report["inputs"]["adjudications"]["sha256"] = _sha256(adjudications_file)
    report_file.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_file.write_text(_audit_markdown(report), encoding="utf-8")
    return {
        "sample_size": len(rows_a),
        "overall_correctness": report["annotator_a"]["correctness"],
        "adjudicated_correctness": (
            report["adjudicated"]["correctness"] if report["adjudicated"] else None
        ),
        "verifiability": report["annotator_a"]["verifiability"],
        "agreement": report["agreement"],
        "artifacts": [
            str(report_file),
            str(markdown_file),
            str(disagreements_file),
            str(errata_file),
        ],
    }


def _read_adjudications(
    path: Path,
    disagreements: list[dict[str, str]],
) -> dict[str, dict[str, str]]:
    """Validate and index completed adjudications for observed disagreements.

    Args:
        path: Completed disagreement CSV produced by a prior evaluation run.
        disagreements: Fresh disagreements derived from the immutable A and B sheets.

    Returns:
        Adjudication decisions and notes indexed by sample identifier.

    Raises:
        ValueError: If rows are missing, unknown, duplicated, or invalid.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Adjudication sheet does not exist: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {row["sample_id"] for row in disagreements}
    identifiers = [row.get("sample_id", "").strip() for row in rows]
    duplicates = sorted(
        sample_id for sample_id, count in Counter(identifiers).items() if count > 1
    )
    problems = []
    if duplicates:
        problems.append(f"duplicate sample IDs: {duplicates}")
    if set(identifiers) != expected:
        problems.append(
            f"sample IDs differ: missing={sorted(expected - set(identifiers))}, "
            f"unknown={sorted(set(identifiers) - expected)}"
        )
    indexed = {}
    for row_number, row in enumerate(rows, start=2):
        decision = row.get("adjudicated_decision", "").strip()
        note = row.get("adjudication_note", "").strip()
        if decision not in VALID_OVERALL_DECISIONS:
            problems.append(f"row {row_number}: invalid adjudicated_decision")
        if not note:
            problems.append(f"row {row_number}: empty adjudication_note")
        indexed[row.get("sample_id", "").strip()] = {
            "adjudicated_decision": decision,
            "adjudication_note": note,
        }
    if problems:
        raise ValueError("Incomplete or invalid adjudication sheet: " + "; ".join(problems))
    return indexed


def _extract_observations(
    graph: Graph,
    fao_index: dict[str, list[dict[str, object]]],
) -> tuple[dict[str, list[dict[str, str]]], list[dict[str, str]]]:
    """Extract eligible FAO and scholarly food-component observations.

    Args:
        graph: Parsed immutable TSOTSAGraph release.
        fao_index: FAO rows indexed by the normalized ORKG food label.

    Returns:
        Observation pools by source stratum and targeted ambiguous FAO rows.
    """
    pools: dict[str, list[dict[str, str]]] = defaultdict(list)
    ambiguous: list[dict[str, str]] = []
    foods = set(graph.subjects(FOOD_COMPONENT_PREDICATE, None))
    for food in sorted(foods, key=str):
        is_fao = (food, RDF.type, FAO_WEST_AFRICA_FOOD_CLASS) in graph
        if not is_fao and (food, RDF.type, USDA_FOOD_CLASS) in graph:
            continue
        stratum = "fao" if is_fao else "scholarly"
        food_label = _label(graph, food)
        source_rows = fao_index.get(food_label, []) if is_fao else []
        if is_fao and not source_rows:
            continue
        source_iris = _source_iris(graph, food)
        if not is_fao and not source_iris:
            continue
        basis = _first_text(graph.objects(food, SAMPLE_BASIS_PREDICATE))
        for component in sorted(
            set(graph.objects(food, FOOD_COMPONENT_PREDICATE)), key=str
        ):
            name_node = next(
                iter(graph.objects(component, FOOD_COMPONENT_NAME_PREDICATE)), None
            )
            component_label = (
                _label(graph, name_node)
                if isinstance(name_node, URIRef)
                else str(name_node or _label(graph, component))
            )
            quantities = sorted(
                set(graph.objects(component, FOOD_COMPONENT_VALUE_PREDICATE)), key=str
            )
            for quantity in quantities:
                value = _first_text(graph.objects(quantity, NUMERIC_VALUE_PREDICATE))
                if not value:
                    value = _first_text(graph.objects(quantity, RDF.value))
                if not value:
                    continue
                unit_node = next(iter(graph.objects(quantity, UNIT_PREDICATE)), None)
                unit = _label(graph, unit_node) if unit_node is not None else ""
                component_sources = _source_iris(graph, component)
                source_iri = next(iter(component_sources or source_iris), "")
                source_label = (
                    _label(graph, URIRef(source_iri)) if source_iri else ""
                )
                base = {
                    "sample_id": "",
                    "stratum": stratum,
                    "nutrient_group": _nutrient_group(component_label),
                    "observation_iri": str(component),
                    "food_iri": str(food),
                    "food_label": food_label,
                    "component_iri": str(component),
                    "component_label": component_label,
                    "graph_value": value,
                    "graph_unit": unit,
                    "graph_basis": basis,
                    "graph_preparation": _preparation(food_label),
                    "source_iri": source_iri,
                    "source_label": source_label,
                    "source_row_code": "",
                    "source_food_label": "",
                    "source_component_label": "",
                    "source_value": "",
                    "source_unit": "",
                    "source_table_location": source_iri,
                    "auditor_code": "",
                    **{field: "" for field in DECISION_FIELDS},
                    "overall_decision": "",
                    "evidence_note": "",
                }
                if is_fao:
                    matches = _matching_fao_components(source_rows, component_label)
                    if len(source_rows) > 1:
                        for match in matches:
                            ambiguous.append(_with_source(base, match))
                        continue
                    if not matches:
                        continue
                    base = _with_source(base, matches[0])
                pools[stratum].append(base)
    return pools, ambiguous


def _balanced_food_sample(
    rows: list[dict[str, str]],
    size: int,
    randomizer: random.Random,
) -> list[dict[str, str]]:
    """Select at most one observation per food while balancing nutrient groups.

    Args:
        rows: Eligible observations from one source stratum.
        size: Required number of observations.
        randomizer: Seeded random-number generator.

    Returns:
        Selected observation dictionaries.
    """
    by_group_food: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        by_group_food[row["nutrient_group"]][row["food_iri"]].append(row)
    groups = ("macronutrient", "mineral", "vitamin", "other")
    quotas = {group: size // len(groups) for group in groups}
    for group in groups[: size % len(groups)]:
        quotas[group] += 1

    selected: list[dict[str, str]] = []
    used_foods: set[str] = set()
    for group in groups:
        foods = list(by_group_food[group])
        randomizer.shuffle(foods)
        for food in foods:
            if food in used_foods or quotas[group] == 0:
                continue
            selected.append(randomizer.choice(by_group_food[group][food]).copy())
            used_foods.add(food)
            quotas[group] -= 1

    if len(selected) < size:
        remaining = [row for row in rows if row["food_iri"] not in used_foods]
        randomizer.shuffle(remaining)
        for row in remaining:
            if row["food_iri"] in used_foods:
                continue
            selected.append(row.copy())
            used_foods.add(row["food_iri"])
            if len(selected) == size:
                break
    return selected


def _load_fao_rows(source_dir: Path) -> list[dict[str, object]]:
    """Load and validate all grouped FAO import rows.

    Args:
        source_dir: Directory containing JSON arrays produced for the importer.

    Returns:
        Flattened list of FAO food rows with their originating filename.
    """
    rows: list[dict[str, object]] = []
    for path in sorted(source_dir.glob("*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, list):
            raise ValueError(f"Expected a JSON array in {path}")
        for row in value:
            if not isinstance(row, dict):
                raise ValueError(f"Expected object rows in {path}")
            copied = dict(row)
            copied["_source_file"] = path.name
            rows.append(copied)
    return rows


def _index_fao_rows(
    rows: list[dict[str, object]],
) -> dict[str, list[dict[str, object]]]:
    """Index FAO source rows by the normalized label used by the importer.

    Args:
        rows: Flattened FAO importer rows.

    Returns:
        Mapping from ORKG food labels to one or more source rows.
    """
    result: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        food_name = str(row.get("food_name") or "")
        result[f"{_normalize(food_name)}_fao"].append(row)
    return result


def _matching_fao_components(
    source_rows: list[dict[str, object]], component_label: str
) -> list[dict[str, str]]:
    """Find source components corresponding to one graph component label.

    Args:
        source_rows: One or more FAO rows mapped to the graph food resource.
        component_label: Component label represented in the graph.

    Returns:
        Source metadata dictionaries for exact normalized label matches.
    """
    expected = _normalize(component_label)
    matches: list[dict[str, str]] = []
    for row in source_rows:
        components = row.get("components") or []
        if not isinstance(components, list):
            continue
        for component in components:
            if not isinstance(component, dict):
                continue
            name = str(component.get("name") or "")
            if _normalize(name) != expected:
                continue
            matches.append(
                {
                    "source_iri": str(row.get("extracted_from") or FAO_WEST_AFRICA_DATASET),
                    "source_label": "FAO/INFOODS West African Food Composition Table 2019",
                    "source_row_code": str(row.get("code") or ""),
                    "source_food_label": str(
                        row.get("food_name_english") or row.get("food_name") or ""
                    ),
                    "source_component_label": name,
                    "source_value": str(component.get("value") or ""),
                    "source_unit": str(component.get("unit") or ""),
                    "source_table_location": (
                        f"{row.get('_source_file', '')}#code={row.get('code', '')}"
                    ),
                }
            )
    return matches


def _with_source(base: dict[str, str], source: dict[str, str]) -> dict[str, str]:
    """Return a copy of an observation populated with source evidence.

    Args:
        base: Graph-derived audit observation.
        source: Source-row fields matched to the observation.

    Returns:
        Combined audit row.
    """
    row = base.copy()
    row.update(source)
    return row


def _source_iris(graph: Graph, resource: object) -> list[str]:
    """Collect direct provenance targets for a graph resource.

    Args:
        graph: Parsed RDF graph.
        resource: Food or component RDF node.

    Returns:
        Sorted provenance target IRIs.
    """
    return sorted(
        str(value)
        for value in graph.objects(resource, PROV.wasDerivedFrom)
        if isinstance(value, URIRef)
    )


def _label(graph: Graph, resource: object) -> str:
    """Resolve an RDF resource to its first explicit label or IRI suffix.

    Args:
        graph: Parsed RDF graph.
        resource: RDF node to label.

    Returns:
        Human-readable label string.
    """
    value = _first_text(graph.objects(resource, RDFS.label))
    return value or str(resource).rstrip("/").rsplit("/", maxsplit=1)[-1]


def _first_text(values: Iterable[object]) -> str:
    """Return the lexical form of the first value in an iterable.

    Args:
        values: RDF terms or ordinary values.

    Returns:
        First lexical form, or an empty string when the iterable is empty.
    """
    value = next(iter(values), "")
    return str(value)


def _normalize(value: str) -> str:
    """Reproduce the importer's stable ASCII identifier normalization.

    Args:
        value: Label to normalize.

    Returns:
        Lowercase underscore-separated identifier.
    """
    value = unicodedata.normalize("NFKD", value)
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = value.lower().strip().replace("&", "and")
    value = re.sub(r"[ \-_/']", "_", value)
    value = re.sub(r"[^a-z0-9_]", "", value)
    return re.sub(r"_+", "_", value).strip("_")


def _nutrient_group(label: str) -> str:
    """Assign a component to a reproducible broad nutrient group.

    Args:
        label: Food-component label.

    Returns:
        One of ``macronutrient``, ``mineral``, ``vitamin``, or ``other``.
    """
    text = _normalize(label)
    vitamins = ("vitamin", "folate", "folic", "retinol", "carotene", "thiam", "riboflav", "niacin")
    minerals = ("calcium", "iron", "magnesium", "phosph", "potassium", "sodium", "zinc", "copper", "mangan", "selen")
    macros = ("protein", "fat", "lipid", "carbohydrate", "fibre", "fiber", "water", "energy", "alcohol", "ash")
    if any(token in text for token in vitamins):
        return "vitamin"
    if any(token in text for token in minerals):
        return "mineral"
    if any(token in text for token in macros):
        return "macronutrient"
    return "other"


def _preparation(food_label: str) -> str:
    """Infer a coarse preparation descriptor from a food label.

    Args:
        food_label: Food label represented in the release.

    Returns:
        Matched preparation token or ``unspecified``.
    """
    normalized = _normalize(food_label)
    for token in ("boiled", "cooked", "dried", "fried", "roasted", "raw", "fresh", "smoked", "fermented"):
        if token in normalized:
            return token
    return "unspecified"


def _blind_rows(rows: list[dict[str, str]], auditor: str) -> list[dict[str, str]]:
    """Prepare independent annotation rows without prior decisions.

    Args:
        rows: Frozen audit observations.
        auditor: Anonymous auditor code inserted into each row.

    Returns:
        Copies with all decisions and notes cleared.
    """
    blinded = []
    for source in rows:
        row = source.copy()
        row["auditor_code"] = auditor
        for field in (*DECISION_FIELDS, "overall_decision", "evidence_note"):
            row[field] = ""
        blinded.append(row)
    return blinded


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    """Write audit rows with the canonical stable column order.

    Args:
        path: Destination CSV path.
        rows: Audit records to serialize.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=AUDIT_FIELDS,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def _read_annotated_rows(path: Path, require_complete: bool) -> list[dict[str, str]]:
    """Read and validate an annotation sheet.

    Args:
        path: CSV annotation sheet.
        require_complete: Whether every decision field must be valid and populated.

    Returns:
        Validated row dictionaries.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Annotation sheet does not exist: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not require_complete:
        return rows
    problems = []
    for row_number, row in enumerate(rows, start=2):
        for field in DECISION_FIELDS:
            if row.get(field, "").strip() not in VALID_FIELD_DECISIONS:
                problems.append(f"row {row_number}: invalid {field}")
        if row.get("overall_decision", "").strip() not in VALID_OVERALL_DECISIONS:
            problems.append(f"row {row_number}: invalid overall_decision")
    if problems:
        raise ValueError("Incomplete or invalid annotation sheet: " + "; ".join(problems[:20]))
    return rows


def _correctness_metrics(rows: list[dict[str, str]]) -> dict[str, object]:
    """Compute correctness and verifiability with Wilson intervals.

    Args:
        rows: Completed annotation records.

    Returns:
        Counts, rates, and 95% Wilson confidence intervals.
    """
    total = len(rows)
    verifiable = [row for row in rows if row["overall_decision"] != "unverifiable"]
    correct = sum(
        row["overall_decision"] in {"correct", "correct_after_normalization"}
        for row in verifiable
    )
    return {
        "total": total,
        "verifiable": len(verifiable),
        "correct": correct,
        "incorrect": len(verifiable) - correct,
        "unverifiable": total - len(verifiable),
        "correctness": _rate(correct, len(verifiable)),
        "correctness_wilson_95": _wilson(correct, len(verifiable)),
        "verifiability": _rate(len(verifiable), total),
        "verifiability_wilson_95": _wilson(len(verifiable), total),
    }


def _field_metrics(rows: list[dict[str, str]], field: str) -> dict[str, object]:
    """Compute one field's accuracy among applicable, verifiable decisions.

    Args:
        rows: Completed annotation records.
        field: Decision column to summarize.

    Returns:
        Field-level counts, accuracy, and Wilson interval.
    """
    eligible = [row for row in rows if row[field] not in {"not_applicable", "unverifiable"}]
    correct = sum(row[field] == "correct" for row in eligible)
    return {
        "eligible": len(eligible),
        "correct": correct,
        "incorrect": len(eligible) - correct,
        "accuracy": _rate(correct, len(eligible)),
        "wilson_95": _wilson(correct, len(eligible)),
    }


def _agreement_metrics(
    by_id_a: dict[str, dict[str, str]], rows_b: list[dict[str, str]]
) -> dict[str, object]:
    """Compute raw agreement, Cohen's kappa, and Gwet's AC1.

    Args:
        by_id_a: Annotator A rows indexed by sample identifier.
        rows_b: Completed overlap rows from annotator B.

    Returns:
        Overall-decision agreement statistics.
    """
    pairs = [
        (by_id_a[row["sample_id"]]["overall_decision"], row["overall_decision"])
        for row in rows_b
    ]
    n = len(pairs)
    observed = _rate(sum(left == right for left, right in pairs), n)
    labels = sorted(VALID_OVERALL_DECISIONS)
    marg_a = Counter(left for left, _ in pairs)
    marg_b = Counter(right for _, right in pairs)
    expected = sum((marg_a[label] / n) * (marg_b[label] / n) for label in labels) if n else 0.0
    kappa = (observed - expected) / (1 - expected) if n and expected < 1 else None
    pooled = {label: (marg_a[label] + marg_b[label]) / (2 * n) for label in labels} if n else {}
    categories = len(labels)
    chance_ac1 = sum(probability * (1 - probability) for probability in pooled.values()) / (categories - 1) if n and categories > 1 else 0.0
    ac1 = (observed - chance_ac1) / (1 - chance_ac1) if n and chance_ac1 < 1 else None
    return {
        "overlap": n,
        "raw_agreement": observed,
        "cohen_kappa": round(kappa, 6) if kappa is not None else None,
        "gwet_ac1": round(ac1, 6) if ac1 is not None else None,
        "disagreements": sum(left != right for left, right in pairs),
    }


def _disagreement_rows(
    by_id_a: dict[str, dict[str, str]], rows_b: list[dict[str, str]]
) -> list[dict[str, str]]:
    """Create an adjudication-oriented list of annotator disagreements.

    Args:
        by_id_a: Annotator A rows indexed by sample identifier.
        rows_b: Annotator B overlap rows.

    Returns:
        Rows whose overall or field-level decisions differ.
    """
    result = []
    compared = (*DECISION_FIELDS, "overall_decision")
    for row_b in rows_b:
        row_a = by_id_a[row_b["sample_id"]]
        differences = [field for field in compared if row_a[field] != row_b[field]]
        if differences:
            result.append(
                {
                    "sample_id": row_b["sample_id"],
                    "food_label": row_b["food_label"],
                    "component_label": row_b["component_label"],
                    "differing_fields": ";".join(differences),
                    "annotator_a_overall": row_a["overall_decision"],
                    "annotator_b_overall": row_b["overall_decision"],
                    "adjudicated_decision": "",
                    "adjudication_note": "",
                }
            )
    return result


def _errata_rows(
    final_rows: list[dict[str, str]],
    disagreements: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Build machine-readable errata for adjudicated incorrect observations.

    Args:
        final_rows: Primary annotation rows after applying adjudicated decisions.
        disagreements: Disagreement rows enriched with adjudication decisions.

    Returns:
        Stable rows identifying known errors without altering the audited release.
    """
    disagreement_by_id = {row["sample_id"]: row for row in disagreements}
    result = []
    for row in final_rows:
        if row["overall_decision"] != "incorrect":
            continue
        incorrect_fields = [
            field.removesuffix("_decision")
            for field in DECISION_FIELDS
            if row.get(field) == "incorrect"
        ]
        disagreement = disagreement_by_id.get(row["sample_id"], {})
        if not incorrect_fields:
            incorrect_fields = [
                field.removesuffix("_decision")
                for field in disagreement.get("differing_fields", "").split(";")
                if field and field != "overall_decision"
            ]
        actions = []
        for field in incorrect_fields:
            if field == "value":
                actions.append("correct_value_or_association")
            elif field == "unit":
                actions.append("correct_unit")
            else:
                actions.append(f"correct_{field}")
        result.append(
            {
                "sample_id": row["sample_id"],
                "observation_iri": row["observation_iri"],
                "food_iri": row["food_iri"],
                "food_label": row["food_label"],
                "component_iri": row["component_iri"],
                "component_label": row["component_label"],
                "published_value": row["graph_value"],
                "published_unit": row["graph_unit"],
                "incorrect_fields": ";".join(incorrect_fields),
                "recommended_action": ";".join(dict.fromkeys(actions)),
                "source_iri": row["source_iri"],
                "source_location": row["source_table_location"],
                "source_value": row["source_value"],
                "source_unit": row["source_unit"],
                "final_evidence_note": disagreement.get("adjudication_note", "")
                or row["evidence_note"],
                "evidence_note": row["evidence_note"],
                "adjudication_note": disagreement.get("adjudication_note", ""),
                "status": "known_error_in_immutable_v2.1.0",
            }
        )
    return sorted(result, key=lambda item: item["sample_id"])


def _audit_markdown(report: dict[str, object]) -> str:
    """Render a concise paper-facing factual-audit summary.

    Args:
        report: Complete factual-audit report dictionary.

    Returns:
        Markdown report text.
    """
    overall = report["annotator_a"]
    final = report.get("adjudicated")
    agreement = report["agreement"]
    lines = [
        "# TSOTSAGraph Factual Audit\n",
        f"- Audited observations: {overall['total']}",
        f"- Verifiability: {overall['verifiability']:.3f}",
        f"- Annotator A pre-adjudication correctness: {overall['correctness']:.3f}",
        f"- Pre-adjudication 95% Wilson interval: [{overall['correctness_wilson_95'][0]:.3f}, {overall['correctness_wilson_95'][1]:.3f}]",
        f"- Double-annotated observations: {agreement['overlap']}",
        f"- Raw agreement: {agreement['raw_agreement']:.3f}",
        f"- Cohen's kappa: {agreement['cohen_kappa']}",
        f"- Gwet's AC1: {agreement['gwet_ac1']}\n",
    ]
    if final:
        lines.extend(
            [
                "## Adjudicated Estimate\n",
                f"- Correct observations: {final['correct']}/{final['verifiable']}",
                f"- Final correctness: {final['correctness']:.3f}",
                f"- 95% Wilson interval: [{final['correctness_wilson_95'][0]:.3f}, {final['correctness_wilson_95'][1]:.3f}]\n",
            ]
        )
    lines.extend([
        "## By Source Stratum\n",
        "| Stratum | n | Verifiable | Correctness | 95% CI |",
        "|---|---:|---:|---:|---:|",
    ])
    strata = report.get("adjudicated_by_stratum") or report["by_stratum"]
    for stratum, metrics in strata.items():
        interval = metrics["correctness_wilson_95"]
        lines.append(
            f"| {stratum} | {metrics['total']} | {metrics['verifiable']} | "
            f"{metrics['correctness']:.3f} | [{interval[0]:.3f}, {interval[1]:.3f}] |"
        )
    return "\n".join(lines) + "\n"


def _write_dict_csv(
    path: Path,
    rows: list[dict[str, str]],
    fields: Iterable[str] | None = None,
) -> None:
    """Write dictionaries to CSV while preserving an empty report header.

    Args:
        path: Destination CSV path.
        rows: Homogeneous dictionaries to write.
        fields: Optional stable header used when ``rows`` is empty.
    """
    resolved_fields = list(fields or ()) or (list(rows[0]) if rows else [
        "sample_id", "food_label", "component_label", "differing_fields",
        "annotator_a_overall", "annotator_b_overall", "adjudicated_decision",
        "adjudication_note",
    ])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=resolved_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _rate(numerator: int, denominator: int) -> float:
    """Calculate a rounded rate with a zero-denominator safeguard.

    Args:
        numerator: Number of successful observations.
        denominator: Number of eligible observations.

    Returns:
        Six-decimal rate, or zero when no observation is eligible.
    """
    return round(numerator / denominator, 6) if denominator else 0.0


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """Compute a two-sided Wilson score interval for a binomial proportion.

    Args:
        successes: Number of observed successes.
        total: Number of Bernoulli observations.
        z: Standard-normal critical value; the default gives 95% confidence.

    Returns:
        Lower and upper interval bounds rounded to six decimals.
    """
    if total == 0:
        return [0.0, 0.0]
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = proportion + z * z / (2 * total)
    margin = z * math.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    )
    return [round((centre - margin) / denominator, 6), round((centre + margin) / denominator, 6)]


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest of one file.

    Args:
        path: File to hash.

    Returns:
        Lowercase hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_sha256(path: Path) -> str:
    """Compute a stable aggregate digest for all JSON files in a directory.

    Args:
        path: Directory containing immutable source JSON files.

    Returns:
        Hexadecimal digest over relative names and file contents.
    """
    digest = hashlib.sha256()
    for file_path in sorted(path.glob("*.json")):
        digest.update(file_path.name.encode("utf-8"))
        digest.update(bytes.fromhex(_sha256(file_path)))
    return digest.hexdigest()


def _csv_row_count(path: Path) -> int:
    """Count data rows in a CSV artifact.

    Args:
        path: CSV file with one header row.

    Returns:
        Number of records excluding the header.
    """
    with path.open("r", encoding="utf-8", newline="") as stream:
        return max(sum(1 for _ in stream) - 1, 0)
