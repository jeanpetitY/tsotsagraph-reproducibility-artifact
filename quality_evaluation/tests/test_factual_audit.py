import csv
import json
from pathlib import Path

from rdflib import Graph, Literal, RDF, RDFS, URIRef

from tsotsa_quality_evaluation.factual_audit import (
    AUDIT_FIELDS,
    DECISION_FIELDS,
    evaluate_audit,
    generate_audit_sample,
)
from tsotsa_quality_evaluation.vocabulary import (
    FAO_WEST_AFRICA_FOOD_CLASS,
    FOOD_COMPONENT_NAME_PREDICATE,
    FOOD_COMPONENT_PREDICATE,
    FOOD_COMPONENT_VALUE_PREDICATE,
    NUMERIC_VALUE_PREDICATE,
    PROV,
    SAMPLE_BASIS_PREDICATE,
    UNIT_PREDICATE,
)


def test_generate_audit_sample_is_stratified_and_reproducible(tmp_path: Path) -> None:
    """The sampler must select one FAO and one scholarly observation reproducibly."""
    graph_file = tmp_path / "graph.ttl"
    fao_dir = tmp_path / "fao"
    fao_dir.mkdir()
    _write_fixture_graph(graph_file)
    (fao_dir / "foods.json").write_text(
        json.dumps(
            [
                {
                    "code": "01_001",
                    "food_name": "cassava boiled",
                    "food_name_english": "Cassava, boiled",
                    "extracted_from": "https://example.org/fao",
                    "components": [{"name": "Protein, total", "value": "1.2", "unit": "g"}],
                }
            ]
        ),
        encoding="utf-8",
    )

    first = generate_audit_sample(
        graph_file, fao_dir, tmp_path / "first", per_stratum=1,
        overlap_per_stratum=1, seed=42
    )
    second = generate_audit_sample(
        graph_file, fao_dir, tmp_path / "second", per_stratum=1,
        overlap_per_stratum=1, seed=42
    )

    assert first["selected_observations"] == 2
    assert first["eligible_population_foods"] == {"fao": 1, "scholarly": 1}
    assert first["release_fao_foods"] == 1
    assert (tmp_path / "first/frozen-sample.csv").read_text() == (
        tmp_path / "second/frozen-sample.csv"
    ).read_text()
    with (tmp_path / "first/frozen-sample.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["stratum"] for row in rows} == {"fao", "scholarly"}
    fao = next(row for row in rows if row["stratum"] == "fao")
    assert fao["source_row_code"] == "01_001"
    assert fao["source_value"] == "1.2"


def test_evaluate_audit_reports_correctness_and_agreement(tmp_path: Path) -> None:
    """Evaluation must report verifiable correctness and overlap agreement."""
    rows = []
    for sample_id, overall in (("AUD-001", "correct"), ("AUD-002", "incorrect")):
        row = {field: "" for field in AUDIT_FIELDS}
        row.update(
            {
                "sample_id": sample_id,
                "stratum": "fao" if sample_id.endswith("1") else "scholarly",
                "food_label": sample_id,
                "component_label": "Protein",
                "overall_decision": overall,
            }
        )
        for field in DECISION_FIELDS:
            row[field] = "correct" if overall == "correct" else "incorrect"
        rows.append(row)
    annotator_a = tmp_path / "a.csv"
    annotator_b = tmp_path / "b.csv"
    _write_rows(annotator_a, rows)
    _write_rows(annotator_b, [rows[0]])

    result = evaluate_audit(annotator_a, annotator_b, tmp_path / "report")

    assert result["sample_size"] == 2
    assert result["overall_correctness"] == 0.5
    assert result["verifiability"] == 1.0
    assert result["agreement"]["raw_agreement"] == 1.0
    with (tmp_path / "report/factual-audit-errata.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        errata = list(csv.DictReader(stream))
    assert [row["sample_id"] for row in errata] == ["AUD-002"]


def test_evaluate_audit_applies_adjudications_without_changing_raw_agreement(
    tmp_path: Path,
) -> None:
    """Adjudication must update final correctness while preserving raw agreement."""
    rows = []
    for sample_id in ("AUD-001", "AUD-002"):
        row = {field: "" for field in AUDIT_FIELDS}
        row.update(
            {
                "sample_id": sample_id,
                "stratum": "scholarly",
                "food_label": sample_id,
                "component_label": "Zinc",
                "overall_decision": "correct",
            }
        )
        for field in DECISION_FIELDS:
            row[field] = "correct"
        rows.append(row)
    annotator_a = tmp_path / "a.csv"
    annotator_b = tmp_path / "b.csv"
    adjudications = tmp_path / "adjudications.csv"
    _write_rows(annotator_a, rows)
    b_row = rows[0].copy()
    b_row["value_decision"] = "incorrect"
    b_row["overall_decision"] = "incorrect"
    _write_rows(annotator_b, [b_row])
    with adjudications.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "sample_id", "food_label", "component_label", "differing_fields",
                "annotator_a_overall", "annotator_b_overall",
                "adjudicated_decision", "adjudication_note",
            ),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerow(
            {
                "sample_id": "AUD-001",
                "adjudicated_decision": "incorrect",
                "adjudication_note": "Source confirms the second decision.",
            }
        )

    result = evaluate_audit(
        annotator_a,
        annotator_b,
        tmp_path / "report",
        adjudications_file=adjudications,
    )

    assert result["overall_correctness"] == 1.0
    assert result["adjudicated_correctness"] == 0.5
    assert result["agreement"]["raw_agreement"] == 0.0
    with (tmp_path / "report/factual-audit-errata.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        errata = list(csv.DictReader(stream))
    assert errata[0]["sample_id"] == "AUD-001"
    assert errata[0]["incorrect_fields"] == "value"
    assert errata[0]["recommended_action"] == "correct_value_or_association"


def _write_fixture_graph(path: Path) -> None:
    """Create a minimal graph containing one observation per source stratum."""
    graph = Graph()
    unit = URIRef("https://example.org/unit/g")
    graph.add((unit, RDFS.label, Literal("g")))
    for prefix, is_fao in (("cassava_boiled_fao", True), ("eru", False)):
        food = URIRef(f"https://example.org/food/{prefix}")
        component = URIRef(f"https://example.org/component/{prefix}")
        quantity = URIRef(f"https://example.org/quantity/{prefix}")
        graph.add((food, RDFS.label, Literal(prefix)))
        graph.add((food, SAMPLE_BASIS_PREDICATE, Literal("100g")))
        graph.add((food, FOOD_COMPONENT_PREDICATE, component))
        graph.add((component, FOOD_COMPONENT_NAME_PREDICATE, Literal("Protein, total")))
        graph.add((component, FOOD_COMPONENT_VALUE_PREDICATE, quantity))
        graph.add((quantity, NUMERIC_VALUE_PREDICATE, Literal("1.2")))
        graph.add((quantity, UNIT_PREDICATE, unit))
        if is_fao:
            graph.add((food, RDF.type, FAO_WEST_AFRICA_FOOD_CLASS))
        else:
            graph.add((food, PROV.wasDerivedFrom, URIRef("https://example.org/paper")))
    graph.serialize(path, format="turtle")


def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    """Write test annotation rows in the production column order."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=AUDIT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
