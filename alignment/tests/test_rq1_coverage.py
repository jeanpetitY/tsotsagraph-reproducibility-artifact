"""Tests for the RQ1 African-food coverage analysis."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from rdflib import Graph, Literal, RDF, RDFS, URIRef
from rdflib.namespace import PROV

from alignment.services.rq1_coverage import evaluate_rq1_coverage


class Rq1CoverageTest(unittest.TestCase):
    """Validate descriptive coverage and external-link interpretation."""

    def test_report_separates_internal_and_external_coverage(self) -> None:
        """Compute exact graph coverage and candidate-constrained link bounds."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph_file = root / "graph.ttl"
            mapping_file = root / "foodon.csv"
            final_file = root / "evaluation.json"
            self._write_graph(graph_file)
            self._write_mapping(mapping_file)
            final_file.write_text(
                json.dumps({
                    "final": {
                        "source_count": 2,
                        "primary_alignment_link_count": 1,
                        "primary_alignment_yield": 0.5,
                        "confidence_intervals_95": {
                            "primary_alignment_yield": [0.25, 0.75]
                        },
                    }
                }),
                encoding="utf-8",
            )

            summary = evaluate_rq1_coverage(
                graph_file=graph_file,
                output_dir=root / "output",
                mapping_files={"foodon": mapping_file},
                end_to_end_reports={"foodon": final_file},
            )

            self.assertEqual(2, summary["fao_food_count"])
            report = json.loads(
                (root / "output" / "rq1-coverage-report.json").read_text()
            )
            self.assertEqual(
                0.5,
                report["descriptive_coverage"]["ingredient"]["coverage"],
            )
            self.assertEqual(
                1,
                report["historical_mapping_lower_bounds"]["foodon"][
                    "primary_subject_count"
                ],
            )
            estimate = report["end_to_end_sample_estimates"]["foodon"]
            self.assertEqual(
                {"lower": 0.25, "upper": 0.75},
                estimate["confidence_interval_95"],
            )
            self.assertNotIn("implied_population_count", estimate)
            self.assertTrue((root / "output" / "fao-food-coverage.csv").exists())
            self.assertIn(
                "candidate-constrained lower bound",
                (root / "output" / "rq1-coverage-table.md").read_text(),
            )

    def test_pending_end_to_end_report_is_rejected(self) -> None:
        """Prevent preliminary annotator results from entering RQ1 estimates."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph_file = root / "graph.ttl"
            pending_file = root / "pending.json"
            self._write_graph(graph_file)
            pending_file.write_text('{"agreement": {}}', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "not adjudicated"):
                evaluate_rq1_coverage(
                    graph_file=graph_file,
                    output_dir=root / "output",
                    end_to_end_reports={"foodon": pending_file},
                )

    @staticmethod
    def _write_graph(path: Path) -> None:
        """Write two FAO foods with deliberately different descriptions."""
        graph = Graph()
        fao = URIRef("http://orkg.org/orkg/class/C133000")
        ingredient_predicate = URIRef("http://orkg.org/orkg/predicate/P6003")
        component_predicate = URIRef("http://orkg.org/orkg/predicate/P62073")
        component_name = URIRef("http://orkg.org/orkg/predicate/P62093")
        component_value = URIRef("http://orkg.org/orkg/predicate/P5086")
        numeric_value = URIRef("http://orkg.org/orkg/predicate/P45075")
        unit = URIRef("http://orkg.org/orkg/predicate/P45076")
        first = URIRef("https://example.org/food/1")
        second = URIRef("https://example.org/food/2")
        ingredient = URIRef("https://example.org/ingredient/1")
        observation = URIRef("https://example.org/observation/1")
        quantity = URIRef("https://example.org/quantity/1")
        for food, label in ((first, "Eru"), (second, "Keleng keleng")):
            graph.add((food, RDF.type, fao))
            graph.add((food, RDFS.label, Literal(label)))
            graph.add((food, PROV.wasDerivedFrom, URIRef("https://example.org/fao")))
        graph.add((first, ingredient_predicate, ingredient))
        graph.add((first, component_predicate, observation))
        graph.add((observation, component_name, Literal("Protein")))
        graph.add((observation, component_value, quantity))
        graph.add((quantity, numeric_value, Literal(3.0)))
        graph.add((quantity, unit, URIRef("https://example.org/unit/g")))
        graph.serialize(path, format="ttl")

    @staticmethod
    def _write_mapping(path: Path) -> None:
        """Write one accepted FoodOn mapping and one rejected candidate."""
        fields = ("subject_iri", "target_iri", "status", "final_relation")
        rows = [
            {
                "subject_iri": "https://example.org/food/1",
                "target_iri": "https://example.org/foodon/1",
                "status": "accepted",
                "final_relation": "rdf:type",
            },
            {
                "subject_iri": "https://example.org/food/2",
                "target_iri": "https://example.org/foodon/2",
                "status": "rejected",
                "final_relation": "",
            },
        ]
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
