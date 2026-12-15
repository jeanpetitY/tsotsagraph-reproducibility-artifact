import hashlib
import csv
import json
import tempfile
import unittest
from pathlib import Path

from rdflib import Graph, Literal, OWL, RDF, RDFS, URIRef

from tsotsa_quality_evaluation.evaluator import evaluate_graph
from tsotsa_quality_evaluation.vocabulary import SH


class QualityEvaluatorTest(unittest.TestCase):
    """Verify intrinsic metrics on a deliberately inconsistent toy graph."""

    def test_reports_schema_disjointness_and_shacl_violations(self) -> None:
        """Detect independent vocabulary, logical, and constraint problems."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph_file = root / "graph.ttl"
            graph = Graph()
            food_class = URIRef("http://orkg.org/orkg/class/C34019")
            ingredient_class = URIRef("http://orkg.org/orkg/class/C77007")
            contribution_class = URIRef("http://orkg.org/orkg/class/Contribution")
            food = URIRef("http://orkg.org/orkg/resource/R1")
            ingredient = URIRef("http://orkg.org/orkg/resource/R2")
            predicate = URIRef("http://orkg.org/orkg/predicate/P1")
            shape = URIRef("https://tsotsa.org/shape/test/FoodShape")
            property_shape = URIRef("https://tsotsa.org/shape/test/name")

            graph.add((food_class, RDF.type, OWL.Class))
            graph.add((ingredient_class, RDF.type, OWL.Class))
            graph.add((food_class, OWL.disjointWith, ingredient_class))
            graph.add((ingredient_class, RDFS.subClassOf, food_class))
            graph.add((food, RDF.type, food_class))
            graph.add((food, RDF.type, ingredient_class))
            graph.add((food, RDF.type, contribution_class))
            graph.add((ingredient, RDF.type, ingredient_class))
            graph.add((ingredient, RDFS.label, Literal("ingredient")))
            graph.add((predicate, RDF.type, OWL.ObjectProperty))
            graph.add((predicate, RDF.type, OWL.DatatypeProperty))
            graph.add((food, predicate, Literal("literal on object property")))
            graph.add((shape, RDF.type, SH.NodeShape))
            graph.add((shape, SH.targetClass, food_class))
            graph.add((shape, SH.property, property_shape))
            graph.add((property_shape, RDF.type, SH.PropertyShape))
            graph.add((property_shape, SH.path, RDFS.label))
            graph.add((property_shape, SH.minCount, Literal(1)))
            graph.serialize(graph_file, format="turtle")

            summary = evaluate_graph(
                graph_file,
                root / "output",
                run_shacl=True,
            )
            report = json.loads(
                (root / "output" / "quality-report.json").read_text()
            )

            self.assertFalse(summary["shacl_conforms"])
            self.assertEqual(
                1,
                report["dimensions"]["vocabulary"][
                    "object_datatype_punning_count"
                ],
            )
            self.assertEqual(
                1,
                report["dimensions"]["disjointness"]["explicit_conflict_count"],
            )
            self.assertEqual(1, report["dimensions"]["shacl"]["result_count"])
            self.assertEqual(
                1,
                report["dimensions"]["shacl"]["path_counts"][str(RDFS.label)],
            )
            self.assertEqual(report["dimensions"]["structure"]["triples"], summary["triple_count"])
            self.assertTrue((root / "output" / "quality-issues.csv").is_file())
            populations = {
                row["population_scope"]: row["instance_count"]
                for row in report["dimensions"]["property_completeness"]["shapes"]
            }
            self.assertEqual(2, populations["class_closure"])
            self.assertEqual(1, populations["selected_food_resources"])

    def test_accepts_generic_declaration_for_mixed_rdf_property(self) -> None:
        """Treat a mixed rdf:Property as modeled rather than undeclared."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph_file = root / "graph.ttl"
            graph = Graph()
            subject = URIRef("http://orkg.org/orkg/resource/R1")
            target = URIRef("http://orkg.org/orkg/resource/R2")
            predicate = URIRef("http://orkg.org/orkg/predicate/P1")
            graph.add((predicate, RDF.type, RDF.Property))
            graph.add((subject, predicate, target))
            graph.add((subject, predicate, Literal("alternate value")))
            graph.serialize(graph_file, format="turtle")

            evaluate_graph(graph_file, root / "output", run_shacl=False)
            report = json.loads(
                (root / "output" / "quality-report.json").read_text()
            )

            schema = report["dimensions"]["schema_consistency"]
            self.assertEqual(1, schema["generic_mixed_property_count"])
            self.assertEqual(0, schema["undeclared_property_count"])
            self.assertNotIn("undeclared_orkg_property", report["issue_summary"])

    def test_verifies_graph_checksum_from_release_files(self) -> None:
        """Read the current release manifest ``files`` checksum inventory."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph_file = root / "graph.ttl"
            graph = Graph()
            graph.add(
                (
                    URIRef("http://orkg.org/orkg/resource/R1"),
                    RDFS.label,
                    Literal("food"),
                )
            )
            graph.serialize(graph_file, format="turtle")
            checksum = hashlib.sha256(graph_file.read_bytes()).hexdigest()
            manifest_file = root / "manifest.json"
            manifest_file.write_text(
                json.dumps(
                    {
                        "version": "v-test",
                        "files": [
                            {"path": graph_file.name, "sha256": checksum}
                        ],
                    }
                ),
                encoding="utf-8",
            )

            evaluate_graph(
                graph_file,
                root / "output",
                release_manifest=manifest_file,
                run_shacl=False,
            )
            report = json.loads(
                (root / "output" / "quality-report.json").read_text()
            )

            release = report["input"]["release_manifest"]
            self.assertEqual(checksum, release["graph_expected_sha256"])
            self.assertTrue(release["graph_checksum_verified"])

    def test_writes_non_destructive_curation_candidate(self) -> None:
        """Suggest merging an unsourced food with its sourced exact duplicate."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph_file = root / "graph.ttl"
            graph = Graph()
            food_class = URIRef("http://orkg.org/orkg/class/C34019")
            contribution = URIRef("http://orkg.org/orkg/class/Contribution")
            provenance = URIRef("http://www.w3.org/ns/prov#wasDerivedFrom")
            missing = URIRef("http://orkg.org/orkg/resource/R1")
            sourced = URIRef("http://orkg.org/orkg/resource/R2")
            article = URIRef("http://orkg.org/orkg/resource/R3")
            for resource in (missing, sourced):
                graph.add((resource, RDF.type, food_class))
                graph.add((resource, RDF.type, contribution))
                graph.add((resource, RDFS.label, Literal("Bread01")))
            graph.add((sourced, provenance, article))
            graph.serialize(graph_file, format="turtle")

            evaluate_graph(graph_file, root / "output", run_shacl=False)
            with (root / "output" / "curation-review.csv").open() as stream:
                rows = list(csv.DictReader(stream))

            self.assertEqual(1, len(rows))
            self.assertEqual(str(missing), rows[0]["source_uri"])
            self.assertEqual(str(sourced), rows[0]["candidate_uri"])
            self.assertEqual("merge_exact_duplicate", rows[0]["suggested_action"])
            self.assertEqual("", rows[0]["semantic_decision"])
            self.assertEqual("", rows[0]["orkg_action"])


if __name__ == "__main__":
    unittest.main()
