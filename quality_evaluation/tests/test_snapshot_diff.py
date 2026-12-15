import csv
import json
import tempfile
import unittest
from pathlib import Path

from rdflib import Graph, Literal, RDF, RDFS, URIRef

from tsotsa_quality_evaluation.snapshot_diff import compare_snapshots


class SnapshotDiffTest(unittest.TestCase):
    """Verify reproducible snapshot and mapping compatibility checks."""

    def test_accepts_expected_removal_and_surviving_mapping_source(self) -> None:
        """Permit a reviewed deletion without invalidating existing mappings."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline_file = root / "baseline.ttl"
            candidate_file = root / "candidate.ttl"
            mappings_dir = root / "mappings"
            mappings_dir.mkdir()
            review_file = root / "curation.csv"
            output_dir = root / "output"

            food_class = URIRef("http://orkg.org/orkg/class/C34019")
            contribution = URIRef("http://orkg.org/orkg/class/Contribution")
            keep = URIRef("http://orkg.org/orkg/resource/R1")
            deleted = URIRef("http://orkg.org/orkg/resource/R2")
            mapped_source = URIRef("http://orkg.org/orkg/resource/R3")
            for path, foods in (
                (baseline_file, (keep, deleted)),
                (candidate_file, (keep,)),
            ):
                graph = Graph()
                for food in foods:
                    graph.add((food, RDF.type, food_class))
                    graph.add((food, RDF.type, contribution))
                    graph.add((food, RDFS.label, Literal(str(food).rsplit("/", 1)[-1])))
                graph.add((mapped_source, RDF.type, URIRef("http://orkg.org/orkg/class/C77007")))
                graph.add((mapped_source, RDFS.label, Literal("ingredient")))
                graph.serialize(path, format="turtle")

            mapping = Graph()
            assertion = URIRef("https://tsotsa.org/alignment/test")
            mapping.add(
                (
                    assertion,
                    URIRef("http://www.w3.org/ns/prov#wasDerivedFrom"),
                    mapped_source,
                )
            )
            mapping.serialize(mappings_dir / "mapping.ttl", format="turtle")
            with review_file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("source_uri", "orkg_action"),
                    lineterminator="\n",
                )
                writer.writeheader()
                writer.writerow({"source_uri": deleted, "orkg_action": "deleted"})

            summary = compare_snapshots(
                baseline_file,
                candidate_file,
                output_dir,
                mappings_dir=mappings_dir,
                curation_review=review_file,
            )
            report = json.loads((output_dir / "snapshot-diff.json").read_text())

            self.assertTrue(summary["ready_for_linked_release"])
            self.assertEqual(1, summary["removed_foods"])
            self.assertEqual(0, summary["dangling_mapped_sources"])
            self.assertEqual(1, report["curation"]["expected_deletions_removed"])
            with (output_dir / "removed-foods.csv").open() as stream:
                removed_rows = list(csv.DictReader(stream))
            self.assertEqual("expected_removal", removed_rows[0]["change_status"])

    def test_blocks_added_food_until_alignment_delta_is_processed(self) -> None:
        """Require incremental alignment when the candidate adds a food."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline_file = root / "baseline.ttl"
            candidate_file = root / "candidate.ttl"
            food_class = URIRef("http://orkg.org/orkg/class/C34019")
            contribution = URIRef("http://orkg.org/orkg/class/Contribution")
            baseline_food = URIRef("http://orkg.org/orkg/resource/R1")
            added_food = URIRef("http://orkg.org/orkg/resource/R2")
            for path, foods in (
                (baseline_file, (baseline_food,)),
                (candidate_file, (baseline_food, added_food)),
            ):
                graph = Graph()
                for food in foods:
                    graph.add((food, RDF.type, food_class))
                    graph.add((food, RDF.type, contribution))
                graph.serialize(path, format="turtle")

            summary = compare_snapshots(
                baseline_file,
                candidate_file,
                root / "output",
            )

            self.assertFalse(summary["ready_for_linked_release"])
            self.assertTrue(summary["requires_alignment_delta"])
            self.assertEqual(1, summary["added_foods"])
