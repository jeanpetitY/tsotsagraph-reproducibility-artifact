"""Tests for complete-snapshot food candidate generation."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from rdflib import Graph, RDF, URIRef

from alignment.services.end_to_end import (
    FAO_WEST_AFRICA_CLASS,
    build_blind_review_files,
    build_fao_food_sample,
    build_split_source_sample,
    evaluate_candidate_recall,
    merge_candidate_rankings,
    retrieve_lexical_candidates,
)
from alignment.utils.terms import Term


class EndToEndAlignmentTest(unittest.TestCase):
    """Exercise deterministic sampling, retrieval, recall, and review export."""

    def test_sampling_preserves_controls_and_is_reproducible(self) -> None:
        """Keep accepted FAO foods as controls and sample only unlinked foods."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph_file = root / "graph.ttl"
            graph = Graph()
            terms = []
            for index in range(8):
                iri = f"http://example.org/food/{index}"
                graph.add((URIRef(iri), RDF.type, FAO_WEST_AFRICA_CLASS))
                graph.add(
                    (
                        URIRef(iri),
                        RDF.type,
                        URIRef("http://orkg.org/orkg/class/C77009"),
                    )
                )
                terms.append(
                    Term(
                        iri=iri,
                        label=f"Food {index} raw",
                        source="tsotsa",
                        kind="food",
                        aliases=(f"Alias {index}",) if index % 2 else (),
                    )
                )
            graph.serialize(graph_file, format="turtle")
            foodon_gold = root / "foodon.csv"
            foodkg_gold = root / "foodkg.csv"
            self._write_gold(foodon_gold, [(terms[0].iri, "target:0", "accepted")])
            self._write_gold(foodkg_gold, [(terms[1].iri, "target:1", "accepted")])
            output = root / "sample.jsonl"
            manifest = root / "manifest.json"

            report = build_fao_food_sample(
                terms,
                graph_file,
                "turtle",
                (foodon_gold, foodkg_gold),
                output,
                manifest,
                sample_size=3,
                seed=42,
            )

            rows = [json.loads(line) for line in output.read_text().splitlines()]
            controls = {row["subject_iri"] for row in rows if row["cohort"] == "known_positive"}
            sampled = {row["subject_iri"] for row in rows if row["cohort"] == "unlinked_sample"}
            self.assertEqual({terms[0].iri, terms[1].iri}, controls)
            self.assertEqual(3, len(sampled))
            self.assertFalse(controls & sampled)
            self.assertEqual(8, report["fao_population_count"])
            first_content = output.read_bytes()
            build_fao_food_sample(
                terms,
                graph_file,
                "turtle",
                (foodon_gold, foodkg_gold),
                output,
                manifest,
                sample_size=3,
                seed=42,
            )
            self.assertEqual(first_content, output.read_bytes())

    def test_lexical_retrieval_and_recall_have_no_score_cutoff(self) -> None:
        """Recover a known target even when similarity is below the old cutoff."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            source.write_text(
                json.dumps(
                    {
                        "subject_iri": "source:1",
                        "subject_label": "cassava leaf prepared",
                        "subject_kind": "food",
                        "aliases": [],
                        "cohort": "known_positive",
                        "stratum": "food|other|medium|no_aliases",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            targets = [
                Term("target:wrong", "prepared potato", "foodon", "class"),
                Term("target:gold", "cassava leaf", "foodon", "class"),
            ]
            candidates = root / "candidates.jsonl"
            retrieve_lexical_candidates(
                source,
                targets,
                candidates,
                "foodon",
                limit=2,
            )
            gold = root / "gold.csv"
            self._write_gold(gold, [("source:1", "target:gold", "accepted")])
            report = evaluate_candidate_recall(
                (candidates,),
                gold,
                root / "recall.json",
                ranks=(1, 2),
            )
            method = report["methods"][candidates.stem]
            self.assertEqual(1.0, method["recall_at_2"])

    def test_split_source_sample_freezes_only_requested_partition(self) -> None:
        """Materialize the exact test sources for full-vocabulary retrieval."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split = root / "split.json"
            split.write_text(
                json.dumps(
                    {
                        "development": {"subjects": ["source:1"]},
                        "test": {"subjects": ["source:2", "source:3"]},
                    }
                ),
                encoding="utf-8",
            )
            terms = [
                Term("source:1", "Energy", "tsotsa", "component"),
                Term("source:2", "Vitamin A", "tsotsa", "component", ("Retinol",)),
                Term("source:3", "Water", "tsotsa", "component"),
            ]
            output = root / "test-sources.jsonl"

            report = build_split_source_sample(
                terms,
                split,
                output,
                partition="test",
            )

            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(2, report["subject_count"])
            self.assertEqual(
                ["source:2", "source:3"],
                [row["subject_iri"] for row in rows],
            )
            self.assertEqual(["Retinol"], rows[0]["aliases"])
            self.assertEqual("split_test", rows[0]["cohort"])

    def test_review_sheet_hides_generator_scores_and_ranks(self) -> None:
        """Expose candidate semantics but withhold retrieval-method evidence."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lexical = root / "lexical.jsonl"
            dense = root / "dense.jsonl"
            base = {
                "subject_iri": "source:1",
                "subject_label": "Eru",
                "cohort": "unlinked_sample",
                "target_iri": "target:1",
                "target_label": "Eru soup",
                "target_kind": "recipe",
                "suggested_relation": "skos:closeMatch",
            }
            lexical.write_text(json.dumps({**base, "generator": "lexical", "rank": 1, "score": 90}) + "\n")
            dense.write_text(json.dumps({**base, "generator": "dense", "rank": 2, "score": 0.8}) + "\n")

            summary = build_blind_review_files(
                (lexical, dense),
                root / "review",
                "foodkg",
            )

            review_file = Path(summary["review_files"][0]["path"])
            with review_file.open(encoding="utf-8", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertNotIn("generator", row)
            self.assertNotIn("rank", row)
            self.assertNotIn("score", row)
            self.assertEqual("", row["annotator_status"])
            self.assertEqual("", row["annotator_relation"])
            self.assertEqual("source:1", row["subject_iri"])
            self.assertEqual("target:1", row["target_iri"])
            self.assertEqual("Eru soup", row["target_label"])
            self.assertEqual("food", row["subject_kind"])

    def test_candidate_fusion_retains_both_generators(self) -> None:
        """Fuse rankings on a common scale and preserve retrieval evidence."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lexical = root / "lexical.jsonl"
            dense = root / "dense.jsonl"
            base = {
                "subject_iri": "source:1",
                "subject_label": "Vitamin A",
                "subject_kind": "component",
                "cohort": "split_test",
                "target_label": "Vitamin A",
                "target_kind": "biomedical_concept",
                "suggested_relation": "rdf:type",
                "match_relation": "rdf:type",
            }
            lexical.write_text(
                json.dumps({**base, "target_iri": "target:a", "rank": 1, "score": 100, "generator": "lexical"}) + "\n"
                + json.dumps({**base, "target_iri": "target:b", "rank": 2, "score": 90, "generator": "lexical"}) + "\n",
                encoding="utf-8",
            )
            dense.write_text(
                json.dumps({**base, "target_iri": "target:b", "rank": 1, "score": 0.9, "generator": "dense"}) + "\n"
                + json.dumps({**base, "target_iri": "target:c", "rank": 2, "score": 0.8, "generator": "dense"}) + "\n",
                encoding="utf-8",
            )
            output = root / "union.jsonl"

            report = merge_candidate_rankings((lexical, dense), output, limit=3)

            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(3, report["candidate_count"])
            self.assertEqual("target:b", rows[0]["target_iri"])
            self.assertEqual({"lexical", "dense"}, set(rows[0]["retrieval"]))
            self.assertEqual("reciprocal_rank_fusion", rows[0]["generator"])

    def test_review_sheet_migrates_source_decisions_and_external_target(self) -> None:
        """Preserve source-level decisions when converting to pair rows."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate_file = root / "lexical.jsonl"
            candidates = [
                {
                    "subject_iri": "source:1",
                    "subject_label": "Eru",
                    "cohort": "unlinked_sample",
                    "target_iri": f"target:{index}",
                    "target_label": f"Candidate {index}",
                    "target_kind": "recipe",
                    "suggested_relation": "skos:closeMatch",
                    "generator": "lexical",
                    "rank": index,
                    "score": 100 - index,
                }
                for index in (1, 2)
            ]
            candidate_file.write_text(
                "".join(json.dumps(row) + "\n" for row in candidates),
                encoding="utf-8",
            )
            output_dir = root / "review"
            build_blind_review_files(
                (candidate_file,),
                output_dir,
                "foodkg",
            )
            review_file = output_dir / "foodkg_blind_review_annotator_a.csv"
            with review_file.open(encoding="utf-8", newline="") as stream:
                pair_rows = list(csv.DictReader(stream))
            candidate_ids = " || ".join(row["item_id"] for row in pair_rows)
            with review_file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=(
                        "subject_iri",
                        "subject_label",
                        "candidate_count",
                        "candidate_ids",
                        "candidate_labels",
                        "candidate_iris",
                        "subject_outcome",
                        "selected_candidate_ids",
                        "final_relation",
                        "external_target_iri",
                        "external_target_label",
                        "annotator_note",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "subject_iri": "source:1",
                        "subject_label": "Eru",
                        "candidate_count": 2,
                        "candidate_ids": candidate_ids,
                        "candidate_labels": "Candidate 1 || Candidate 2",
                        "candidate_iris": "target:1 || target:2",
                        "subject_outcome": "missing_candidate",
                        "selected_candidate_ids": "",
                        "final_relation": "skos:closeMatch",
                        "external_target_iri": "target:external",
                        "external_target_label": "Eru soup",
                        "annotator_note": "Verified outside the union.",
                    }
                )

            summary = build_blind_review_files(
                (candidate_file,),
                output_dir,
                "foodkg",
            )

            with review_file.open(encoding="utf-8", newline="") as stream:
                migrated = list(csv.DictReader(stream))
            self.assertEqual(3, summary["review_files"][0]["row_count"])
            self.assertEqual(3, len(migrated))
            self.assertEqual(
                ["rejected", "rejected", "accepted"],
                [row["annotator_status"] for row in migrated],
            )
            self.assertEqual("target:external", migrated[-1]["target_iri"])
            self.assertEqual("FoodKG foods end-to-end", migrated[-1]["task"])

            with review_file.open(encoding="utf-8", newline="") as stream:
                rewritten = list(csv.DictReader(stream))
            rewritten[-1]["item_id"] = ""
            with review_file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rewritten[0].keys())
                writer.writeheader()
                writer.writerows(rewritten)

            build_blind_review_files((candidate_file,), output_dir, "foodkg")
            with review_file.open(encoding="utf-8", newline="") as stream:
                normalized = list(csv.DictReader(stream))
            expected_id = hashlib.sha256(
                b"source:1\0target:external"
            ).hexdigest()[:16]
            self.assertEqual(expected_id, normalized[-1]["item_id"])

    @staticmethod
    def _write_gold(path: Path, rows: list[tuple[str, str, str]]) -> None:
        """Write the minimal reviewed CSV needed by study helpers."""
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=("subject_iri", "target_iri", "status"),
            )
            writer.writeheader()
            for subject, target, status in rows:
                writer.writerow(
                    {"subject_iri": subject, "target_iri": target, "status": status}
                )


if __name__ == "__main__":
    unittest.main()
