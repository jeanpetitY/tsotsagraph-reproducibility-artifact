"""Tests for independent end-to-end annotation evaluation."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from alignment.services.end_to_end_evaluation import (
    _final_metrics,
    evaluate_end_to_end_annotations,
)


class EndToEndEvaluationTest(unittest.TestCase):
    """Validate agreement, adjudication, and retrieval metrics together."""

    def test_evaluation_derives_missing_candidate_and_final_recall(self) -> None:
        """Count an adjudicated external target as a generator miss."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            union_file = root / "union.jsonl"
            union_rows = [
                self._candidate("source:1", "Eru", "target:1", "Eru class"),
                self._candidate("source:2", "Keleng", "target:2", "Leaf food"),
            ]
            union_file.write_text(
                "".join(json.dumps(row) + "\n" for row in union_rows),
                encoding="utf-8",
            )
            annotator_a = root / "a.csv"
            annotator_b = root / "b.csv"
            self._write_review(
                annotator_a,
                union_rows,
                {"source:1": ("target:1", "rdf:type")},
            )
            self._write_review(
                annotator_b,
                union_rows,
                {
                    "source:1": ("target:1", "rdf:type"),
                    "source:2": ("target:external", "rdf:type"),
                },
                external=("source:2", "Keleng", "target:external", "Keleng class"),
            )

            preliminary = evaluate_end_to_end_annotations(
                union_file,
                annotator_a,
                annotator_b,
                root / "preliminary",
                "foodon",
                bootstrap_samples=200,
            )
            self.assertEqual(1, preliminary["disagreement_count"])
            with (root / "preliminary" / "disagreements.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                disagreements = list(csv.DictReader(stream))
            disagreements[0]["adjudicated_target"] = "target:external"
            disagreements[0]["adjudicated_relation"] = "rdf:type"
            disagreements[0]["adjudication_note"] = "Verified in snapshot."
            adjudication = root / "adjudication.csv"
            with adjudication.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=disagreements[0].keys(),
                    lineterminator="\n",
                )
                writer.writeheader()
                writer.writerows(disagreements)

            evaluate_end_to_end_annotations(
                union_file,
                annotator_a,
                annotator_b,
                root / "final",
                "foodon",
                adjudication,
                bootstrap_samples=200,
            )
            report = json.loads((root / "final" / "evaluation.json").read_text())
            final = report["final"]
            self.assertEqual(2, final["accepted_link_count"])
            self.assertEqual(1, final["missing_candidate_count"])
            self.assertEqual(0.5, final["candidate_union_coverage"])
            self.assertEqual(0.5, final["methods"]["lexical"]["recall_at_10"])
            self.assertEqual(0.5, final["methods"]["dense"]["recall_at_10"])
            self.assertIn("accepted_link_yield", final["confidence_intervals_95"])
            self.assertIn(
                "exact_target_agreement",
                report["agreement"]["confidence_intervals_95"],
            )

    def test_foodkg_associative_links_do_not_inflate_primary_yield(self) -> None:
        """Retain associative decisions while excluding them from primary recall."""
        union_row = self._candidate(
            "source:1",
            "Eru",
            "target:1",
            "Leaf recipe",
        )
        final = {
            "source:1": {
                "target": "target:1",
                "relation": "skos:relatedMatch",
                "outcome": "accepted_candidate",
            }
        }

        report = _final_metrics(
            final,
            {("source:1", "target:1"): union_row},
            "foodkg",
            bootstrap_samples=50,
            seed=42,
        )

        self.assertEqual(1, report["accepted_link_count"])
        self.assertEqual(0, report["primary_alignment_link_count"])
        self.assertEqual(1, report["associative_link_count"])
        self.assertEqual(1.0, report["accepted_link_yield"])
        self.assertEqual(0.0, report["primary_alignment_yield"])

    @staticmethod
    def _candidate(
        source: str,
        source_label: str,
        target: str,
        target_label: str,
    ) -> dict[str, object]:
        """Create one synthetic union candidate retrieved by both methods."""
        return {
            "candidate_id": f"item-{source[-1]}",
            "subject_iri": source,
            "subject_label": source_label,
            "target_iri": target,
            "target_label": target_label,
            "target_kind": "class",
            "suggested_relation": "rdf:type",
            "retrieval": {
                "lexical": {"rank": 1, "score": 100.0},
                "dense": {"rank": 2, "score": 0.8},
            },
        }

    @staticmethod
    def _write_review(
        path: Path,
        union_rows: list[dict[str, object]],
        accepted: dict[str, tuple[str, str]],
        external: tuple[str, str, str, str] | None = None,
    ) -> None:
        """Write a complete synthetic pair-level annotation sheet."""
        fields = (
            "item_id", "task", "subject_iri", "subject_label", "subject_kind",
            "target_iri", "target_label", "annotator_status",
            "annotator_relation", "annotator_note",
        )
        rows = []
        for item in union_rows:
            decision = accepted.get(str(item["subject_iri"]))
            is_accepted = decision is not None and decision[0] == item["target_iri"]
            rows.append({
                "item_id": item["candidate_id"],
                "task": "FoodOn foods end-to-end",
                "subject_iri": item["subject_iri"],
                "subject_label": item["subject_label"],
                "subject_kind": "food",
                "target_iri": item["target_iri"],
                "target_label": item["target_label"],
                "annotator_status": "accepted" if is_accepted else "rejected",
                "annotator_relation": decision[1] if is_accepted else "",
                "annotator_note": "",
            })
        if external is not None:
            source, source_label, target, target_label = external
            rows.append({
                "item_id": "external-item",
                "task": "FoodOn foods end-to-end",
                "subject_iri": source,
                "subject_label": source_label,
                "subject_kind": "food",
                "target_iri": target,
                "target_label": target_label,
                "annotator_status": "accepted",
                "annotator_relation": accepted[source][1],
                "annotator_note": "Verified in snapshot.",
            })
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
