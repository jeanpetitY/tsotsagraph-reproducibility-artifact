"""Tests for incremental method-blind matcher output audits."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from alignment.services.matcher_audit import (
    build_matcher_audit_gold,
    evaluate_matcher_output_audit,
    freeze_matcher_output_review,
    prepare_matcher_output_audit,
    rescore_matcher_output_audit,
)


class MatcherAuditTest(unittest.TestCase):
    """Verify that existing decisions are reused and methods stay hidden."""

    def test_prepare_exports_only_novel_pairs(self) -> None:
        """Exclude judged pairs and preserve the established review schema."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sources.jsonl"
            source.write_text(
                json.dumps(
                    {
                        "subject_iri": "source:1",
                        "subject_label": "Vitamin A",
                        "subject_kind": "component",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            terms = root / "terms.jsonl"
            terms.write_text(
                json.dumps({"iri": "target:known", "label": "Retinol", "source": "ncit", "kind": "biomedical_concept", "aliases": []}) + "\n"
                + json.dumps({"iri": "target:novel", "label": "Vitamin A", "source": "ncit", "kind": "biomedical_concept", "aliases": ["Retinol nutrient"]}) + "\n",
                encoding="utf-8",
            )
            gold = root / "gold.csv"
            with gold.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("subject_iri", "target_iri", "status"))
                writer.writeheader()
                writer.writerow({"subject_iri": "source:1", "target_iri": "target:known", "status": "rejected"})
            predictions = root / "predictions.jsonl"
            predictions.write_text(
                json.dumps({"source_iri": "source:1", "target_iri": "target:known", "rank": 1, "decision": "accepted"}) + "\n"
                + json.dumps({"source_iri": "source:1", "target_iri": "target:novel", "rank": 1, "decision": "accepted"}) + "\n",
                encoding="utf-8",
            )

            report = prepare_matcher_output_audit(
                source,
                terms,
                gold,
                {"matcher": predictions},
                root / "audit",
            )

            self.assertEqual(1, report["known_system_pair_count"])
            self.assertEqual(1, report["novel_pair_count"])
            review = root / "audit" / "novel-output-review-annotator-a.csv"
            with review.open(encoding="utf-8", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual("target:novel", row["target_iri"])
            self.assertNotIn("systems", row)
            self.assertEqual("", row["annotator_status"])

    def test_freeze_and_evaluate_completed_pair_reviews(self) -> None:
        """Freeze complete reviews and report pair-level disagreements."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sources.jsonl"
            source.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "subject_iri": f"source:{index}",
                            "subject_label": label,
                            "subject_kind": "component",
                        }
                    )
                    for index, label in ((1, "Iron"), (2, "Zinc"))
                )
                + "\n",
                encoding="utf-8",
            )
            terms = root / "terms.jsonl"
            terms.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "iri": f"target:{index}",
                            "label": label,
                            "source": "ncit",
                            "kind": "biomedical_concept",
                            "aliases": [],
                        }
                    )
                    for index, label in ((1, "Iron"), (2, "Zinc"))
                )
                + "\n",
                encoding="utf-8",
            )
            gold = root / "gold.csv"
            gold.write_text(
                "subject_iri,subject_label,subject_kind,target_iri,target_label,"
                "score,suggested_relation,status,final_relation,match_method,"
                "reviewer_note\n",
                encoding="utf-8",
            )
            predictions = root / "predictions.jsonl"
            predictions.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "source_iri": f"source:{index}",
                            "target_iri": f"target:{index}",
                            "rank": 1,
                        }
                    )
                    for index in (1, 2)
                )
                + "\n",
                encoding="utf-8",
            )
            audit = root / "audit"
            prepare_matcher_output_audit(
                source,
                terms,
                gold,
                {"matcher": predictions},
                audit,
            )
            review_a = audit / "novel-output-review-annotator-a.csv"
            review_b = audit / "novel-output-review-annotator-b.csv"
            self._complete_review(review_a, {"source:1": "accepted", "source:2": "rejected"})
            self._complete_review(review_b, {"source:1": "accepted", "source:2": "accepted"})

            frozen = freeze_matcher_output_review(
                audit / "manifest.json",
                review_a,
                "A",
                audit / "freeze-a.json",
            )
            report = evaluate_matcher_output_audit(
                audit / "manifest.json",
                review_a,
                review_b,
                audit / "evaluation",
                bootstrap_samples=20,
                seed=42,
            )

            self.assertEqual(2, frozen["pair_count"])
            self.assertEqual(1, frozen["decision_counts"]["accepted"])
            self.assertEqual(1, report["disagreement_count"])
            self.assertEqual(0.5, report["agreement"]["observed_agreement"])
            self.assertEqual(0.0, report["agreement"]["cohen_kappa"])

            disagreements = audit / "evaluation" / "disagreements.csv"
            with disagreements.open("r", encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                disagreement_fields = reader.fieldnames
                disagreement_rows = list(reader)
            disagreement_rows[0]["adjudicated_status"] = "rejected"
            disagreement_rows[0]["adjudicated_relation"] = ""
            disagreement_rows[0]["adjudication_note"] = "The target is not valid."
            with disagreements.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=disagreement_fields)
                writer.writeheader()
                writer.writerows(disagreement_rows)

            extended_gold = audit / "extended-gold.csv"
            extended = build_matcher_audit_gold(
                audit / "manifest.json",
                gold,
                review_a,
                review_b,
                disagreements,
                extended_gold,
            )
            rescored = rescore_matcher_output_audit(
                audit / "manifest.json",
                extended_gold,
                audit / "rescored",
                proposed_system="matcher",
            )

            self.assertEqual(2, extended["audited_pair_count"])
            self.assertEqual(1, extended["adjudicated_pair_count"])
            self.assertEqual(1, rescored["system_count"])

    @staticmethod
    def _complete_review(path: Path, decisions: dict[str, str]) -> None:
        """Fill a generated blind review with deterministic test decisions."""
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        for row in rows:
            status = decisions[row["subject_iri"]]
            row["annotator_status"] = status
            row["annotator_relation"] = "rdf:type" if status == "accepted" else ""
            row["annotator_note"] = "Independent test decision."
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
