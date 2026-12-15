"""Tests for ambiguity-stratified alignment evaluation."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from alignment.context.ambiguity import (
    evaluate_ambiguity_effect,
    summarize_ambiguity_reports,
)


class AmbiguityEvaluationTest(unittest.TestCase):
    """Validate tie detection and paired contextual effects."""

    def test_exact_ties_are_evaluated_without_using_gold(self) -> None:
        """Separate tied candidates and count one contextual correction."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = root / "candidates.jsonl"
            baseline = root / "baseline.jsonl"
            method = root / "method.jsonl"
            gold = root / "gold.csv"
            split = root / "split.json"
            self._write_candidates(candidates)
            self._write_predictions(baseline, contextual=False)
            self._write_predictions(method, contextual=True)
            self._write_gold(gold)
            split.write_text(
                json.dumps({
                    "development": {"subjects": []},
                    "test": {"subjects": ["s1", "s2", "s3", "s4"]},
                }),
                encoding="utf-8",
            )

            report = evaluate_ambiguity_effect(
                candidate_file=candidates,
                baseline_file=baseline,
                method_file=method,
                gold_file=gold,
                split_file=split,
                output_dir=root / "output",
                bootstrap_samples=200,
                seed=42,
                task_name="synthetic",
            )

            ambiguous = report["strata"]["ambiguous"]
            non_ambiguous = report["strata"]["non_ambiguous"]
            self.assertEqual(2, ambiguous["subject_count"])
            self.assertEqual(0.5, ambiguous["baseline"]["accuracy"])
            self.assertEqual(1.0, ambiguous["method"]["accuracy"])
            self.assertEqual(1, ambiguous["transitions"]["correction"])
            self.assertEqual(0, ambiguous["transitions"]["regression"])
            self.assertEqual(2, non_ambiguous["subject_count"])
            self.assertEqual(0.5, report["interaction"]["accuracy_delta_difference"])
            self.assertFalse(report["ambiguity_definition"]["uses_gold"])
            self.assertTrue(
                (root / "output" / "ambiguity-decisions.csv").exists()
            )
            aggregate = summarize_ambiguity_reports(
                [root / "output" / "ambiguity-evaluation.json"],
                root / "aggregate",
            )
            self.assertEqual(1, aggregate["task_count"])
            self.assertEqual("synthetic", aggregate["rows"][0]["task"])
            self.assertTrue(
                (root / "aggregate" / "ambiguity-summary.md").exists()
            )

    @staticmethod
    def _write_candidates(path: Path) -> None:
        """Write two tied and two separated lexical candidate groups."""
        rows = []
        for subject, scores in {
            "s1": (100.0, 100.0),
            "s2": (95.0, 95.0),
            "s3": (100.0, 80.0),
            "s4": (90.0, 70.0),
        }.items():
            for index, score in enumerate(scores, start=1):
                rows.append({
                    "subject_iri": subject,
                    "subject_label": subject,
                    "target_iri": f"{subject}-t{index}",
                    "target_label": f"target {index}",
                    "score": score,
                })
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )

    @staticmethod
    def _write_predictions(path: Path, contextual: bool) -> None:
        """Write predictions where context corrects only the first tie."""
        rows = []
        for subject in ("s1", "s2", "s3", "s4"):
            selected = 2 if contextual and subject == "s1" else 1
            for index in (1, 2):
                rows.append({
                    "subject_iri": subject,
                    "subject_label": subject,
                    "target_iri": f"{subject}-t{index}",
                    "target_label": f"target {index}",
                    "context_rank": 1 if index == selected else 2,
                    "context_decision": (
                        "accepted" if index == selected else "not_selected"
                    ),
                })
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )

    @staticmethod
    def _write_gold(path: Path) -> None:
        """Write one accepted target for every synthetic source."""
        fields = ("subject_iri", "target_iri", "status")
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for subject in ("s1", "s2", "s3", "s4"):
                accepted = 2 if subject == "s1" else 1
                for index in (1, 2):
                    writer.writerow({
                        "subject_iri": subject,
                        "target_iri": f"{subject}-t{index}",
                        "status": "accepted" if index == accepted else "rejected",
                    })


if __name__ == "__main__":
    unittest.main()
