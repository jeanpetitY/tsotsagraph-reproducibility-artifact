"""Tests for the geographic source-scope summary."""

from __future__ import annotations

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "summarize_source_scope.py"
SPEC = importlib.util.spec_from_file_location("summarize_source_scope", MODULE_PATH)
assert SPEC and SPEC.loader
scope = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scope)


class SourceScopeSummaryTest(unittest.TestCase):
    """Check contribution filtering, grouping, and link aggregation."""

    def test_summary_excludes_dataset_relations_and_preserves_link_unit(self) -> None:
        """Aggregate contribution links while excluding dataset-source rows."""
        with tempfile.TemporaryDirectory() as directory:
            input_file = Path(directory) / "sources.csv"
            with input_file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("source_iri", "label", "relation_iri", "food_links"),
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {
                            "source_iri": "urn:cameroon",
                            "label": "Foods consumed in Cameroon",
                            "relation_iri": "http://orkg.org/orkg/predicate/P31",
                            "food_links": "3",
                        },
                        {
                            "source_iri": "urn:tanzania",
                            "label": "Tanzania Food Composition Tables",
                            "relation_iri": "http://orkg.org/orkg/predicate/P31",
                            "food_links": "2",
                        },
                        {
                            "source_iri": "urn:dataset",
                            "label": "FAO West Africa",
                            "relation_iri": "http://orkg.org/orkg/predicate/P183197",
                            "food_links": "100",
                        },
                    ]
                )

            report = scope.summarize_source_scope(input_file)

        self.assertEqual(report["totals"], {"contribution_count": 2, "food_link_count": 5})
        self.assertEqual(report["groups"]["cameroon_scholarly"]["food_link_count"], 3)
        self.assertEqual(report["groups"]["tanzania_table"]["food_link_count"], 2)
        self.assertEqual(
            report["groups"]["cameroon_scholarly"]["sources"],
            [
                {
                    "source_iri": "urn:cameroon",
                    "label": "Foods consumed in Cameroon",
                    "food_link_count": 3,
                }
            ],
        )
        self.assertEqual(report["schema_version"], 2)
        self.assertEqual(report["unit"], "contribution_to_food_link")


if __name__ == "__main__":
    unittest.main()
