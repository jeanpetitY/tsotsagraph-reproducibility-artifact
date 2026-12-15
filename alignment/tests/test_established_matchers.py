"""Tests for established-matcher proxy preparation."""

import csv
import hashlib
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from rdflib import Graph, OWL, RDF

from alignment.services.established_matchers import prepare_established_matcher_proxy


class EstablishedMatcherProxyTest(unittest.TestCase):
    """Validate reversible and leakage-safe matcher proxy artifacts."""

    def test_prepare_proxy_preserves_entities_and_accepted_gold_only(self) -> None:
        """Create class proxies while keeping rejected decisions out of reference."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph_file = root / "graph.ttl"
            terms_file = root / "terms.jsonl"
            gold_file = root / "gold.csv"
            split_file = root / "split.json"
            graph_file.write_text(
                """@prefix r: <http://orkg.org/orkg/resource/> .
@prefix c: <http://orkg.org/orkg/class/> .
@prefix p: <http://orkg.org/orkg/predicate/> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
r:component rdf:type c:C34009 ; rdfs:label "Vitamin C" .
r:observation p:P62093 r:component .
""",
                encoding="utf-8",
            )
            terms_file.write_text(
                "".join(
                    json.dumps(row) + "\n"
                    for row in (
                        {
                            "iri": "http://example.org/T1",
                            "label": "Ascorbic acid",
                            "aliases": ["Vitamin C"],
                            "source": "ncit",
                            "kind": "biomedical_concept",
                        },
                        {
                            "iri": "http://example.org/T2",
                            "label": "Other concept",
                            "aliases": [],
                            "source": "ncit",
                            "kind": "biomedical_concept",
                        },
                    )
                ),
                encoding="utf-8",
            )
            with gold_file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("subject_iri", "target_iri", "status"),
                    lineterminator="\n",
                )
                writer.writeheader()
                writer.writerow({
                    "subject_iri": "http://orkg.org/orkg/resource/component",
                    "target_iri": "http://example.org/T1",
                    "status": "accepted",
                })
                writer.writerow({
                    "subject_iri": "http://orkg.org/orkg/resource/component",
                    "target_iri": "http://example.org/T2",
                    "status": "rejected",
                })
            split_file.write_text(
                json.dumps({
                    "development": {"subjects": []},
                    "test": {
                        "subjects": ["http://orkg.org/orkg/resource/component"]
                    },
                }),
                encoding="utf-8",
            )

            report = prepare_established_matcher_proxy(
                graph_file=graph_file,
                graph_format="ttl",
                target_terms_file=terms_file,
                target_kind="biomedical_concept",
                gold_file=gold_file,
                split_file=split_file,
                output_dir=root / "output",
            )

            self.assertEqual(1, report["source_count"])
            self.assertEqual(2, report["target_count"])
            self.assertEqual(1, report["accepted_reference_count"])
            reference = (root / "output" / "reference.tsv").read_text()
            self.assertIn("T1", reference)
            self.assertNotIn("T2", reference)
            alignment_root = ET.parse(root / "output" / "reference.rdf").getroot()
            cells = alignment_root.findall(
                ".//{http://knowledgeweb.semanticweb.org/heterogeneity/alignment#}Cell"
            )
            self.assertEqual(1, len(cells))
            source_graph = Graph().parse(root / "output" / "source-proxy.owl")
            self.assertEqual(1, len(set(source_graph.subjects(RDF.type, OWL.Class))))
            with (root / "output" / "entity-map.csv").open(
                encoding="utf-8"
            ) as stream:
                entity_map = list(csv.DictReader(stream))
            self.assertEqual(3, len(entity_map))
            self.assertIn("individual-to-external-class", report["task_semantics"])
            prepare_established_matcher_proxy(
                graph_file=graph_file,
                graph_format="ttl",
                target_terms_file=terms_file,
                target_kind="biomedical_concept",
                gold_file=gold_file,
                split_file=split_file,
                output_dir=root / "second-output",
            )
            for name in ("source-proxy.owl", "target-proxy.owl", "reference.rdf"):
                first = hashlib.sha256((root / "output" / name).read_bytes()).digest()
                second = hashlib.sha256(
                    (root / "second-output" / name).read_bytes()
                ).digest()
                self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
