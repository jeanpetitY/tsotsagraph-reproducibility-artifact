import tempfile
import unittest
from pathlib import Path

from alignment.kg.tsotsa import _component_label, extract_tsotsa_terms


class TsotsaComponentLabelTest(unittest.TestCase):
    """Protect component identity labels extracted from the ORKG snapshot."""

    def test_semantic_underscores_are_preserved(self) -> None:
        """Keep nutrient qualifiers that are separated by underscores."""
        labels = (
            "Vitamin_A",
            "Vitamin_E",
            "Vitamin_B12",
            "Pantothenic_Acid",
            "Phytic_Acid",
            "Animal_Protein",
            "Monounsaturated_fats",
        )

        for label in labels:
            with self.subTest(label=label):
                self.assertEqual(label, _component_label(label))

    def test_generated_food_record_prefix_is_removed(self) -> None:
        """Remove the observed ``food01_`` prefix from composite labels."""
        self.assertEqual(
            "Vit A-RAE",
            _component_label("Bayad, raw01_Vit A-RAE"),
        )

    def test_legacy_terminal_marker_is_removed(self) -> None:
        """Continue removing the terminal ``01`` marker from generated labels."""
        self.assertEqual("Vitamin C", _component_label("Vitamin C01"))

    def test_extraction_keeps_the_orkg_component_label(self) -> None:
        """Preserve a semantic underscore through complete RDF extraction."""
        with tempfile.TemporaryDirectory() as directory:
            graph_file = Path(directory) / "graph.ttl"
            graph_file.write_text(
                """
@prefix orkgc: <http://orkg.org/orkg/class/> .
@prefix orkgp: <http://orkg.org/orkg/predicate/> .
@prefix orkgr: <http://orkg.org/orkg/resource/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

orkgr:observation orkgp:P62093 orkgr:R715451 .
orkgr:R715451 a orkgc:C34009 ;
    rdfs:label "Vitamin_E" .
""".lstrip(),
                encoding="utf-8",
            )

            terms = extract_tsotsa_terms(graph_file, "ttl")

        self.assertEqual(1, len(terms))
        self.assertEqual("Vitamin_E", terms[0].label)
        self.assertEqual("component", terms[0].kind)


if __name__ == "__main__":
    unittest.main()
