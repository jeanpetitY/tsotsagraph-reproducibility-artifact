import json
import tempfile
import unittest
from pathlib import Path

from rdflib import Graph, Literal, RDF, RDFS, URIRef

from fao_observations import (
    COMMON_NAME,
    COMPONENT_NAME,
    COMPONENT_VALUE,
    FAO_FOOD_CLASS,
    FOOD_COMPONENT,
    GEOGRAPHICAL_AREA,
    NUMERIC_VALUE,
    OBSERVATION_CLASS,
    OBSERVED_AREA,
    OBSERVED_COMPONENT,
    OBSERVED_FOOD,
    OBSERVED_VALUE,
    SOURCE_ROW_CODE,
    UNIT,
    add_fao_observation_layer,
)


class FaoObservationLayerTest(unittest.TestCase):
    """Verify that source-row measurement context remains explicit."""

    def test_preserves_row_value_area_pairs(self) -> None:
        """Keep distinct country-value pairs when source food labels collide."""
        graph = Graph()
        food = URIRef("http://orkg.org/orkg/resource/food")
        component = URIRef("http://orkg.org/orkg/resource/zinc")
        liberia = URIRef("http://orkg.org/orkg/resource/liberia")
        guinea = URIRef("http://orkg.org/orkg/resource/guinea")
        unit = URIRef("http://orkg.org/orkg/resource/mg")
        values = {
            "10.00": URIRef("https://tsotsa.org/resource/quantity-value/ten"),
            "6.00": URIRef("https://tsotsa.org/resource/quantity-value/six"),
        }
        graph.add((food, RDF.type, FAO_FOOD_CLASS))
        graph.add((food, RDFS.label, Literal("fortified_flour_fao")))
        graph.add((food, FOOD_COMPONENT, component))
        graph.add((food, GEOGRAPHICAL_AREA, liberia))
        graph.add((food, GEOGRAPHICAL_AREA, guinea))
        graph.add((liberia, COMMON_NAME, Literal("Liberia")))
        graph.add((guinea, COMMON_NAME, Literal("Guinea")))
        graph.add((component, COMPONENT_NAME, Literal("Zinc")))
        graph.add((unit, RDFS.label, Literal("mg")))
        for lexical, quantity in values.items():
            graph.add((component, COMPONENT_VALUE, quantity))
            graph.add((quantity, NUMERIC_VALUE, Literal(lexical)))
            graph.add((quantity, UNIT, unit))

        rows = [
            {
                "code": "01_001",
                "food_name": "Fortified flour",
                "geographical_area": "Liberia",
                "components": [
                    {"name": "Zinc", "value": "10.00", "unit": "mg"}
                ],
            },
            {
                "code": "01_002",
                "food_name": "Fortified flour",
                "geographical_area": "Guinea",
                "components": [
                    {"name": "Zinc", "value": "6.00", "unit": "mg"}
                ],
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            source_dir = Path(directory)
            (source_dir / "cereals.json").write_text(
                json.dumps(rows), encoding="utf-8"
            )
            stats = add_fao_observation_layer(graph, source_dir)

        observations = set(graph.subjects(RDF.type, OBSERVATION_CLASS))
        self.assertEqual(2, stats["source_rows"])
        self.assertEqual(2, stats["observations"])
        self.assertEqual(2, len(observations))
        pairings = {
            (
                str(next(graph.objects(observation, SOURCE_ROW_CODE))),
                next(graph.objects(observation, OBSERVED_AREA)),
                next(graph.objects(observation, OBSERVED_VALUE)),
            )
            for observation in observations
        }
        self.assertEqual(
            {
                ("01_001", liberia, values["10.00"]),
                ("01_002", guinea, values["6.00"]),
            },
            pairings,
        )
        for observation in observations:
            self.assertIn((observation, OBSERVED_FOOD, food), graph)
            self.assertIn((observation, OBSERVED_COMPONENT, component), graph)


if __name__ == "__main__":
    unittest.main()
