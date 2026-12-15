import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rdflib import BNode, Graph, Literal, OWL, RDF, RDFS, URIRef, XSD

from retrieve import (
    GENERATED_OWL_DECLARATION_TYPES,
    ORKG_COMMON_NAME_IRI,
    ORKG_FOOD_COMPONENT_IRI,
    ORKG_FOOD_COMPONENT_RELATION_IRI,
    ORKG_FOOD_COMPONENT_VALUE_IRI,
    ORKG_FOOD_INGREDIENT_IRI,
    ORKG_FOOD_IRI,
    ORKG_FAO_WEST_AFRICA_DATASET_IRI,
    ORKG_FAO_WEST_AFRICA_IRI,
    ORKG_NUMERIC_VALUE_IRI,
    ORKG_PREDICATE_PREFIX,
    ORKG_QUANTITY_VALUE_IRI,
    ORKG_UNIT_IRI,
    ORKG_UNIT_PREDICATE_IRI,
    ORKG_USDA_IRI,
    PROV_WAS_DERIVED_FROM_IRI,
    RetrieveService,
    TEMPLATE_CONSTRAINTS,
    TSOTSA_VALUE_STATUS_IRI,
    XSD_ANY_URI_IRI,
)
from release import remove_generated_release_layers, serialize_snapshot


class GraphNormalizationTest(unittest.TestCase):
    """Verify deterministic enriched-layer normalization and provenance."""

    def test_normalizes_template_values_and_preserves_source_lexemes(self) -> None:
        """Create typed name and quantity resources from source literals."""
        graph = Graph()
        food = URIRef("http://orkg.org/orkg/resource/R1")
        component = URIRef("http://orkg.org/orkg/resource/R2")
        source = URIRef("http://orkg.org/orkg/resource/R3")
        unit = URIRef("http://orkg.org/orkg/resource/R4")
        source_relation = URIRef(f"{ORKG_PREDICATE_PREFIX}P31")
        value = Literal("92.18 g", datatype=XSD.string)
        name = Literal("cassava", datatype=XSD.string)

        graph.add((ORKG_FOOD_INGREDIENT_IRI, RDFS.subClassOf, ORKG_FOOD_IRI))
        graph.add((food, RDF.type, ORKG_FOOD_INGREDIENT_IRI))
        graph.add((food, ORKG_COMMON_NAME_IRI, name))
        graph.add((food, ORKG_FOOD_COMPONENT_RELATION_IRI, component))
        graph.add((component, RDF.type, ORKG_FOOD_COMPONENT_IRI))
        graph.add((component, ORKG_FOOD_COMPONENT_VALUE_IRI, value))
        graph.add((unit, RDF.type, ORKG_UNIT_IRI))
        graph.add((unit, RDFS.label, Literal("g")))
        graph.add((source, source_relation, food))

        counters = RetrieveService.normalize_template_values(graph)

        self.assertEqual(1, counters["replaced_literal_names"])
        self.assertEqual(1, counters["normalized_quantity_literals"])
        self.assertEqual(1, counters["parsed_quantity_literals"])
        self.assertNotIn((food, ORKG_COMMON_NAME_IRI, name), graph)
        self.assertNotIn((component, ORKG_FOOD_COMPONENT_VALUE_IRI, value), graph)

        name_resource = graph.value(food, ORKG_COMMON_NAME_IRI)
        quantity = graph.value(component, ORKG_FOOD_COMPONENT_VALUE_IRI)
        self.assertIn((name_resource, RDF.type, ORKG_FOOD_IRI), graph)
        self.assertIn((name_resource, RDF.value, name), graph)
        self.assertIn((quantity, RDF.type, ORKG_QUANTITY_VALUE_IRI), graph)
        self.assertIn((quantity, RDF.value, value), graph)
        self.assertEqual(
            Literal("92.18", datatype=XSD.decimal),
            graph.value(quantity, ORKG_NUMERIC_VALUE_IRI),
        )
        self.assertIn((quantity, ORKG_UNIT_PREDICATE_IRI, unit), graph)
        provenance = URIRef(PROV_WAS_DERIVED_FROM_IRI)
        self.assertIn((food, provenance, source), graph)
        self.assertIn((component, provenance, source), graph)

        normalized_size = len(graph)
        normalized_name = graph.value(food, ORKG_COMMON_NAME_IRI)
        normalized_quantity = graph.value(component, ORKG_FOOD_COMPONENT_VALUE_IRI)
        RetrieveService.normalize_template_values(graph)
        self.assertEqual(normalized_size, len(graph))
        self.assertEqual(normalized_name, graph.value(food, ORKG_COMMON_NAME_IRI))
        self.assertEqual(
            normalized_quantity,
            graph.value(component, ORKG_FOOD_COMPONENT_VALUE_IRI),
        )

    def test_food_image_shape_uses_any_uri_datatype(self) -> None:
        """Represent ORKG URI fields as xsd:anyURI literals in SHACL."""
        image = next(
            item for item in TEMPLATE_CONSTRAINTS
            if item["property_shape"] == "FoodShape/foodImage"
        )
        self.assertEqual("datatype", image["value_kind"])
        self.assertEqual(URIRef(XSD_ANY_URI_IRI), image["value"])

    def test_records_specific_usda_image_dataset_provenance(self) -> None:
        """Distinguish Food-101 from the ORKG USDA collection resource."""
        graph = Graph()
        food = URIRef("http://orkg.org/orkg/resource/R10")
        graph.add((food, RDF.type, ORKG_USDA_IRI))
        graph.add((food, RDFS.label, Literal("apple_pie_food101")))

        counters = RetrieveService.add_entity_provenance(graph)

        dataset = URIRef("https://tsotsa.org/source/dataset/food101")
        provenance = URIRef(PROV_WAS_DERIVED_FROM_IRI)
        self.assertIn((food, provenance, dataset), graph)
        self.assertEqual(1, counters["image_dataset_foods"]["food101"])
        self.assertEqual(0, counters["unclassified_image_dataset_foods"])

    def test_materializes_fao_dataset_provenance_from_membership(self) -> None:
        """Interpret FAO West Africa typing as FCT 2019 dataset membership."""
        graph = Graph()
        food = URIRef("http://orkg.org/orkg/resource/R30")
        graph.add((food, RDF.type, ORKG_FAO_WEST_AFRICA_IRI))

        counters = RetrieveService.add_entity_provenance(graph)

        provenance = URIRef(PROV_WAS_DERIVED_FROM_IRI)
        self.assertIn(
            (food, provenance, ORKG_FAO_WEST_AFRICA_DATASET_IRI),
            graph,
        )
        self.assertEqual(1, counters["fao_west_africa_foods"])

    def test_preserves_estimated_and_trace_quantity_semantics(self) -> None:
        """Parse estimates while keeping traces distinct from numeric zero."""
        graph = Graph()
        estimate_component = URIRef("http://orkg.org/orkg/resource/R20")
        trace_component = URIRef("http://orkg.org/orkg/resource/R21")
        graph.add(
            (
                estimate_component,
                ORKG_FOOD_COMPONENT_VALUE_IRI,
                Literal("[0.2] g"),
            )
        )
        graph.add(
            (trace_component, ORKG_FOOD_COMPONENT_VALUE_IRI, Literal("[tr] mcg"))
        )

        counters = RetrieveService.normalize_quantity_values(graph)

        estimate = graph.value(estimate_component, ORKG_FOOD_COMPONENT_VALUE_IRI)
        trace = graph.value(trace_component, ORKG_FOOD_COMPONENT_VALUE_IRI)
        self.assertEqual(Literal("estimated"), graph.value(estimate, TSOTSA_VALUE_STATUS_IRI))
        self.assertEqual(Literal("trace"), graph.value(trace, TSOTSA_VALUE_STATUS_IRI))
        self.assertIsNotNone(graph.value(estimate, ORKG_NUMERIC_VALUE_IRI))
        self.assertIsNone(graph.value(trace, ORKG_NUMERIC_VALUE_IRI))
        self.assertEqual(1, counters["estimated_quantity_literals"])
        self.assertEqual(1, counters["trace_quantity_literals"])
        self.assertEqual(0, counters["unparsed_quantity_literals"])

    def test_selects_duplicate_unit_resources_deterministically(self) -> None:
        """Choose the lexicographically first IRI when unit labels collide."""
        graph = Graph()
        later_unit = URIRef("http://orkg.org/orkg/resource/R900")
        first_unit = URIRef("http://orkg.org/orkg/resource/R100")
        for unit in (later_unit, first_unit):
            graph.add((unit, RDF.type, ORKG_UNIT_IRI))
            graph.add((unit, RDFS.label, Literal("g")))

        lookup = RetrieveService._unit_resources(graph)

        self.assertEqual(first_unit, lookup["g"])

    def test_source_context_query_preserves_incoming_relations(self) -> None:
        """Include article and dataset links in source-only snapshots."""
        query = RetrieveService().build_source_context_query(
            "?food rdf:type orkgc:C34019 ."
        )
        self.assertIn("orkg/predicate/P31", query)
        self.assertIn("orkg/predicate/P182001", query)
        self.assertIn("orkg/predicate/P183197", query)
        self.assertIn("?source ?sourcePredicate ?food", query)

    def test_batched_source_plan_keeps_units_and_class_hierarchy(self) -> None:
        """Guard the query orchestration against positional regressions."""
        service = RetrieveService()
        service.food_selection_groups = ["test"]
        service.get_food_resource_iris = lambda _: [
            "http://orkg.org/orkg/resource/R1"
        ]

        queries = service.build_orkg_source_export_queries()

        self.assertEqual(6, len(queries))
        self.assertIn("?source ?sourcePredicate ?food", queries[0])
        self.assertIn("?unitResource ?unitPredicate ?unitObject", queries[4])
        self.assertIn("?ontologyClass ?classPredicate ?classObject", queries[5])

    def test_removes_old_enrichment_only_from_final_graph_copy(self) -> None:
        """Refresh generated shapes without deleting ORKG source assertions."""
        graph = Graph()
        food = URIRef("http://orkg.org/orkg/resource/R1")
        shape = URIRef("https://tsotsa.org/shape/food-kg/FoodShape")
        source_predicate = URIRef(f"{ORKG_PREDICATE_PREFIX}P1")
        graph.add((food, source_predicate, Literal("source value")))
        graph.add((shape, RDF.type, URIRef("http://www.w3.org/ns/shacl#NodeShape")))
        graph.add((source_predicate, RDFS.domain, ORKG_FOOD_IRI))
        graph.add((food, RDF.type, OWL.NamedIndividual))

        removed = remove_generated_release_layers(graph)

        self.assertEqual(3, removed)
        self.assertIn((food, source_predicate, Literal("source value")), graph)
        self.assertNotIn((shape, None, None), graph)
        self.assertNotIn((source_predicate, RDFS.domain, ORKG_FOOD_IRI), graph)
        for declaration_type in GENERATED_OWL_DECLARATION_TYPES:
            self.assertNotIn((food, RDF.type, URIRef(declaration_type)), graph)

    def test_serializes_isomorphic_graphs_to_identical_turtle(self) -> None:
        """Produce identical Turtle bytes despite blank-node and insertion differences."""
        predicate = URIRef("https://tsotsa.org/test/predicate")
        label = RDFS.label
        resource = URIRef("https://tsotsa.org/test/resource")
        first = Graph()
        second = Graph()
        first_blank = BNode("first-process-identifier")
        second_blank = BNode("different-process-identifier")
        triples = [
            (resource, predicate, first_blank),
            (first_blank, RDF.value, Literal("stable value")),
            (resource, label, Literal("typed label", datatype=XSD.string)),
            (resource, label, Literal("plain label")),
        ]
        for triple in triples:
            first.add(triple)
        second.add((resource, label, Literal("plain label")))
        second.add((resource, label, Literal("typed label", datatype=XSD.string)))
        second.add((second_blank, RDF.value, Literal("stable value")))
        second.add((resource, predicate, second_blank))

        with TemporaryDirectory() as directory:
            first_path = Path(directory) / "first.ttl"
            second_path = Path(directory) / "second.ttl"
            serialize_snapshot(first, first_path, "ttl")
            serialize_snapshot(second, second_path, "ttl")

            self.assertEqual(first_path.read_bytes(), second_path.read_bytes())


if __name__ == "__main__":
    unittest.main()
