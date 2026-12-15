import argparse
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from time import perf_counter
from pathlib import Path
import xml.etree.ElementTree as ET
from typing import Callable

from rdflib import Graph, Literal, OWL, RDF, RDFS, URIRef, XSD

from src.helper.client import SPARQLClient


DEFAULT_OUTPUT_FILE = Path(__file__).resolve().parent / "data" / "food_graph.ttl"
FOOD_RESOURCE_BATCH_SIZE = 25
ORKG_PREDICATE_PREFIX = "http://orkg.org/orkg/predicate/"
ORKG_RESOURCE_PREFIX = "http://orkg.org/orkg/resource/"
ORKG_CLASS_PREFIX = "http://orkg.org/orkg/class/"
ORKG_FOOD_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C34019")
ORKG_CONTRIBUTION_IRI = URIRef(f"{ORKG_CLASS_PREFIX}Contribution")
ORKG_USDA_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C123036")
ORKG_BEVERAGE_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C77000")
ORKG_MANUFACTURED_FOOD_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C77006")
ORKG_FOOD_WITH_COMPLEMENT_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C77008")
ORKG_RAW_FOOD_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C77009")
ORKG_FRUIT_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C77010")
ORKG_VEGETABLE_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C77018")
ORKG_FAO_WEST_AFRICA_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C133000")
ORKG_FAO_WEST_AFRICA_DATASET_IRI = URIRef(
    "http://orkg.org/orkg/resource/R1696184"
)
ORKG_FOOD_GROUP_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C34000")
ORKG_FOOD_COMPONENT_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C34009")
ORKG_FOOD_COMPONENT_RELATION_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P62073")
ORKG_LOCAL_NAME_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P142020")
ORKG_FOOD_TYPE_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P142021")
ORKG_FOOD_FORM_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P142022")
ORKG_SCIENTIFIC_NAME_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P142023")
ORKG_FOOD_COMPONENT_NAME_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P62093")
ORKG_FOOD_INGREDIENT_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C77007")
ORKG_COMMON_NAME_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P142024")
ORKG_FOOD_IMAGE_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P142026")
ORKG_DESCRIPTION_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P20098")
ORKG_QUANTITY_VALUE_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C23008")
ORKG_UNIT_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C23009")
ORKG_GEOGRAPHIC_REGION_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C86012")
ORKG_FORM_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C86013")
ORKG_SCIENTIFIC_NAME_CLASS_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C86010")
ORKG_FOOD_COMPONENT_VALUE_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P5086")
ORKG_NUMERIC_VALUE_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P45075")
ORKG_UNIT_PREDICATE_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P45076")
ORKG_HAS_INGREDIENT_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P6003")
ORKG_GEOGRAPHICAL_AREA_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P135009")
ORKG_FOOD_GROUP_PREDICATE_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P62002")
ORKG_EATEN_WITH_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P151019")
ORKG_METHOD_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}METHOD")
ORKG_TOOL_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}Tool")
ORKG_SAMPLE_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P20080")
ORKG_METHOD_CLASS_IRI = URIRef(f"{ORKG_CLASS_PREFIX}Method")
ORKG_TOOL_CLASS_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C52026")
ORKG_SAMPLE_CLASS_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C87001")
ORKG_RESOURCE_CLASS_IRI = URIRef(f"{ORKG_CLASS_PREFIX}Resource")
ORKG_SOURCE_RELATION_IRIS = (
    URIRef(f"{ORKG_PREDICATE_PREFIX}P31"),
    URIRef(f"{ORKG_PREDICATE_PREFIX}P182001"),
    URIRef(f"{ORKG_PREDICATE_PREFIX}P183197"),
)
RDF_TYPE_IRI = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
RDF_PROPERTY_IRI = "http://www.w3.org/1999/02/22-rdf-syntax-ns#Property"
OWL_CLASS_IRI = "http://www.w3.org/2002/07/owl#Class"
OWL_AXIOM_IRI = "http://www.w3.org/2002/07/owl#Axiom"
OWL_OBJECT_PROPERTY_IRI = "http://www.w3.org/2002/07/owl#ObjectProperty"
OWL_DATATYPE_PROPERTY_IRI = "http://www.w3.org/2002/07/owl#DatatypeProperty"
OWL_NAMED_INDIVIDUAL_IRI = "http://www.w3.org/2002/07/owl#NamedIndividual"
OWL_ONTOLOGY_IRI = "http://www.w3.org/2002/07/owl#Ontology"
RDFS_DOMAIN_IRI = "http://www.w3.org/2000/01/rdf-schema#domain"
RDFS_RANGE_IRI = "http://www.w3.org/2000/01/rdf-schema#range"
RDFS_LITERAL_IRI = "http://www.w3.org/2000/01/rdf-schema#Literal"
XSD_DECIMAL_IRI = "http://www.w3.org/2001/XMLSchema#decimal"
XSD_STRING_IRI = "http://www.w3.org/2001/XMLSchema#string"
XSD_ANY_URI_IRI = "http://www.w3.org/2001/XMLSchema#anyURI"
SHACL_PREFIX = "http://www.w3.org/ns/shacl#"
OWL_DISJOINT_WITH_IRI = "http://www.w3.org/2002/07/owl#disjointWith"
DCTERMS_SOURCE_IRI = "http://purl.org/dc/terms/source"
PROV_WAS_DERIVED_FROM_IRI = "http://www.w3.org/ns/prov#wasDerivedFrom"
TSOTSA_GRAPH_IRI = URIRef("https://tsotsa.org/graph/food-kg")
TSOTSA_SHAPE_PREFIX = "https://tsotsa.org/shape/food-kg/"
TSOTSA_AXIOM_PREFIX = "https://tsotsa.org/axiom/food-kg/"
TSOTSA_QUANTITY_VALUE_PREFIX = "https://tsotsa.org/resource/quantity-value/"
TSOTSA_NAME_VALUE_PREFIX = "https://tsotsa.org/resource/name-value/"
TSOTSA_UNIT_PREFIX = "https://tsotsa.org/resource/unit/"
TSOTSA_DATASET_SOURCE_PREFIX = "https://tsotsa.org/source/dataset/"
TSOTSA_VALUE_STATUS_IRI = URIRef("https://tsotsa.org/predicate/value-status")
TSOTSA_IMAGE_DATASETS = {
    "fruitveg81": (URIRef(f"{TSOTSA_DATASET_SOURCE_PREFIX}fruitveg81"), "FruitVeg81"),
    "food101": (URIRef(f"{TSOTSA_DATASET_SOURCE_PREFIX}food101"), "Food-101"),
    "uecfood256": (URIRef(f"{TSOTSA_DATASET_SOURCE_PREFIX}uecfood256"), "UEC FOOD 256"),
}
OWL_CLASS_DECLARATION_EXCLUSIONS = {
    OWL_AXIOM_IRI,
    OWL_ONTOLOGY_IRI,
    RDFS_LITERAL_IRI,
    XSD_ANY_URI_IRI,
    XSD_DECIMAL_IRI,
    XSD_STRING_IRI,
    f"{SHACL_PREFIX}NodeShape",
    f"{SHACL_PREFIX}PropertyShape",
}


GENERATED_OWL_DECLARATION_TYPES = {
    RDF_PROPERTY_IRI,
    OWL_CLASS_IRI,
    OWL_OBJECT_PROPERTY_IRI,
    OWL_DATATYPE_PROPERTY_IRI,
    OWL_NAMED_INDIVIDUAL_IRI,
    OWL_ONTOLOGY_IRI,
}

LOCAL_CLASS_CONSTRAINTS = [
    {
        "type": "disjoint_classes",
        "axiom": URIRef(f"{TSOTSA_AXIOM_PREFIX}FoodIngredientDisjointSet"),
        "classes": [
            ORKG_FOOD_INGREDIENT_IRI,
            ORKG_BEVERAGE_IRI,
            ORKG_RAW_FOOD_IRI,
            ORKG_MANUFACTURED_FOOD_IRI,
            ORKG_FOOD_WITH_COMPLEMENT_IRI,
        ],
    },
]

PROPERTY_SCHEMA = [
    {
        "predicate": ORKG_LOCAL_NAME_IRI,
        "domain": ORKG_FOOD_IRI,
        "range": ORKG_FOOD_IRI,
        "domain_label": "Food",
        "range_label": "Food",
    },
    {
        "predicate": ORKG_FOOD_TYPE_IRI,
        "domain": ORKG_FOOD_IRI,
        "range": ORKG_FOOD_IRI,
        "domain_label": "Food",
        "range_label": "Food",
    },
    {
        "predicate": ORKG_FOOD_FORM_IRI,
        "domain": ORKG_FOOD_IRI,
        "range": ORKG_FORM_IRI,
        "domain_label": "Food",
        "range_label": "Form",
    },
    {
        "predicate": ORKG_SCIENTIFIC_NAME_IRI,
        "domain": ORKG_FOOD_IRI,
        "range": ORKG_SCIENTIFIC_NAME_CLASS_IRI,
        "domain_label": "Food",
        "range_label": "Scientific name",
    },
    {
        "predicate": ORKG_FOOD_COMPONENT_RELATION_IRI,
        "domain": ORKG_FOOD_IRI,
        "range": ORKG_FOOD_COMPONENT_IRI,
        "domain_label": "Food",
        "range_label": "Food component",
    },
    {
        "predicate": ORKG_FOOD_COMPONENT_VALUE_IRI,
        "domain": ORKG_FOOD_COMPONENT_IRI,
        "range": ORKG_QUANTITY_VALUE_IRI,
        "domain_label": "Food component",
        "range_label": "Quantity Value",
    },
    {
        "predicate": ORKG_NUMERIC_VALUE_IRI,
        "domain": ORKG_QUANTITY_VALUE_IRI,
        "range": URIRef(XSD_DECIMAL_IRI),
        "domain_label": "Quantity Value",
        "range_label": "decimal",
    },
    {
        "predicate": ORKG_UNIT_PREDICATE_IRI,
        "domain": ORKG_QUANTITY_VALUE_IRI,
        "range": ORKG_UNIT_IRI,
        "domain_label": "Quantity Value",
        "range_label": "Unit",
    },
    {
        "predicate": ORKG_HAS_INGREDIENT_IRI,
        "domain": ORKG_FOOD_IRI,
        "range": ORKG_FOOD_INGREDIENT_IRI,
        "domain_label": "Food",
        "range_label": "Food ingredient",
    },
    {
        "predicate": ORKG_FOOD_IMAGE_IRI,
        "domain": ORKG_FOOD_IRI,
        "range": URIRef(XSD_ANY_URI_IRI),
        "domain_label": "Food",
        "range_label": "URI",
    },
    {
        "predicate": ORKG_DESCRIPTION_IRI,
        "domain": ORKG_FOOD_IRI,
        "range": URIRef(XSD_STRING_IRI),
        "domain_label": "Food",
        "range_label": "Text",
    },
    {
        "predicate": ORKG_GEOGRAPHICAL_AREA_IRI,
        "domain": ORKG_FOOD_IRI,
        "range": ORKG_GEOGRAPHIC_REGION_IRI,
        "domain_label": "Food",
        "range_label": "Geographic region",
    },
    {
        "predicate": ORKG_FOOD_GROUP_PREDICATE_IRI,
        "domain": ORKG_FOOD_IRI,
        "range": ORKG_FOOD_GROUP_IRI,
        "domain_label": "Food",
        "range_label": "Food group",
    },
    {
        "predicate": ORKG_EATEN_WITH_IRI,
        "domain": ORKG_FOOD_IRI,
        "range": ORKG_FOOD_IRI,
        "domain_label": "Food",
        "range_label": "Food",
    },
    {
        "predicate": ORKG_METHOD_IRI,
        "domain": ORKG_FOOD_COMPONENT_IRI,
        "range": ORKG_METHOD_CLASS_IRI,
        "domain_label": "Food component",
        "range_label": "Method",
    },
    {
        "predicate": ORKG_TOOL_IRI,
        "domain": ORKG_FOOD_COMPONENT_IRI,
        "range": ORKG_TOOL_CLASS_IRI,
        "domain_label": "Food component",
        "range_label": "Tool",
    },
]

TEMPLATE_CONSTRAINTS = [
    {
        "shape": "FoodShape",
        "property_shape": "FoodShape/localName",
        "target_class": ORKG_FOOD_IRI,
        "target_label": "Food",
        "predicate": ORKG_LOCAL_NAME_IRI,
        "predicate_label": "local name",
        "value_kind": "class",
        "value": ORKG_FOOD_IRI,
        "value_label": "Food",
        "min_count": 0,
        "max_count": None,
    },
    {
        "shape": "FoodShape",
        "property_shape": "FoodShape/foodType",
        "target_class": ORKG_FOOD_IRI,
        "target_label": "Food",
        "predicate": ORKG_FOOD_TYPE_IRI,
        "predicate_label": "food type",
        "value_kind": "class",
        "value": ORKG_FOOD_IRI,
        "value_label": "Food",
        "min_count": 0,
        "max_count": 1,
    },
    {
        "shape": "FoodShape",
        "property_shape": "FoodShape/foodForm",
        "target_class": ORKG_FOOD_IRI,
        "target_label": "Food",
        "predicate": ORKG_FOOD_FORM_IRI,
        "predicate_label": "food form",
        "value_kind": "class",
        "value": ORKG_FORM_IRI,
        "value_label": "Form",
        "min_count": 0,
        "max_count": None,
    },
    {
        "shape": "FoodShape",
        "property_shape": "FoodShape/scientificName",
        "target_class": ORKG_FOOD_IRI,
        "target_label": "Food",
        "predicate": ORKG_SCIENTIFIC_NAME_IRI,
        "predicate_label": "scientific name",
        "value_kind": "class",
        "value": ORKG_SCIENTIFIC_NAME_CLASS_IRI,
        "value_label": "Scientific name",
        "min_count": 0,
        "max_count": 1,
    },
    {
        "shape": "FoodShape",
        "property_shape": "FoodShape/commonName",
        "target_class": ORKG_FOOD_IRI,
        "target_label": "Food",
        "predicate": ORKG_COMMON_NAME_IRI,
        "predicate_label": "common name",
        "value_kind": "class",
        "value": ORKG_FOOD_IRI,
        "value_label": "Food",
        "min_count": 0,
        "max_count": None,
    },
    {
        "shape": "FoodShape",
        "property_shape": "FoodShape/hasIngredient",
        "target_class": ORKG_FOOD_IRI,
        "target_label": "Food",
        "predicate": ORKG_HAS_INGREDIENT_IRI,
        "predicate_label": "has ingredient",
        "value_kind": "class",
        "value": ORKG_FOOD_INGREDIENT_IRI,
        "value_label": "Food ingredient",
        "min_count": 0,
        "max_count": None,
    },
    {
        "shape": "FoodShape",
        "property_shape": "FoodShape/foodImage",
        "target_class": ORKG_FOOD_IRI,
        "target_label": "Food",
        "predicate": ORKG_FOOD_IMAGE_IRI,
        "predicate_label": "food image",
        "value_kind": "datatype",
        "value": URIRef(XSD_ANY_URI_IRI),
        "value_label": "URI",
        "min_count": 0,
        "max_count": None,
    },
    {
        "shape": "FoodShape",
        "property_shape": "FoodShape/hasDescription",
        "target_class": ORKG_FOOD_IRI,
        "target_label": "Food",
        "predicate": ORKG_DESCRIPTION_IRI,
        "predicate_label": "has description",
        "value_kind": "datatype",
        "value": URIRef(XSD_STRING_IRI),
        "value_label": "Text",
        "min_count": 0,
        "max_count": None,
    },
    {
        "shape": "FoodShape",
        "property_shape": "FoodShape/geographicalArea",
        "target_class": ORKG_FOOD_IRI,
        "target_label": "Food",
        "predicate": ORKG_GEOGRAPHICAL_AREA_IRI,
        "predicate_label": "geographical area",
        "value_kind": "class",
        "value": ORKG_GEOGRAPHIC_REGION_IRI,
        "value_label": "Geographic region",
        "min_count": 0,
        "max_count": None,
    },
    {
        "shape": "FoodShape",
        "property_shape": "FoodShape/foodComponent",
        "target_class": ORKG_FOOD_IRI,
        "target_label": "Food",
        "predicate": ORKG_FOOD_COMPONENT_RELATION_IRI,
        "predicate_label": "food component",
        "value_kind": "class",
        "value": ORKG_FOOD_COMPONENT_IRI,
        "value_label": "Food component",
        "min_count": 0,
        "max_count": None,
    },
    {
        "shape": "FoodShape",
        "property_shape": "FoodShape/foodGroup",
        "target_class": ORKG_FOOD_IRI,
        "target_label": "Food",
        "predicate": ORKG_FOOD_GROUP_PREDICATE_IRI,
        "predicate_label": "food group",
        "value_kind": "class",
        "value": ORKG_FOOD_GROUP_IRI,
        "value_label": "Food group",
        "min_count": 0,
        "max_count": None,
    },
    {
        "shape": "FoodShape",
        "property_shape": "FoodShape/eatenWith",
        "target_class": ORKG_FOOD_IRI,
        "target_label": "Food",
        "predicate": ORKG_EATEN_WITH_IRI,
        "predicate_label": "eaten with",
        "value_kind": "class",
        "value": ORKG_FOOD_IRI,
        "value_label": "Food",
        "min_count": 0,
        "max_count": None,
    },
    {
        "shape": "FoodComponentShape",
        "property_shape": "FoodComponentShape/method",
        "target_class": ORKG_FOOD_COMPONENT_IRI,
        "target_label": "Food component",
        "predicate": ORKG_METHOD_IRI,
        "predicate_label": "method",
        "value_kind": "class",
        "value": ORKG_METHOD_CLASS_IRI,
        "value_label": "Method",
        "min_count": 0,
        "max_count": None,
    },
    {
        "shape": "FoodComponentShape",
        "property_shape": "FoodComponentShape/tool",
        "target_class": ORKG_FOOD_COMPONENT_IRI,
        "target_label": "Food component",
        "predicate": ORKG_TOOL_IRI,
        "predicate_label": "tool",
        "value_kind": "class",
        "value": ORKG_TOOL_CLASS_IRI,
        "value_label": "Tool",
        "min_count": 0,
        "max_count": None,
    },
    {
        "shape": "FoodComponentShape",
        "property_shape": "FoodComponentShape/foodComponent",
        "target_class": ORKG_FOOD_COMPONENT_IRI,
        "target_label": "Food component",
        "predicate": ORKG_FOOD_COMPONENT_RELATION_IRI,
        "predicate_label": "food component",
        "value_kind": "class",
        "value": ORKG_FOOD_COMPONENT_IRI,
        "value_label": "Food component",
        "min_count": 0,
        "max_count": None,
    },
    {
        "shape": "FoodComponentShape",
        "property_shape": "FoodComponentShape/sample",
        "target_class": ORKG_FOOD_COMPONENT_IRI,
        "target_label": "Food component",
        "predicate": ORKG_SAMPLE_IRI,
        "predicate_label": "sample",
        "value_kind": "class",
        "value": ORKG_SAMPLE_CLASS_IRI,
        "value_label": "Sample",
        "min_count": 0,
        "max_count": None,
    },
    {
        "shape": "FoodComponentShape",
        "property_shape": "FoodComponentShape/value",
        "target_class": ORKG_FOOD_COMPONENT_IRI,
        "target_label": "Food component",
        "predicate": ORKG_FOOD_COMPONENT_VALUE_IRI,
        "predicate_label": "value",
        "value_kind": "class",
        "value": ORKG_QUANTITY_VALUE_IRI,
        "value_label": "Quantity Value",
        "min_count": 0,
        "max_count": None,
    },
]


RDF_FORMATS = {
    "ttl": {
        "accept": "text/turtle",
        "extension": ".ttl",
    },
    "turtle": {
        "accept": "text/turtle",
        "extension": ".ttl",
    },
    "jsonld": {
        "accept": "application/ld+json",
        "extension": ".jsonld",
    },
    "rdf": {
        "accept": "application/rdf+xml",
        "extension": ".rdf",
    },
    "rdfxml": {
        "accept": "application/rdf+xml",
        "extension": ".rdf",
    },
    "xml": {
        "accept": "application/rdf+xml",
        "extension": ".xml",
    },
    "owl": {
        "accept": "application/rdf+xml",
        "extension": ".owl",
    },
    "nt": {
        "accept": "application/n-triples",
        "extension": ".nt",
    },
}

RDFLIB_FORMATS = {
    "ttl": "turtle",
    "turtle": "turtle",
    "jsonld": "json-ld",
    "rdf": "xml",
    "rdfxml": "xml",
    "xml": "xml",
    "owl": "xml",
    "nt": "nt",
}


def merge_rdf_xml_documents(documents: list[str]) -> str:
    """Merge RDF/XML fragments returned by separate SPARQL CONSTRUCT queries."""
    ET.register_namespace("rdf", "http://www.w3.org/1999/02/22-rdf-syntax-ns#")
    ET.register_namespace("rdfs", "http://www.w3.org/2000/01/rdf-schema#")
    ET.register_namespace("owl", "http://www.w3.org/2002/07/owl#")

    root = ET.Element("{http://www.w3.org/1999/02/22-rdf-syntax-ns#}RDF")
    for document in documents:
        if not document.strip():
            continue

        parsed_root = ET.fromstring(document.encode("utf-8"))
        for child in list(parsed_root):
            root.append(child)

    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def merge_jsonld_documents(documents: list[str]) -> str:
    """Merge JSON-LD fragments returned by separate SPARQL CONSTRUCT queries."""
    graph_items = []
    for document in documents:
        if not document.strip():
            continue

        parsed_document = json.loads(document)
        if isinstance(parsed_document, list):
            graph_items.extend(parsed_document)
        else:
            graph_items.append(parsed_document)

    return json.dumps(graph_items, ensure_ascii=False, indent=2)


class RetrieveService:
    def __init__(self):
        """Initialize the ORKG SPARQL client and Food KG export defaults."""
        self.client = SPARQLClient()
        self.ontology_root_classes = ["C34019", "C34009"]
        self.food_selection_groups = [
            "food_hierarchy",
            "usda",
            "fao_west_africa",
        ]
        self.food_count_groups = [
            "food_contribution",
            "usda",
            "raw_food",
            "fao_west_africa",
        ]
        self._food_class_ids: list[str] | None = None
        self._food_resource_iris_by_group: dict[str, list[str]] = {}
        
    def get_number_of_foods(self):
        """Count selected food resources in the downloaded graph."""
        return self.get_food_stats()["food_entities"]["food_resources"]

    def get_food_stats(self, output_file: str | Path = DEFAULT_OUTPUT_FILE) -> dict:
        """Count food resources and high-level food categories in the downloaded graph."""
        graph, output_path, load_time = self.load_graph(output_file=output_file, rdf_format="ttl")
        return {
            **self.build_food_stats(graph),
            "metadata": {
                "file": str(output_path),
                "execution_time_seconds": round(load_time, 2),
            },
        }

    def get_uploaded_food_stats(
        self,
        graph_content: bytes,
        rdf_format: str,
        source_name: str,
    ) -> dict:
        """Load an uploaded RDF graph and return food statistics."""
        graph, load_time = self.load_graph_content(
            graph_content=graph_content,
            rdf_format=rdf_format,
        )
        return {
            **self.build_food_stats(graph),
            "metadata": {
                "file": source_name,
                "format": rdf_format,
                "execution_time_seconds": round(load_time, 2),
            },
        }

    def load_graph(self, output_file: str | Path, rdf_format: str) -> tuple[Graph, Path, float]:
        """Parse an exported RDF file and return the graph, path, and load time."""
        output_path = Path(output_file)
        if not output_path.exists():
            raise FileNotFoundError(f"Exported graph file not found at {output_path}.")

        rdflib_format = self.get_rdflib_format(rdf_format)
        start_time = perf_counter()
        graph = Graph()
        graph.parse(output_path, format=rdflib_format)
        load_time = perf_counter() - start_time
        return graph, output_path, load_time

    def load_graph_content(self, graph_content: bytes, rdf_format: str) -> tuple[Graph, float]:
        """Parse uploaded RDF bytes and return the graph plus parse duration."""
        rdflib_format = self.get_rdflib_format(rdf_format)
        start_time = perf_counter()
        graph = Graph()
        graph.parse(data=graph_content.decode("utf-8"), format=rdflib_format)
        load_time = perf_counter() - start_time
        return graph, load_time

    @staticmethod
    def build_food_stats(graph: Graph) -> dict:
        """Build Food KG domain statistics using explicit resource categories."""
        selected_foods = RetrieveService.get_selected_food_resources(graph)

        beverages = {
            resource
            for resource in selected_foods
            if (resource, RDF.type, ORKG_BEVERAGE_IRI) in graph
        }
        fruits = {
            resource
            for resource in selected_foods
            if (resource, RDF.type, ORKG_FRUIT_IRI) in graph
        }
        vegetables = {
            resource
            for resource in selected_foods
            if (resource, RDF.type, ORKG_VEGETABLE_IRI) in graph
        }
        food_ingredient_count = RetrieveService.count_unique_resource_names(
                graph,
                ORKG_FOOD_INGREDIENT_IRI,
                ORKG_COMMON_NAME_IRI,
        )
        food_ingredient_resources = RetrieveService.get_resources_by_class_descendants(
            graph,
            ORKG_FOOD_INGREDIENT_IRI,
        )
        usda_foods = {
            resource
            for resource in selected_foods
            if (resource, RDF.type, ORKG_USDA_IRI) in graph
        }
        fao_west_africa_foods = {
            resource
            for resource in selected_foods
            if (resource, RDF.type, ORKG_FAO_WEST_AFRICA_IRI) in graph
        }
        foods_with_geographical_area = {
            resource
            for resource in selected_foods
            if (resource, ORKG_GEOGRAPHICAL_AREA_IRI, None) in graph
        }
        unknown_source_foods = selected_foods - usda_foods - fao_west_africa_foods - foods_with_geographical_area
        categorized_foods = beverages | fruits | vegetables
        processed_and_prepared_foods = selected_foods - categorized_foods

        return {
            "food_entities": {
                "food_resources": len(selected_foods),
                "ingredient_resources": len(food_ingredient_resources),
                "unique_ingredient_labels": food_ingredient_count,
                "all_rdf_resources": RetrieveService.count_all_rdf_resources(graph),
                "categories": {
                    "beverage": len(beverages),
                    "fruit": len(fruits),
                    "vegetable": len(vegetables),
                    "ingredient_resources": len(food_ingredient_resources),
                    "unique_ingredient_labels": food_ingredient_count,
                    "processed_and_prepared_food": len(processed_and_prepared_foods),
                },
                "source": {
                    "usda_food": len(usda_foods),
                    "fao_west_africa_food": len(fao_west_africa_foods),
                    "with_geographical_area": len(foods_with_geographical_area),
                    "without_explicit_source_or_region": len(unknown_source_foods),
                },
            },
            "food_components": {
                "total": RetrieveService.count_unique_resource_names(
                    graph,
                    ORKG_FOOD_COMPONENT_IRI,
                    ORKG_FOOD_COMPONENT_NAME_IRI,
                ),
            },
            "food_ingredients": {
                "total": food_ingredient_count,
            },
        }

    @staticmethod
    def get_selected_food_resources(graph: Graph) -> set:
        """Return food resources selected by the same policy used for export stats."""
        selected_foods = set()
        for resource in set(graph.subjects(RDF.type, ORKG_FOOD_IRI)):
            if (resource, RDF.type, ORKG_CONTRIBUTION_IRI) in graph:
                selected_foods.add(resource)

        selected_foods.update(graph.subjects(RDF.type, ORKG_USDA_IRI))
        selected_foods.update(graph.subjects(RDF.type, ORKG_RAW_FOOD_IRI))
        selected_foods.update(graph.subjects(RDF.type, ORKG_FAO_WEST_AFRICA_IRI))
        return selected_foods

    @staticmethod
    def count_all_rdf_resources(graph: Graph) -> int:
        """Count distinct URI resources appearing as subjects or objects."""
        resources = set()
        for subject, _, obj in graph:
            if isinstance(subject, URIRef):
                resources.add(subject)
            if isinstance(obj, URIRef):
                resources.add(obj)
        return len(resources)

    @staticmethod
    def count_unique_food_component_names(graph: Graph) -> int:
        """Count unique normalized food component names in the RDF graph."""
        return RetrieveService.count_unique_resource_names(
            graph,
            ORKG_FOOD_COMPONENT_IRI,
            ORKG_FOOD_COMPONENT_NAME_IRI,
        )

    @staticmethod
    def count_unique_resource_names(
        graph: Graph,
        root_class: URIRef,
        name_predicate: URIRef,
    ) -> int:
        """Count unique normalized names for resources under a class hierarchy."""
        classes = RetrieveService.get_class_descendants(graph, root_class)
        names = set()

        for resource_class in classes:
            for resource in graph.subjects(RDF.type, resource_class):
                for resource_name in graph.objects(resource, name_predicate):
                    normalized_name = RetrieveService.normalize_resource_name(graph, resource_name)
                    if normalized_name:
                        names.add(normalized_name)

        return len(names)

    @staticmethod
    def get_class_descendants(graph: Graph, root_class: URIRef) -> set[URIRef]:
        """Return a root class and all transitive ``rdfs:subClassOf`` descendants."""
        descendants = {root_class}
        pending_classes = [root_class]

        while pending_classes:
            parent_class = pending_classes.pop()
            for child_class in graph.subjects(RDFS.subClassOf, parent_class):
                if not isinstance(child_class, URIRef) or child_class in descendants:
                    continue

                descendants.add(child_class)
                pending_classes.append(child_class)

        return descendants

    @staticmethod
    def get_resources_by_class_descendants(graph: Graph, root_class: URIRef) -> set:
        """Return resources typed as a root class or any of its descendants."""
        resources = set()
        for class_iri in RetrieveService.get_class_descendants(graph, root_class):
            resources.update(graph.subjects(RDF.type, class_iri))
        return resources

    @staticmethod
    def normalize_resource_name(graph: Graph, resource_name) -> str | None:
        """Normalize a literal or labeled URI value for case-insensitive counting."""
        if isinstance(resource_name, URIRef):
            label = graph.value(resource_name, RDFS.label)
            value = str(label) if label is not None else str(resource_name)
        else:
            value = str(resource_name)

        normalized_value = " ".join(value.split()).casefold()
        return normalized_value or None
    
    def get_number_of_triples(self, output_file: str | Path = DEFAULT_OUTPUT_FILE):
        """Count triples in the downloaded TSOTSAGraph RDF file."""
        return self.get_exported_graph_stats(output_file)["rdf_triples"]

    def get_exported_graph_stats(self, output_file: str | Path = DEFAULT_OUTPUT_FILE):
        """Load the downloaded RDF graph and return count metadata."""
        graph, output_path, load_time = self.load_graph(output_file=output_file, rdf_format="ttl")

        return {
            **self.build_graph_stats(graph),
            "file": str(output_path),
            "load_time_seconds": round(load_time, 2),
        }

    def get_uploaded_graph_stats(
        self,
        graph_content: bytes,
        rdf_format: str,
        source_name: str,
    ):
        """Load an uploaded RDF graph and return count metadata."""
        graph, load_time = self.load_graph_content(
            graph_content=graph_content,
            rdf_format=rdf_format,
        )

        return {
            **self.build_graph_stats(graph),
            "file": source_name,
            "format": rdf_format,
            "load_time_seconds": round(load_time, 2),
        }

    @staticmethod
    def build_graph_stats(graph: Graph) -> dict[str, int]:
        """Build RDF-level statistics and generated-triple provenance counters."""
        subjects = set()
        predicates = set()
        objects = set()
        classes = set()
        object_properties = set()
        datatype_properties = set()
        named_individuals = set()
        rdf_type_assertions = 0
        subclass_assertions = 0
        generated_owl_declarations = 0
        generated_labels = 0
        generated_domain_range_axioms = 0
        generated_template_constraints = 0
        generated_local_constraints = 0
        generated_metadata = 0

        for subject, predicate, obj in graph:
            subjects.add(subject)
            predicates.add(predicate)
            objects.add(obj)
            subject_text = str(subject)
            predicate_text = str(predicate)

            if (
                subject == TSOTSA_GRAPH_IRI
                or predicate_text in {DCTERMS_SOURCE_IRI, PROV_WAS_DERIVED_FROM_IRI}
            ):
                generated_metadata += 1
                continue

            if (
                subject_text.startswith(TSOTSA_AXIOM_PREFIX)
                or predicate_text == OWL_DISJOINT_WITH_IRI
            ):
                generated_local_constraints += 1
                continue

            if (
                subject_text.startswith(TSOTSA_SHAPE_PREFIX)
                or predicate_text.startswith(SHACL_PREFIX)
            ):
                generated_template_constraints += 1
                continue

            if predicate == RDF.type:
                rdf_type_assertions += 1
                if str(obj) in GENERATED_OWL_DECLARATION_TYPES:
                    generated_owl_declarations += 1
                if str(obj) == OWL_CLASS_IRI:
                    classes.add(subject)
                elif str(obj) == OWL_OBJECT_PROPERTY_IRI:
                    object_properties.add(subject)
                elif str(obj) == OWL_DATATYPE_PROPERTY_IRI:
                    datatype_properties.add(subject)
                elif str(obj) == OWL_NAMED_INDIVIDUAL_IRI:
                    named_individuals.add(subject)

            if predicate == RDFS.subClassOf:
                subclass_assertions += 1
                classes.add(subject)
                classes.add(obj)
            if predicate == RDFS.label:
                generated_labels += 1
            if predicate_text in {RDFS_DOMAIN_IRI, RDFS_RANGE_IRI}:
                generated_domain_range_axioms += 1

        typed_resources = set(graph.subjects(RDF.type, None))
        generated_triples = (
            generated_owl_declarations
            + generated_labels
            + generated_domain_range_axioms
            + generated_template_constraints
            + generated_local_constraints
            + generated_metadata
        )

        return {
            "rdf_triples": len(graph),
            "triple_origin": {
                "source_assertions": len(graph) - generated_triples,
                "generated_owl_declarations": generated_owl_declarations,
                "generated_labels": generated_labels,
                "generated_domain_range_axioms": generated_domain_range_axioms,
                "generated_template_constraints": generated_template_constraints,
                "generated_local_constraints": generated_local_constraints,
                "generated_metadata": generated_metadata,
                "total_exported_triples": len(graph),
            },
            "rdf_subjects": len(subjects),
            "rdf_predicates": len(predicates),
            "rdf_objects": len(objects),
            "declared_classes": len(classes),
            "declared_object_properties": len(object_properties),
            "declared_data_properties": len(datatype_properties),
            "declared_named_individuals": len(named_individuals),
            "typed_resources": len(typed_resources),
            "rdf_type_assertions": rdf_type_assertions,
            "rdfs_subclass_assertions": subclass_assertions,
        }

    @staticmethod
    def get_rdflib_format(rdf_format: str) -> str:
        """Map an API RDF format value to an rdflib parser/serializer format."""
        rdflib_format = RDFLIB_FORMATS.get(rdf_format.lower())
        if rdflib_format is None:
            supported_formats = ", ".join(sorted(RDFLIB_FORMATS))
            raise ValueError(f"Unsupported RDF format '{rdf_format}'. Use one of: {supported_formats}")
        return rdflib_format

    @staticmethod
    def count_exported_triples(output_file: str | Path) -> int:
        """Count triples in the downloaded RDF file."""
        graph = Graph()
        graph.parse(Path(output_file), format="turtle")
        return len(graph)

    @staticmethod
    def normalize_property_declarations(graph: Graph) -> int:
        """Replace illegal OWL property punning with a generic RDF property type."""
        object_property_type = URIRef(OWL_OBJECT_PROPERTY_IRI)
        datatype_property_type = URIRef(OWL_DATATYPE_PROPERTY_IRI)
        rdf_property_type = URIRef(RDF_PROPERTY_IRI)
        punned_properties = set(graph.subjects(RDF.type, object_property_type)) & set(
            graph.subjects(RDF.type, datatype_property_type)
        )

        for predicate in punned_properties:
            graph.remove((predicate, RDF.type, object_property_type))
            graph.remove((predicate, RDF.type, datatype_property_type))
            graph.add((predicate, RDF.type, rdf_property_type))

        return len(punned_properties)

    @staticmethod
    def reconcile_orkg_property_declarations(graph: Graph) -> int:
        """Align ORKG property declarations with final object node kinds.

        Args:
            graph: Final enriched graph whose property values are normalized.

        Returns:
            Number of predicates whose declaration was replaced.
        """
        declaration_types = {
            URIRef(RDF_PROPERTY_IRI),
            URIRef(OWL_OBJECT_PROPERTY_IRI),
            URIRef(OWL_DATATYPE_PROPERTY_IRI),
        }
        predicates = {
            predicate
            for predicate in graph.predicates()
            if str(predicate).startswith(ORKG_PREDICATE_PREFIX)
        }
        changed = 0
        for predicate in predicates:
            objects = list(graph.objects(None, predicate))
            has_literals = any(isinstance(value, Literal) for value in objects)
            has_resources = any(not isinstance(value, Literal) for value in objects)
            if has_literals and has_resources:
                expected = URIRef(RDF_PROPERTY_IRI)
            elif has_literals:
                expected = URIRef(OWL_DATATYPE_PROPERTY_IRI)
            else:
                expected = URIRef(OWL_OBJECT_PROPERTY_IRI)
            existing = {
                declaration
                for declaration in graph.objects(predicate, RDF.type)
                if declaration in declaration_types
            }
            if existing == {expected}:
                continue
            for declaration in declaration_types:
                graph.remove((predicate, RDF.type, declaration))
            graph.add((predicate, RDF.type, expected))
            changed += 1
        return changed

    @staticmethod
    def remove_incomplete_owl_axioms(graph: Graph) -> int:
        """Remove OWL axiom individuals that miss required annotation triples."""
        owl_axiom = URIRef(OWL_AXIOM_IRI)
        annotated_source = URIRef("http://www.w3.org/2002/07/owl#annotatedSource")
        annotated_property = URIRef("http://www.w3.org/2002/07/owl#annotatedProperty")
        annotated_target = URIRef("http://www.w3.org/2002/07/owl#annotatedTarget")
        removed_count = 0

        for axiom in list(graph.subjects(RDF.type, owl_axiom)):
            if (
                (axiom, annotated_source, None) in graph
                and (axiom, annotated_property, None) in graph
                and (axiom, annotated_target, None) in graph
            ):
                continue

            for triple in list(graph.triples((axiom, None, None))):
                graph.remove(triple)
                removed_count += 1

        return removed_count

    @staticmethod
    def remove_builtin_owl_class_declarations(graph: Graph) -> int:
        """Remove generated OWL class declarations on RDF/OWL/SHACL built-ins."""
        owl_class = URIRef(OWL_CLASS_IRI)
        removed_count = 0
        for iri in OWL_CLASS_DECLARATION_EXCLUSIONS:
            triple = (URIRef(iri), RDF.type, owl_class)
            if triple in graph:
                graph.remove(triple)
                removed_count += 1
        return removed_count

    @staticmethod
    def normalize_owl_compatibility(graph: Graph) -> dict[str, int]:
        """Apply final graph cleanups for OWLAPI and Protege compatibility."""
        return {
            "punned_properties": RetrieveService.normalize_property_declarations(graph),
            "reconciled_properties": RetrieveService.reconcile_orkg_property_declarations(graph),
            "incomplete_owl_axioms": RetrieveService.remove_incomplete_owl_axioms(graph),
            "builtin_class_declarations": RetrieveService.remove_builtin_owl_class_declarations(graph),
        }

    @staticmethod
    def _stable_resource(prefix: str, *parts: object) -> URIRef:
        """Build a deterministic TSOTSA resource IRI from semantic input parts.

        Args:
            prefix: Namespace prefix for the generated resource.
            *parts: Values whose ordered lexical forms identify the resource.

        Returns:
            Stable SHA-256-based resource IRI.
        """
        identity = "\x1f".join(str(part) for part in parts)
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        return URIRef(f"{prefix}{digest}")

    @staticmethod
    def _food_classes(graph: Graph) -> set[URIRef]:
        """Return the Food class and all explicit transitive subclasses.

        Args:
            graph: RDF graph containing the exported class hierarchy.

        Returns:
            Classes whose instances are targeted by the Food SHACL shape.
        """
        classes = {ORKG_FOOD_IRI}
        changed = True
        while changed:
            changed = False
            for child, parent in graph.subject_objects(RDFS.subClassOf):
                if parent in classes and isinstance(child, URIRef) and child not in classes:
                    classes.add(child)
                    changed = True
        return classes

    @staticmethod
    def _food_resources(graph: Graph) -> set[URIRef]:
        """Return resources explicitly typed with Food or a Food subclass.

        Args:
            graph: RDF graph containing food instances and class axioms.

        Returns:
            Food-shape focus resources.
        """
        return {
            resource
            for class_ in RetrieveService._food_classes(graph)
            for resource in graph.subjects(RDF.type, class_)
            if isinstance(resource, URIRef)
        }

    @staticmethod
    def normalize_food_name_values(graph: Graph) -> dict[str, int]:
        """Normalize class-valued Food names while preserving source literals.

        ORKG's Food template models local and common names as Food resources.
        Literal values are therefore replaced only in the enriched graph by
        deterministic named resources carrying the original value via
        ``rdf:value``. Existing resource values receive the expected Food type
        when it is absent.

        Args:
            graph: Enriched graph to normalize in place.

        Returns:
            Counts of replaced literals and generated type assertions.
        """
        food_resources = RetrieveService._food_resources(graph)
        food_classes = RetrieveService._food_classes(graph)
        replaced_literals = 0
        added_food_types = 0
        for subject in food_resources:
            for predicate in (ORKG_LOCAL_NAME_IRI, ORKG_COMMON_NAME_IRI):
                for value in list(graph.objects(subject, predicate)):
                    if isinstance(value, Literal):
                        resource = RetrieveService._stable_resource(
                            TSOTSA_NAME_VALUE_PREFIX,
                            subject,
                            predicate,
                            value.n3(),
                        )
                        graph.remove((subject, predicate, value))
                        graph.add((subject, predicate, resource))
                        graph.add((resource, RDF.type, ORKG_FOOD_IRI))
                        graph.add((resource, RDF.type, ORKG_RESOURCE_CLASS_IRI))
                        graph.add((resource, RDF.type, OWL.NamedIndividual))
                        graph.add((resource, RDFS.label, Literal(str(value))))
                        graph.add((resource, RDF.value, value))
                        replaced_literals += 1
                        continue

                    value_types = set(graph.objects(value, RDF.type))
                    if not value_types.intersection(food_classes):
                        graph.add((value, RDF.type, ORKG_FOOD_IRI))
                        added_food_types += 1
        return {
            "replaced_literal_names": replaced_literals,
            "added_food_type_assertions": added_food_types,
        }

    @staticmethod
    def _quantity_parts(value: Literal) -> tuple[Decimal, str] | None:
        """Parse a numeric value and optional unit from an ORKG quantity literal.

        Args:
            value: Source literal such as ``92.18 g`` or ``25 kcal``.

        Returns:
            Decimal and unit label, or ``None`` when the value is not numeric.
        """
        number_pattern = r"([+-]?(?:\d+(?:[.,]\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
        text = str(value)
        match = re.fullmatch(rf"\s*{number_pattern}\s*(.*?)\s*", text)
        if match is None:
            match = re.fullmatch(rf"\s*\[\s*{number_pattern}\s*\]\s*(.*?)\s*", text)
        if match is None:
            return None
        try:
            number = Decimal(match.group(1).replace(",", "."))
        except InvalidOperation:
            return None
        return number, match.group(2)

    @staticmethod
    def _unit_resources(graph: Graph) -> dict[str, URIRef]:
        """Index existing unit resources by normalized labels and UCUM codes.

        Args:
            graph: RDF graph containing ORKG quantity units.

        Returns:
            Case-insensitive unit-label lookup.
        """
        lookup = {}
        candidates = set(graph.subjects(RDF.type, ORKG_UNIT_IRI))
        candidates.update(graph.objects(None, ORKG_UNIT_PREDICATE_IRI))
        ucum_predicate = URIRef(f"{ORKG_PREDICATE_PREFIX}P45081")
        for resource in sorted(candidates, key=str):
            if not isinstance(resource, URIRef):
                continue
            labels = set(graph.objects(resource, RDFS.label))
            labels.update(graph.objects(resource, ucum_predicate))
            for label in labels:
                lookup.setdefault(str(label).strip().casefold(), resource)
        return lookup

    @staticmethod
    def normalize_quantity_values(graph: Graph) -> dict[str, int]:
        """Replace literal component values with deterministic Quantity Values.

        The source lexical form is retained using ``rdf:value`` and
        ``rdfs:label``. Numeric and unit fields are added when the literal can
        be parsed without guessing; otherwise the typed resource still keeps
        the exact original value for auditability.

        Args:
            graph: Enriched graph to normalize in place.

        Returns:
            Counts of normalized, parsed, and unparsed quantity literals.
        """
        unit_lookup = RetrieveService._unit_resources(graph)
        graph.add((TSOTSA_VALUE_STATUS_IRI, RDF.type, OWL.DatatypeProperty))
        graph.add((TSOTSA_VALUE_STATUS_IRI, RDFS.label, Literal("value status")))
        normalized = 0
        parsed = 0
        unparsed = 0
        estimated = 0
        traces = 0
        for component, value in list(graph.subject_objects(ORKG_FOOD_COMPONENT_VALUE_IRI)):
            if not isinstance(value, Literal):
                continue
            quantity = RetrieveService._stable_resource(
                TSOTSA_QUANTITY_VALUE_PREFIX,
                component,
                value.n3(),
            )
            graph.remove((component, ORKG_FOOD_COMPONENT_VALUE_IRI, value))
            graph.add((component, ORKG_FOOD_COMPONENT_VALUE_IRI, quantity))
            graph.add((quantity, RDF.type, ORKG_QUANTITY_VALUE_IRI))
            graph.add((quantity, RDF.type, ORKG_RESOURCE_CLASS_IRI))
            graph.add((quantity, RDF.type, OWL.NamedIndividual))
            graph.add((quantity, RDFS.label, Literal(str(value))))
            graph.add((quantity, RDF.value, value))
            normalized += 1

            parts = RetrieveService._quantity_parts(value)
            if parts is None:
                trace_match = re.fullmatch(
                    r"\s*\[?\s*tr\s*\]?\s*(.*?)\s*",
                    str(value),
                    re.IGNORECASE,
                )
                if trace_match is not None:
                    graph.add((quantity, TSOTSA_VALUE_STATUS_IRI, Literal("trace")))
                    unit_label = trace_match.group(1)
                    if unit_label:
                        unit_key = unit_label.casefold()
                        unit = unit_lookup.get(unit_key)
                        if unit is None:
                            unit = RetrieveService._stable_resource(
                                TSOTSA_UNIT_PREFIX, unit_key
                            )
                            graph.add((unit, RDF.type, ORKG_UNIT_IRI))
                            graph.add((unit, RDF.type, ORKG_RESOURCE_CLASS_IRI))
                            graph.add((unit, RDF.type, OWL.NamedIndividual))
                            graph.add((unit, RDFS.label, Literal(unit_label)))
                            unit_lookup[unit_key] = unit
                        graph.add((quantity, ORKG_UNIT_PREDICATE_IRI, unit))
                    traces += 1
                    continue
                unparsed += 1
                continue
            number, unit_label = parts
            graph.add((quantity, ORKG_NUMERIC_VALUE_IRI, Literal(number, datatype=XSD.decimal)))
            if str(value).lstrip().startswith("["):
                graph.add((quantity, TSOTSA_VALUE_STATUS_IRI, Literal("estimated")))
                estimated += 1
            if unit_label:
                unit_key = unit_label.casefold()
                unit = unit_lookup.get(unit_key)
                if unit is None:
                    unit = RetrieveService._stable_resource(TSOTSA_UNIT_PREFIX, unit_key)
                    graph.add((unit, RDF.type, ORKG_UNIT_IRI))
                    graph.add((unit, RDF.type, ORKG_RESOURCE_CLASS_IRI))
                    graph.add((unit, RDF.type, OWL.NamedIndividual))
                    graph.add((unit, RDFS.label, Literal(unit_label)))
                    unit_lookup[unit_key] = unit
                graph.add((quantity, ORKG_UNIT_PREDICATE_IRI, unit))
            parsed += 1
        return {
            "normalized_quantity_literals": normalized,
            "parsed_quantity_literals": parsed,
            "unparsed_quantity_literals": unparsed,
            "estimated_quantity_literals": estimated,
            "trace_quantity_literals": traces,
        }

    @staticmethod
    def add_entity_provenance(graph: Graph) -> dict[str, object]:
        """Materialize direct provenance from ORKG article/dataset source links.

        Args:
            graph: Enriched graph containing incoming ORKG source relations.

        Returns:
            Counts of foods and directly linked child resources annotated.
        """
        provenance_predicate = URIRef(PROV_WAS_DERIVED_FROM_IRI)
        prov_entity = URIRef("http://www.w3.org/ns/prov#Entity")
        food_sources: dict[URIRef, set[URIRef]] = {}
        for source_predicate in ORKG_SOURCE_RELATION_IRIS:
            for source, food in graph.subject_objects(source_predicate):
                if isinstance(source, URIRef) and isinstance(food, URIRef):
                    food_sources.setdefault(food, set()).add(source)

        food_links = set()
        child_links = set()
        for food, sources in food_sources.items():
            for source in sources:
                food_links.add((food, provenance_predicate, source))
                for predicate in (
                    ORKG_FOOD_COMPONENT_RELATION_IRI,
                    ORKG_HAS_INGREDIENT_IRI,
                ):
                    for child in graph.objects(food, predicate):
                        if isinstance(child, URIRef):
                            child_links.add((child, provenance_predicate, source))

        fao_foods = set(graph.subjects(RDF.type, ORKG_FAO_WEST_AFRICA_IRI))
        graph.add((ORKG_FAO_WEST_AFRICA_DATASET_IRI, RDF.type, prov_entity))
        graph.add(
            (
                ORKG_FAO_WEST_AFRICA_DATASET_IRI,
                RDFS.label,
                Literal("West African Food Composition Table 2019"),
            )
        )
        for food in fao_foods:
            food_links.add(
                (food, provenance_predicate, ORKG_FAO_WEST_AFRICA_DATASET_IRI)
            )
            for predicate in (
                ORKG_FOOD_COMPONENT_RELATION_IRI,
                ORKG_HAS_INGREDIENT_IRI,
            ):
                for child in graph.objects(food, predicate):
                    if isinstance(child, URIRef):
                        child_links.add(
                            (
                                child,
                                provenance_predicate,
                                ORKG_FAO_WEST_AFRICA_DATASET_IRI,
                            )
                        )

        dataset_counts = {key: 0 for key in TSOTSA_IMAGE_DATASETS}
        unclassified_dataset_foods = 0
        for food in set(graph.subjects(RDF.type, ORKG_USDA_IRI)):
            evidence = " ".join(
                [
                    *(str(label) for label in graph.objects(food, RDFS.label)),
                    *(str(image) for image in graph.objects(food, ORKG_FOOD_IMAGE_IRI)),
                ]
            ).casefold()
            dataset_key = next(
                (key for key in TSOTSA_IMAGE_DATASETS if key in evidence),
                None,
            )
            if dataset_key is None:
                unclassified_dataset_foods += 1
                continue
            dataset, dataset_label = TSOTSA_IMAGE_DATASETS[dataset_key]
            graph.add((dataset, RDF.type, prov_entity))
            graph.add((dataset, RDFS.label, Literal(dataset_label)))
            food_links.add((food, provenance_predicate, dataset))
            dataset_counts[dataset_key] += 1
            for predicate in (
                ORKG_FOOD_COMPONENT_RELATION_IRI,
                ORKG_HAS_INGREDIENT_IRI,
            ):
                for child in graph.objects(food, predicate):
                    if isinstance(child, URIRef):
                        child_links.add((child, provenance_predicate, dataset))

        for triple in food_links | child_links:
            graph.add(triple)
        return {
            "food_provenance_links": len(food_links),
            "child_provenance_links": len(child_links),
            "fao_west_africa_foods": len(fao_foods),
            "image_dataset_foods": dataset_counts,
            "unclassified_image_dataset_foods": unclassified_dataset_foods,
        }

    @staticmethod
    def normalize_template_values(graph: Graph) -> dict[str, object]:
        """Apply reproducible template normalization to an enriched graph.

        Args:
            graph: Final graph layer to normalize in place.

        Returns:
            Combined counters for names, quantities, and provenance links.
        """
        return {
            **RetrieveService.normalize_food_name_values(graph),
            **RetrieveService.normalize_quantity_values(graph),
            **RetrieveService.add_entity_provenance(graph),
        }

    def build_food_resources_pattern(self, class_ids: list[str] | None = None) -> str:
        """Build the SPARQL pattern that selects exported food resources."""
        if class_ids is None:
            groups = self.food_selection_groups
        else:
            groups = class_ids

        branches = []
        if "food_hierarchy" in groups:
            branches.append("""
                {
                    ?foodClass rdfs:subClassOf* orkgc:C34019 .
                    ?food rdf:type ?foodClass .
                }
            """)
        if "all_food" in groups:
            branches.append("""
                {
                    ?food rdf:type orkgc:C34019 .
                    BIND(orkgc:C34019 AS ?foodClass)
                }
            """)
        if "contribution_food" in groups or "food_contribution" in groups:
            branches.append("""
                {
                    ?food rdf:type orkgc:C34019 .
                    ?food rdf:type orkgc:Contribution .
                    BIND(orkgc:C34019 AS ?foodClass)
                }
            """)
        if "usda" in groups:
            branches.append("""
                {
                    ?food rdf:type orkgc:C123036 .
                    BIND(orkgc:C123036 AS ?foodClass)
                }
            """)
        if "usda_food" in groups:
            branches.append("""
                {
                    ?food rdf:type orkgc:C34019 .
                    ?food rdf:type orkgc:C123036 .
                    BIND(orkgc:C34019 AS ?foodClass)
                }
            """)
        if "usda_raw_food" in groups:
            branches.append("""
                {
                    ?food rdf:type orkgc:C77009 .
                    ?food rdf:type orkgc:C123036 .
                    BIND(orkgc:C77009 AS ?foodClass)
                }
            """)
        if "raw_food" in groups:
            branches.append("""
                {
                    ?food rdf:type orkgc:C77009 .
                    BIND(orkgc:C77009 AS ?foodClass)
                }
            """)
        if "fao_west_africa" in groups:
            branches.append("""
                {
                    ?food rdf:type orkgc:C133000 .
                    BIND(orkgc:C133000 AS ?foodClass)
                }
            """)
        return "\nUNION\n".join(branches)

    def build_food_values_pattern(self, food_iris: list[str]) -> str:
        """Build a SPARQL VALUES block for an explicit list of food resource IRIs."""
        values = "\n".join(f"<{food_iri}>" for food_iri in food_iris)
        return f"""
            VALUES ?food {{
                {values}
            }}
        """

    def get_food_resource_iris(self, selection_group: str) -> list[str]:
        """Fetch and cache selected food resource IRIs for one selection group."""
        if selection_group in self._food_resource_iris_by_group:
            return self._food_resource_iris_by_group[selection_group]

        query = f"""
            {self.build_prefixes()}
            SELECT DISTINCT ?food
            WHERE {{
                {self.build_food_resources_pattern([selection_group])}
            }}
            ORDER BY ?food
        """
        result = self.client.query(query)
        food_iris = [
            binding["food"]["value"]
            for binding in result["results"]["bindings"]
        ]
        self._food_resource_iris_by_group[selection_group] = food_iris
        return food_iris

    def iter_food_resource_batches(self, selection_group: str, batch_size: int = FOOD_RESOURCE_BATCH_SIZE):
        """Yield selected food resource IRIs in batches to avoid endpoint timeouts."""
        food_iris = self.get_food_resource_iris(selection_group)
        for index in range(0, len(food_iris), batch_size):
            yield food_iris[index:index + batch_size]

    def get_food_class_ids(self) -> list[str]:
        """Fetch and cache ORKG class IDs under the Food class hierarchy."""
        if self._food_class_ids is not None:
            return self._food_class_ids

        query = f"""
            {self.build_prefixes()}
            SELECT DISTINCT ?class
            WHERE {{
                ?class rdfs:subClassOf* orkgc:C34019 .
                FILTER(STRSTARTS(STR(?class), "{ORKG_CLASS_PREFIX}"))
            }}
            ORDER BY ?class
        """
        result = self.client.query(query)
        self._food_class_ids = [
            binding["class"]["value"].removeprefix(ORKG_CLASS_PREFIX)
            for binding in result["results"]["bindings"]
        ]
        return self._food_class_ids

    def build_prefixes(self) -> str:
        """Return SPARQL prefixes shared by generated queries."""
        return """
            PREFIX orkgc: <http://orkg.org/orkg/class/>
            PREFIX orkgp: <http://orkg.org/orkg/predicate/>
            PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            PREFIX owl: <http://www.w3.org/2002/07/owl#>
            PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
            PREFIX sh: <http://www.w3.org/ns/shacl#>
            PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
            PREFIX dcterms: <http://purl.org/dc/terms/>
            PREFIX prov: <http://www.w3.org/ns/prov#>
        """

    def build_label_pattern(self, resource: str, label: str) -> str:
        """Build an optional SPARQL label lookup for RDFS and SKOS labels."""
        return f"""
            OPTIONAL {{
                {resource} rdfs:label ?{label}RdfsLabel .
            }}
            OPTIONAL {{
                {resource} skos:prefLabel ?{label}SkosLabel .
            }}
            BIND(COALESCE(?{label}RdfsLabel, ?{label}SkosLabel) AS ?{label})
        """

    def build_property_declaration_pattern(self, predicate: str, obj: str, label: str, property_type: str) -> str:
        """Build a SPARQL fragment that infers property type from object shape."""
        return f"""
            OPTIONAL {{
                FILTER(STRSTARTS(STR({predicate}), "{ORKG_PREDICATE_PREFIX}"))
                BIND(IF(isLiteral({obj}), owl:DatatypeProperty, owl:ObjectProperty) AS ?{property_type})
                {self.build_label_pattern(predicate, label)}
            }}
        """

    def build_property_schema_query(self) -> str:
        """Build generated domain/range axioms for core TSOTSA food properties."""
        def optional_class(value: URIRef) -> str:
            """Return a SPARQL VALUES cell only for ORKG class IRIs."""
            return f"<{value}>" if str(value).startswith(ORKG_CLASS_PREFIX) else "UNDEF"

        values_block = "\n".join(
            (
                f"(<{item['predicate']}> <{item['domain']}> <{item['range']}> "
                f"{optional_class(item['range'])} "
                f"{json.dumps(item['domain_label'])} {json.dumps(item['range_label'])})"
            )
            for item in PROPERTY_SCHEMA
        )
        return f"""
            {self.build_prefixes()}
            CONSTRUCT {{
                ?predicate rdfs:domain ?domain ;
                    rdfs:range ?range .
                ?domain rdf:type owl:Class ;
                    rdfs:label ?domainLabel .
                ?rangeClass rdf:type owl:Class .
                ?range rdfs:label ?rangeLabel .
            }}
            WHERE {{
                VALUES (?predicate ?domain ?range ?rangeClass ?domainLabel ?rangeLabel) {{
                    {values_block}
                }}
            }}
        """

    def build_template_constraints_query(self) -> str:
        """Build generated SHACL constraints mirroring ORKG food templates."""
        def optional_iri(value: URIRef | None) -> str:
            """Return a SPARQL VALUES cell for an optional IRI."""
            return f"<{value}>" if value is not None else "UNDEF"

        def optional_count(value: int | None) -> str:
            """Return a SPARQL VALUES cell for an optional integer cardinality."""
            return str(value) if value is not None else "UNDEF"

        values_block = "\n".join(
            (
                f"(<{TSOTSA_SHAPE_PREFIX}{item['shape']}> "
                f"<{TSOTSA_SHAPE_PREFIX}{item['property_shape']}> "
                f"<{item['target_class']}> "
                f"<{item['predicate']}> "
                f"{optional_iri(item['value'] if item['value_kind'] == 'class' else None)} "
                f"{optional_iri(item['value'] if item['value_kind'] == 'datatype' else None)} "
                f"{optional_iri(item['value'] if item['value_kind'] == 'node' else None)} "
                f"{item['min_count']} "
                f"{optional_count(item['max_count'])} "
                f"{json.dumps(item['target_label'])} "
                f"{json.dumps(item['predicate_label'])} "
                f"{json.dumps(item['value_label'])})"
            )
            for item in TEMPLATE_CONSTRAINTS
        )
        return f"""
            {self.build_prefixes()}
            CONSTRUCT {{
                ?nodeShape rdf:type sh:NodeShape ;
                    rdfs:label ?targetLabel ;
                    sh:targetClass ?targetClass ;
                    sh:property ?propertyShape .
                ?propertyShape rdf:type sh:PropertyShape ;
                    rdfs:label ?predicateLabel ;
                    sh:path ?predicate ;
                    sh:minCount ?minCount .
                ?propertyShape sh:maxCount ?maxCount .
                ?propertyShape sh:class ?valueClass .
                ?propertyShape sh:datatype ?datatype .
                ?propertyShape sh:nodeKind ?nodeKind .
                ?targetClass rdf:type owl:Class ;
                    rdfs:label ?targetLabel .
                ?valueClass rdf:type owl:Class ;
                    rdfs:label ?valueLabel .
                ?predicate rdfs:label ?predicateLabel .
            }}
            WHERE {{
                VALUES (
                    ?nodeShape
                    ?propertyShape
                    ?targetClass
                    ?predicate
                    ?valueClass
                    ?datatype
                    ?nodeKind
                    ?minCount
                    ?maxCount
                    ?targetLabel
                    ?predicateLabel
                    ?valueLabel
                ) {{
                    {values_block}
                }}
            }}
        """

    def build_local_constraints_query(self) -> str:
        """Build TSOTSA-added OWL constraints for graph quality."""
        rows = []
        for constraint in LOCAL_CLASS_CONSTRAINTS:
            classes = constraint["classes"]
            for left_index, left_class in enumerate(classes):
                for right_class in classes[left_index + 1:]:
                    rows.append(f"(<{left_class}> <{right_class}>)")
        values_block = "\n".join(rows)
        return f"""
            {self.build_prefixes()}
            CONSTRUCT {{
                ?leftClass owl:disjointWith ?rightClass .
            }}
            WHERE {{
                VALUES (?leftClass ?rightClass) {{
                    {values_block}
                }}
            }}
        """

    def extract_entities_from_ntriples(self, ntriples_content: str) -> tuple[set[str], dict[str, set[str]]]:
        """Extract used classes and predicate types from N-Triples content."""
        classes: set[str] = set()
        predicates: dict[str, set[str]] = {}

        triple_pattern = re.compile(r"^<([^>]+)>\s+<([^>]+)>\s+(.+)\s+\.$")
        for line in ntriples_content.splitlines():
            match = triple_pattern.match(line.strip())
            if match is None:
                continue

            _, predicate, obj = match.groups()
            if predicate == RDF_TYPE_IRI and obj.startswith("<") and obj.endswith(">"):
                class_iri = obj[1:-1]
                if class_iri.startswith(ORKG_CLASS_PREFIX):
                    classes.add(class_iri)

            if predicate.startswith(ORKG_PREDICATE_PREFIX):
                property_types = predicates.setdefault(predicate, set())
                if obj.startswith("<"):
                    property_types.add(OWL_OBJECT_PROPERTY_IRI)
                else:
                    property_types.add(OWL_DATATYPE_PROPERTY_IRI)

        return classes, predicates

    def select_property_declaration_type(self, property_types: set[str]) -> str:
        """Select one non-punning RDF/OWL property declaration type."""
        if len(property_types) == 1:
            return next(iter(property_types))
        return RDF_PROPERTY_IRI

    def build_values_label_query(self, values: list[tuple[str, str]]) -> str:
        """Build a label enrichment query for classes and properties."""
        values_block = "\n".join(
            f"(<{entity_iri}> <{type_iri}>)"
            for entity_iri, type_iri in values
        )
        return f"""
            {self.build_prefixes()}
            CONSTRUCT {{
                ?entity rdf:type ?entityType ;
                    rdfs:label ?entityLabel .
                ?entity rdfs:subClassOf ?parentClass .
                ?parentClass rdf:type owl:Class ;
                    rdfs:label ?parentClassLabel .
            }}
            WHERE {{
                VALUES (?entity ?entityType) {{
                    {values_block}
                }}
                OPTIONAL {{
                    ?entity rdfs:label ?entityRdfsLabel .
                }}
                OPTIONAL {{
                    ?entity skos:prefLabel ?entitySkosLabel .
                }}
                BIND(COALESCE(?entityRdfsLabel, ?entitySkosLabel) AS ?entityLabel)

                OPTIONAL {{
                    ?entity rdfs:subClassOf ?parentClass .
                    OPTIONAL {{
                        ?parentClass rdfs:label ?parentClassRdfsLabel .
                    }}
                    OPTIONAL {{
                        ?parentClass skos:prefLabel ?parentClassSkosLabel .
                    }}
                    BIND(COALESCE(?parentClassRdfsLabel, ?parentClassSkosLabel) AS ?parentClassLabel)
                }}
            }}
        """

    def build_label_queries_from_ntriples(self, ntriples_content: str, batch_size: int = 100) -> list[str]:
        """Build batched label enrichment queries from exported N-Triples."""
        classes, predicates = self.extract_entities_from_ntriples(ntriples_content)
        values = [(class_iri, OWL_CLASS_IRI) for class_iri in sorted(classes)]
        for predicate_iri, property_types in sorted(predicates.items()):
            values.append((predicate_iri, self.select_property_declaration_type(property_types)))

        return [
            self.build_values_label_query(values[index:index + batch_size])
            for index in range(0, len(values), batch_size)
        ]

    def build_source_context_query(self, food_pattern: str) -> str:
        """Build a query for incoming article and dataset provenance links.

        Args:
            food_pattern: SPARQL pattern selecting the food resources in scope.

        Returns:
            CONSTRUCT query preserving source-to-food links and source identity.
        """
        source_predicates = " ".join(
            f"<{predicate}>" for predicate in ORKG_SOURCE_RELATION_IRIS
        )
        return f"""
            {self.build_prefixes()}
            CONSTRUCT {{
                ?source ?sourcePredicate ?food .
                ?source rdf:type ?sourceType ;
                    rdfs:label ?sourceLabel .
                ?sourcePredicate rdf:type ?sourcePredicateType ;
                    rdfs:label ?sourcePredicateLabel .
            }}
            WHERE {{
                {{
                    SELECT DISTINCT ?food
                    WHERE {{
                        {food_pattern}
                    }}
                }}
                VALUES ?sourcePredicate {{ {source_predicates} }}
                ?source ?sourcePredicate ?food .
                OPTIONAL {{ ?source rdf:type ?sourceType . }}
                OPTIONAL {{
                    ?source rdfs:label ?sourceRdfsLabel .
                }}
                OPTIONAL {{
                    ?source skos:prefLabel ?sourceSkosLabel .
                }}
                BIND(COALESCE(?sourceRdfsLabel, ?sourceSkosLabel) AS ?sourceLabel)
                OPTIONAL {{ ?sourcePredicate rdf:type ?sourcePredicateType . }}
                OPTIONAL {{
                    ?sourcePredicate rdfs:label ?sourcePredicateRdfsLabel .
                }}
                OPTIONAL {{
                    ?sourcePredicate skos:prefLabel ?sourcePredicateSkosLabel .
                }}
                BIND(
                    COALESCE(?sourcePredicateRdfsLabel, ?sourcePredicateSkosLabel)
                    AS ?sourcePredicateLabel
                )
            }}
        """

    def build_food_graph_queries(
        self,
        food_class_ids: list[str] | None = None,
        food_iris: list[str] | None = None,
    ) -> list[str]:
        """Build the SPARQL CONSTRUCT query set for the TSOTSA Food KG export."""
        if food_iris is None:
            food_pattern = self.build_food_resources_pattern(food_class_ids)
        else:
            food_pattern = self.build_food_values_pattern(food_iris)
        prefixes = self.build_prefixes()
        resource_filter = f'FILTER(STRSTARTS(STR(?linkedResource), "{ORKG_RESOURCE_PREFIX}"))'
        ontology_class_patterns = "\nUNION\n".join(
            f"{{ ?ontologyClass rdfs:subClassOf* orkgc:{class_id} . }}"
            for class_id in self.ontology_root_classes
        )

        ontology_query = f"""
            {prefixes}
            CONSTRUCT {{
                <{TSOTSA_GRAPH_IRI}> rdf:type owl:Ontology ;
                    rdfs:label "TSOTSA Food Knowledge Graph" ;
                    dcterms:source <https://orkg.org/triplestore> ;
                    prov:wasDerivedFrom <https://orkg.org/> .
            }}
            WHERE {{}}
        """

        food_query = f"""
            {prefixes}
            CONSTRUCT {{
                ?food rdf:type owl:NamedIndividual ;
                    ?foodPredicate ?foodObject .
            }}
            WHERE {{
                {{
                    SELECT DISTINCT ?food
                    WHERE {{
                        {food_pattern}
                    }}
                }}
                ?food ?foodPredicate ?foodObject .
            }}
        """

        linked_query = f"""
            {prefixes}
            CONSTRUCT {{
                ?linkedResource rdf:type owl:NamedIndividual ;
                    ?linkedPredicate ?linkedObject .
            }}
            WHERE {{
                {{
                    SELECT DISTINCT ?linkedResource
                    WHERE {{
                        {food_pattern}
                        ?food ?foodPredicate ?linkedResource .
                        FILTER(isIRI(?linkedResource))
                        {resource_filter}
                    }}
                }}
                ?linkedResource ?linkedPredicate ?linkedObject .
            }}
        """

        nested_linked_query = f"""
            {prefixes}
            CONSTRUCT {{
                ?nestedResource rdf:type owl:NamedIndividual ;
                    ?nestedPredicate ?nestedObject .
            }}
            WHERE {{
                {{
                    SELECT DISTINCT ?nestedResource
                    WHERE {{
                        {food_pattern}
                        ?food ?foodPredicate ?linkedResource .
                        FILTER(isIRI(?linkedResource))
                        {resource_filter}
                        ?linkedResource ?linkedPredicate ?nestedResource .
                        FILTER(isIRI(?nestedResource))
                        FILTER(STRSTARTS(STR(?nestedResource), "{ORKG_RESOURCE_PREFIX}"))
                    }}
                }}
                ?nestedResource ?nestedPredicate ?nestedObject .
            }}
        """

        component_unit_query = f"""
            {prefixes}
            CONSTRUCT {{
                ?unitResource rdf:type owl:NamedIndividual ;
                    rdfs:label ?unitLabel .
            }}
            WHERE {{
                {{
                    SELECT DISTINCT ?unitResource
                    WHERE {{
                        {food_pattern}
                        ?food orkgp:P62073 ?component .
                        ?component orkgp:P5086 ?componentValue .
                        FILTER(isIRI(?componentValue))
                        FILTER(STRSTARTS(STR(?componentValue), "{ORKG_RESOURCE_PREFIX}"))
                        ?componentValue orkgp:P45076 ?unitResource .
                        FILTER(isIRI(?unitResource))
                        FILTER(STRSTARTS(STR(?unitResource), "{ORKG_RESOURCE_PREFIX}"))
                    }}
                }}
                {self.build_label_pattern("?unitResource", "unitLabel")}
            }}
        """

        class_hierarchy_query = f"""
            {prefixes}
            CONSTRUCT {{
                ?ontologyClass rdf:type owl:Class ;
                    rdfs:label ?classLabel .
                ?ontologyClass rdfs:subClassOf ?parentClass .
                ?parentClass rdf:type owl:Class ;
                    rdfs:label ?parentClassLabel .
            }}
            WHERE {{
                {{
                    SELECT DISTINCT ?ontologyClass
                    WHERE {{
                        {ontology_class_patterns}
                    }}
                }}
                {self.build_label_pattern("?ontologyClass", "classLabel")}
                OPTIONAL {{
                    ?ontologyClass rdfs:subClassOf ?parentClass .
                    FILTER(STRSTARTS(STR(?parentClass), "{ORKG_CLASS_PREFIX}"))
                    {self.build_label_pattern("?parentClass", "parentClassLabel")}
                }}
            }}
        """

        used_classes_query = f"""
            {prefixes}
            CONSTRUCT {{
                ?usedClass rdf:type owl:Class ;
                    rdfs:label ?usedClassLabel .
                ?usedClass rdfs:subClassOf ?usedParentClass .
                ?usedParentClass rdf:type owl:Class ;
                    rdfs:label ?usedParentClassLabel .
            }}
            WHERE {{
                {{
                    SELECT DISTINCT ?usedClass
                    WHERE {{
                        {{
                            {food_pattern}
                            ?food rdf:type ?usedClass .
                        }}
                        UNION
                        {{
                            {food_pattern}
                            ?food ?foodPredicate ?linkedResource .
                            FILTER(isIRI(?linkedResource))
                            {resource_filter}
                            ?linkedResource rdf:type ?usedClass .
                        }}
                        FILTER(isIRI(?usedClass))
                    }}
                }}
                {self.build_label_pattern("?usedClass", "usedClassLabel")}
                OPTIONAL {{
                    ?usedClass rdfs:subClassOf ?usedParentClass .
                    {self.build_label_pattern("?usedParentClass", "usedParentClassLabel")}
                }}
            }}
        """

        property_declarations_query = f"""
            {prefixes}
            CONSTRUCT {{
                ?usedPredicate rdf:type ?usedPredicateType ;
                    rdfs:label ?usedPredicateLabel .
            }}
            WHERE {{
                {{
                    SELECT DISTINCT ?usedPredicate ?usedPredicateType
                    WHERE {{
                        {{
                            SELECT
                                ?usedPredicate
                                (SUM(IF(isLiteral(?object), 1, 0)) AS ?literalObjectCount)
                                (SUM(IF(isIRI(?object) || isBlank(?object), 1, 0)) AS ?resourceObjectCount)
                            WHERE {{
                                {{
                                    {food_pattern}
                                    ?food ?usedPredicate ?object .
                                }}
                                UNION
                                {{
                                    {food_pattern}
                                    ?food ?foodPredicate ?linkedResource .
                                    FILTER(isIRI(?linkedResource))
                                    {resource_filter}
                                    ?linkedResource ?usedPredicate ?object .
                                }}
                                FILTER(STRSTARTS(STR(?usedPredicate), "{ORKG_PREDICATE_PREFIX}"))
                            }}
                            GROUP BY ?usedPredicate
                        }}
                        BIND(
                            IF(
                                ?literalObjectCount > 0 && ?resourceObjectCount > 0,
                                rdf:Property,
                                IF(?literalObjectCount > 0, owl:DatatypeProperty, owl:ObjectProperty)
                            )
                            AS ?usedPredicateType
                        )
                    }}
                }}
                {self.build_label_pattern("?usedPredicate", "usedPredicateLabel")}
            }}
        """

        return [
            ontology_query,
            self.build_source_context_query(food_pattern),
            self.build_property_schema_query(),
            self.build_template_constraints_query(),
            self.build_local_constraints_query(),
            food_query,
            linked_query,
            nested_linked_query,
            component_unit_query,
            class_hierarchy_query,
            used_classes_query,
            property_declarations_query,
        ]

    def build_food_graph_query(self) -> str:
        """Return all Food KG CONSTRUCT queries joined into one text block."""
        return "\n\n".join(self.build_food_graph_queries())

    def build_orkg_source_graph_queries(
        self,
        food_class_ids: list[str] | None = None,
        food_iris: list[str] | None = None,
    ) -> list[str]:
        """Build source-only ORKG CONSTRUCT queries without generated enrichment."""
        if food_iris is None:
            food_pattern = self.build_food_resources_pattern(food_class_ids)
        else:
            food_pattern = self.build_food_values_pattern(food_iris)
        prefixes = self.build_prefixes()
        resource_filter = f'FILTER(STRSTARTS(STR(?linkedResource), "{ORKG_RESOURCE_PREFIX}"))'
        ontology_class_patterns = "\nUNION\n".join(
            f"{{ ?ontologyClass rdfs:subClassOf* orkgc:{class_id} . }}"
            for class_id in self.ontology_root_classes
        )

        food_query = f"""
            {prefixes}
            CONSTRUCT {{
                ?food ?foodPredicate ?foodObject .
            }}
            WHERE {{
                {{
                    SELECT DISTINCT ?food
                    WHERE {{
                        {food_pattern}
                    }}
                }}
                ?food ?foodPredicate ?foodObject .
            }}
        """

        linked_query = f"""
            {prefixes}
            CONSTRUCT {{
                ?linkedResource ?linkedPredicate ?linkedObject .
            }}
            WHERE {{
                {{
                    SELECT DISTINCT ?linkedResource
                    WHERE {{
                        {food_pattern}
                        ?food ?foodPredicate ?linkedResource .
                        FILTER(isIRI(?linkedResource))
                        {resource_filter}
                    }}
                }}
                ?linkedResource ?linkedPredicate ?linkedObject .
            }}
        """

        nested_linked_query = f"""
            {prefixes}
            CONSTRUCT {{
                ?nestedResource ?nestedPredicate ?nestedObject .
            }}
            WHERE {{
                {{
                    SELECT DISTINCT ?nestedResource
                    WHERE {{
                        {food_pattern}
                        ?food ?foodPredicate ?linkedResource .
                        FILTER(isIRI(?linkedResource))
                        {resource_filter}
                        ?linkedResource ?linkedPredicate ?nestedResource .
                        FILTER(isIRI(?nestedResource))
                        FILTER(STRSTARTS(STR(?nestedResource), "{ORKG_RESOURCE_PREFIX}"))
                    }}
                }}
                ?nestedResource ?nestedPredicate ?nestedObject .
            }}
        """

        component_unit_query = f"""
            {prefixes}
            CONSTRUCT {{
                ?unitResource ?unitPredicate ?unitObject .
            }}
            WHERE {{
                {{
                    SELECT DISTINCT ?unitResource
                    WHERE {{
                        {food_pattern}
                        ?food orkgp:P62073 ?component .
                        ?component orkgp:P5086 ?componentValue .
                        FILTER(isIRI(?componentValue))
                        FILTER(STRSTARTS(STR(?componentValue), "{ORKG_RESOURCE_PREFIX}"))
                        ?componentValue orkgp:P45076 ?unitResource .
                        FILTER(isIRI(?unitResource))
                        FILTER(STRSTARTS(STR(?unitResource), "{ORKG_RESOURCE_PREFIX}"))
                    }}
                }}
                ?unitResource ?unitPredicate ?unitObject .
            }}
        """

        class_hierarchy_query = f"""
            {prefixes}
            CONSTRUCT {{
                ?ontologyClass ?classPredicate ?classObject .
                ?parentClass ?parentPredicate ?parentObject .
            }}
            WHERE {{
                {{
                    SELECT DISTINCT ?ontologyClass ?parentClass
                    WHERE {{
                        {ontology_class_patterns}
                        OPTIONAL {{
                            ?ontologyClass rdfs:subClassOf ?parentClass .
                            FILTER(STRSTARTS(STR(?parentClass), "{ORKG_CLASS_PREFIX}"))
                        }}
                    }}
                }}
                ?ontologyClass ?classPredicate ?classObject .
                OPTIONAL {{
                    ?parentClass ?parentPredicate ?parentObject .
                }}
            }}
        """

        return [
            self.build_source_context_query(food_pattern),
            food_query,
            linked_query,
            nested_linked_query,
            component_unit_query,
            class_hierarchy_query,
        ]

    def build_orkg_source_export_queries(self) -> list[str]:
        """Build a batched source-only ORKG export plan."""
        queries = self.build_orkg_source_graph_queries()
        export_queries = []
        selection_counts = {}
        for selection_group in self.food_selection_groups:
            group_food_iris = self.get_food_resource_iris(selection_group)
            selection_counts[selection_group] = len(group_food_iris)
            for index in range(0, len(group_food_iris), FOOD_RESOURCE_BATCH_SIZE):
                food_iris = group_food_iris[index:index + FOOD_RESOURCE_BATCH_SIZE]
                batch_queries = self.build_orkg_source_graph_queries(food_iris=food_iris)
                export_queries.extend(batch_queries[:5])

        if not any(selection_counts.values()):
            counts = ", ".join(
                f"{selection_group}={count}"
                for selection_group, count in selection_counts.items()
            )
            raise RuntimeError(
                "No ORKG food resources were selected for export. "
                f"Selection counts: {counts}. "
                "Aborting to avoid publishing an empty source graph."
            )

        export_queries.append(queries[5])
        return export_queries

    def build_export_base_queries(self) -> list[str]:
        """Build the base query plan executed before label enrichment."""
        queries = self.build_food_graph_queries()
        base_queries = [queries[0], queries[2], queries[3], queries[4]]
        selection_counts = {}
        for selection_group in self.food_selection_groups:
            group_food_iris = self.get_food_resource_iris(selection_group)
            selection_counts[selection_group] = len(group_food_iris)
            for index in range(0, len(group_food_iris), FOOD_RESOURCE_BATCH_SIZE):
                food_iris = group_food_iris[index:index + FOOD_RESOURCE_BATCH_SIZE]
                class_queries = self.build_food_graph_queries(food_iris=food_iris)
                base_queries.extend(
                    [
                        class_queries[1],
                        class_queries[5],
                        class_queries[6],
                        class_queries[7],
                        class_queries[8],
                    ]
                )

        if not any(selection_counts.values()):
            counts = ", ".join(
                f"{selection_group}={count}"
                for selection_group, count in selection_counts.items()
            )
            raise RuntimeError(
                "No ORKG food resources were selected for export. "
                f"Selection counts: {counts}. "
                "Aborting to avoid publishing a schema-only graph."
            )

        base_queries.append(queries[9])
        return base_queries

    def build_export_query_plan(self) -> tuple[list[str], str, list[str]]:
        """Run base queries and derive label enrichment queries from the snapshot."""
        base_queries = self.build_export_base_queries()
        base_documents = [
            self.client.query_raw(query, accept="application/n-triples")
            for query in base_queries
        ]
        base_content = "\n\n".join(base_documents)
        label_queries = self.build_label_queries_from_ntriples(base_content)
        return base_queries, base_content, label_queries

    def write_query_documents(
        self,
        queries: list[str],
        output_file: str | Path,
        rdf_format: str,
        progress: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Execute CONSTRUCT queries and write them in the requested RDF format.

        Args:
            queries: Ordered SPARQL CONSTRUCT queries to execute.
            output_file: Destination path, with an optional inferred extension.
            rdf_format: Supported RDF serialization name.
            progress: Optional callback receiving completed and total queries.

        Returns:
            Path to the serialized union of all query results.
        """
        format_config = RDF_FORMATS.get(rdf_format.lower())
        if format_config is None:
            supported_formats = ", ".join(sorted(RDF_FORMATS))
            raise ValueError(f"Unsupported RDF format '{rdf_format}'. Use one of: {supported_formats}")

        output_path = Path(output_file)
        if output_path.suffix == "":
            output_path = output_path.with_suffix(format_config["extension"])

        def fetch_documents(accept: str) -> list[str]:
            """Execute every query with one media type and report progress."""
            documents = []
            total = len(queries)
            for completed, query in enumerate(queries, start=1):
                documents.append(self.client.query_raw(query, accept=accept))
                if progress is not None:
                    progress(completed, total)
            return documents

        if rdf_format.lower() in {"ttl", "turtle", "nt"}:
            documents = fetch_documents("application/n-triples")
            graph = Graph()
            graph.parse(data="\n\n".join(documents), format="nt")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if rdf_format.lower() == "nt":
                graph.serialize(destination=output_path, format="nt")
            else:
                graph.serialize(destination=output_path, format="turtle")
            return output_path

        if rdf_format.lower() in {"rdf", "rdfxml", "xml", "owl"}:
            rdf_documents = fetch_documents("application/rdf+xml")
            rdf_content = merge_rdf_xml_documents(rdf_documents)
        elif rdf_format.lower() == "jsonld":
            rdf_documents = fetch_documents("application/ld+json")
            rdf_content = merge_jsonld_documents(rdf_documents)
        else:
            rdf_documents = fetch_documents(format_config["accept"])
            rdf_content = "\n\n".join(rdf_documents)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rdf_content, encoding="utf-8")
        return output_path

    def export_orkg_source_graph(
        self,
        output_file: str | Path = DEFAULT_OUTPUT_FILE,
        rdf_format: str = "ttl",
    ) -> Path:
        """Download the source ORKG subgraph without generated enrichment."""
        return self.write_query_documents(
            queries=self.build_orkg_source_export_queries(),
            output_file=output_file,
            rdf_format=rdf_format,
        )

    def export_orkg_provenance_for_snapshot(
        self,
        snapshot_file: str | Path,
        output_file: str | Path,
        rdf_format: str = "ttl",
        progress: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Export incoming ORKG source links for foods in a frozen snapshot.

        Args:
            snapshot_file: Existing RDF graph whose food IRIs define the scope.
            output_file: Destination for the provenance-only RDF supplement.
            rdf_format: Supported output serialization name.
            progress: Optional callback receiving completed and total batches.

        Returns:
            Path to the generated provenance supplement.
        """
        snapshot_path = Path(snapshot_file)
        graph = Graph()
        graph.parse(snapshot_path)
        food_iris = sorted(map(str, self.get_selected_food_resources(graph)))
        if not food_iris:
            raise RuntimeError(
                f"No selected food resources found in snapshot {snapshot_path}."
            )
        queries = []
        for index in range(0, len(food_iris), FOOD_RESOURCE_BATCH_SIZE):
            batch = food_iris[index:index + FOOD_RESOURCE_BATCH_SIZE]
            food_pattern = self.build_food_values_pattern(batch)
            queries.append(self.build_source_context_query(food_pattern))
        return self.write_query_documents(
            queries=queries,
            output_file=output_file,
            rdf_format=rdf_format,
            progress=progress,
        )

    def build_food_graph_query_old(self) -> str:
        """Return the legacy monolithic Food KG CONSTRUCT query kept for reference."""
        classes = " ".join(f"orkgc:{class_id}" for class_id in self.ontology_root_classes)
        food_pattern = self.build_food_resources_pattern()
        return f"""
            PREFIX orkgc: <http://orkg.org/orkg/class/>
            PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            PREFIX owl: <http://www.w3.org/2002/07/owl#>
            PREFIX skos: <http://www.w3.org/2004/02/skos/core#>

            CONSTRUCT {{
                <http://orkg.org/orkg/resource/food-knowledge-graph-export> rdf:type owl:Ontology ;
                    rdfs:label "ORKG food knowledge graph export" .

                ?food rdf:type owl:NamedIndividual ;
                    rdfs:label ?foodLabel ;
                    ?foodPredicate ?foodObject .
                ?food ?foodPredicate ?foodObject .

                ?linkedResource rdf:type owl:NamedIndividual ;
                    rdfs:label ?linkedResourceLabel ;
                    ?linkedPredicate ?linkedObject .
                ?linkedResource ?linkedPredicate ?linkedObject .

                ?nestedResource rdf:type owl:NamedIndividual ;
                    rdfs:label ?nestedResourceLabel ;
                    ?nestedPredicate ?nestedObject .
                ?nestedResource ?nestedPredicate ?nestedObject .

                ?ontologyClass rdf:type owl:Class ;
                    rdfs:label ?classLabel ;
                    ?classPredicate ?classObject .
                ?ontologyClass rdfs:subClassOf ?parentClass .
                ?parentClass rdf:type owl:Class ;
                    rdfs:label ?parentClassLabel .

                ?usedClass rdf:type owl:Class ;
                    rdfs:label ?usedClassLabel .
                ?usedClass rdfs:subClassOf ?usedParentClass .
                ?usedParentClass rdf:type owl:Class ;
                    rdfs:label ?usedParentClassLabel .

                ?objectPredicate rdf:type owl:ObjectProperty ;
                    rdfs:label ?objectPredicateLabel .
                ?datatypePredicate rdf:type owl:DatatypeProperty ;
                    rdfs:label ?datatypePredicateLabel .
            }}
            WHERE {{
                {{
                    SELECT DISTINCT ?food ?foodLabel ?foodPredicate ?foodObject
                    WHERE {{
                        {food_pattern}
                        OPTIONAL {{
                            ?food rdfs:label ?foodRdfsLabel .
                        }}
                        OPTIONAL {{
                            ?food skos:prefLabel ?foodSkosLabel .
                        }}
                        BIND(COALESCE(?foodRdfsLabel, ?foodSkosLabel) AS ?foodLabel)
                        ?food ?foodPredicate ?foodObject .
                    }}
                }}
                UNION
                {{
                    SELECT DISTINCT ?linkedResource ?linkedResourceLabel ?linkedPredicate ?linkedObject
                    WHERE {{
                        {food_pattern}
                        ?food ?foodPredicate ?linkedResource .
                        FILTER(isIRI(?linkedResource) || isBlank(?linkedResource))
                        OPTIONAL {{
                            ?linkedResource rdfs:label ?linkedResourceRdfsLabel .
                        }}
                        OPTIONAL {{
                            ?linkedResource skos:prefLabel ?linkedResourceSkosLabel .
                        }}
                        BIND(COALESCE(?linkedResourceRdfsLabel, ?linkedResourceSkosLabel) AS ?linkedResourceLabel)
                        ?linkedResource ?linkedPredicate ?linkedObject .
                    }}
                }}
                UNION
                {{
                    SELECT DISTINCT ?nestedResource ?nestedResourceLabel ?nestedPredicate ?nestedObject
                    WHERE {{
                        {food_pattern}
                        ?food ?foodPredicate ?linkedResource .
                        FILTER(isIRI(?linkedResource) || isBlank(?linkedResource))
                        ?linkedResource ?linkedPredicate ?nestedResource .
                        FILTER(isIRI(?nestedResource) || isBlank(?nestedResource))
                        OPTIONAL {{
                            ?nestedResource rdfs:label ?nestedResourceRdfsLabel .
                        }}
                        OPTIONAL {{
                            ?nestedResource skos:prefLabel ?nestedResourceSkosLabel .
                        }}
                        BIND(COALESCE(?nestedResourceRdfsLabel, ?nestedResourceSkosLabel) AS ?nestedResourceLabel)
                        ?nestedResource ?nestedPredicate ?nestedObject .
                    }}
                }}
                UNION
                {{
                    SELECT DISTINCT ?ontologyClass ?classLabel ?classPredicate ?classObject ?parentClass ?parentClassLabel
                    WHERE {{
                        VALUES ?rootClass {{ {classes} }}
                        ?ontologyClass rdfs:subClassOf* ?rootClass .
                        OPTIONAL {{
                            ?ontologyClass rdfs:label ?classRdfsLabel .
                        }}
                        OPTIONAL {{
                            ?ontologyClass skos:prefLabel ?classSkosLabel .
                        }}
                        BIND(COALESCE(?classRdfsLabel, ?classSkosLabel) AS ?classLabel)
                        ?ontologyClass ?classPredicate ?classObject .
                        OPTIONAL {{
                            ?ontologyClass rdfs:subClassOf ?parentClass .
                            OPTIONAL {{
                                ?parentClass rdfs:label ?parentClassRdfsLabel .
                            }}
                            OPTIONAL {{
                                ?parentClass skos:prefLabel ?parentClassSkosLabel .
                            }}
                            BIND(COALESCE(?parentClassRdfsLabel, ?parentClassSkosLabel) AS ?parentClassLabel)
                        }}
                    }}
                }}
                UNION
                {{
                    SELECT DISTINCT ?usedClass ?usedClassLabel ?usedParentClass ?usedParentClassLabel
                    WHERE {{
                        {{
                            {food_pattern}
                            ?food rdf:type ?usedClass .
                        }}
                        UNION
                        {{
                            {food_pattern}
                            ?food ?foodPredicate ?linkedResource .
                            FILTER(isIRI(?linkedResource) || isBlank(?linkedResource))
                            ?linkedResource rdf:type ?usedClass .
                        }}
                        UNION
                        {{
                            {food_pattern}
                            ?food ?foodPredicate ?linkedResource .
                            FILTER(isIRI(?linkedResource) || isBlank(?linkedResource))
                            ?linkedResource ?linkedPredicate ?nestedResource .
                            FILTER(isIRI(?nestedResource) || isBlank(?nestedResource))
                            ?nestedResource rdf:type ?usedClass .
                        }}
                        FILTER(isIRI(?usedClass))
                        OPTIONAL {{
                            ?usedClass rdfs:label ?usedClassRdfsLabel .
                        }}
                        OPTIONAL {{
                            ?usedClass skos:prefLabel ?usedClassSkosLabel .
                        }}
                        BIND(COALESCE(?usedClassRdfsLabel, ?usedClassSkosLabel) AS ?usedClassLabel)
                        OPTIONAL {{
                            ?usedClass rdfs:subClassOf ?usedParentClass .
                            OPTIONAL {{
                                ?usedParentClass rdfs:label ?usedParentClassRdfsLabel .
                            }}
                            OPTIONAL {{
                                ?usedParentClass skos:prefLabel ?usedParentClassSkosLabel .
                            }}
                            BIND(COALESCE(?usedParentClassRdfsLabel, ?usedParentClassSkosLabel) AS ?usedParentClassLabel)
                        }}
                    }}
                }}
                UNION
                {{
                    SELECT DISTINCT ?objectPredicate ?objectPredicateLabel
                    WHERE {{
                        {{
                            {food_pattern}
                            ?food ?objectPredicate ?object .
                            FILTER(isIRI(?object) || isBlank(?object))
                        }}
                        UNION
                        {{
                            {food_pattern}
                            ?food ?foodPredicate ?linkedResource .
                            FILTER(isIRI(?linkedResource) || isBlank(?linkedResource))
                            ?linkedResource ?objectPredicate ?object .
                            FILTER(isIRI(?object) || isBlank(?object))
                        }}
                        UNION
                        {{
                            {food_pattern}
                            ?food ?foodPredicate ?linkedResource .
                            FILTER(isIRI(?linkedResource) || isBlank(?linkedResource))
                            ?linkedResource ?linkedPredicate ?nestedResource .
                            FILTER(isIRI(?nestedResource) || isBlank(?nestedResource))
                            ?nestedResource ?objectPredicate ?object .
                            FILTER(isIRI(?object) || isBlank(?object))
                        }}
                        FILTER(isIRI(?objectPredicate))
                        OPTIONAL {{
                            ?objectPredicate rdfs:label ?objectPredicateRdfsLabel .
                        }}
                        OPTIONAL {{
                            ?objectPredicate skos:prefLabel ?objectPredicateSkosLabel .
                        }}
                        BIND(COALESCE(?objectPredicateRdfsLabel, ?objectPredicateSkosLabel) AS ?objectPredicateLabel)
                    }}
                }}
                UNION
                {{
                    SELECT DISTINCT ?datatypePredicate ?datatypePredicateLabel
                    WHERE {{
                        {{
                            {food_pattern}
                            ?food ?datatypePredicate ?literal .
                            FILTER(isLiteral(?literal))
                        }}
                        UNION
                        {{
                            {food_pattern}
                            ?food ?foodPredicate ?linkedResource .
                            FILTER(isIRI(?linkedResource) || isBlank(?linkedResource))
                            ?linkedResource ?datatypePredicate ?literal .
                            FILTER(isLiteral(?literal))
                        }}
                        UNION
                        {{
                            {food_pattern}
                            ?food ?foodPredicate ?linkedResource .
                            FILTER(isIRI(?linkedResource) || isBlank(?linkedResource))
                            ?linkedResource ?linkedPredicate ?nestedResource .
                            FILTER(isIRI(?nestedResource) || isBlank(?nestedResource))
                            ?nestedResource ?datatypePredicate ?literal .
                            FILTER(isLiteral(?literal))
                        }}
                        FILTER(isIRI(?datatypePredicate))
                        OPTIONAL {{
                            ?datatypePredicate rdfs:label ?datatypePredicateRdfsLabel .
                        }}
                        OPTIONAL {{
                            ?datatypePredicate skos:prefLabel ?datatypePredicateSkosLabel .
                        }}
                        BIND(COALESCE(?datatypePredicateRdfsLabel, ?datatypePredicateSkosLabel) AS ?datatypePredicateLabel)
                    }}
                }}
            }}
        """

    def export_knowledge_graph(
        self,
        output_file: str | Path = DEFAULT_OUTPUT_FILE,
        rdf_format: str = "ttl",
    ) -> Path:
        """Download the food knowledge graph as RDF for tools like Protege."""
        format_config = RDF_FORMATS.get(rdf_format.lower())
        if format_config is None:
            supported_formats = ", ".join(sorted(RDF_FORMATS))
            raise ValueError(f"Unsupported RDF format '{rdf_format}'. Use one of: {supported_formats}")

        output_path = Path(output_file)
        if output_path.suffix == "":
            output_path = output_path.with_suffix(format_config["extension"])

        _, base_ntriples_content, label_queries = self.build_export_query_plan()
        label_documents = [
            self.client.query_raw(query, accept="application/n-triples")
            for query in label_queries
        ]
        graph = Graph()
        graph.parse(data="\n\n".join([base_ntriples_content, *label_documents]), format="nt")
        self.normalize_template_values(graph)
        self.normalize_owl_compatibility(graph)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        graph.serialize(destination=output_path, format=self.get_rdflib_format(rdf_format))
        return output_path

    def retrieve(self, sparql_query: str):
        """Run an arbitrary SPARQL query through the configured ORKG endpoint."""
        return self.client.query(sparql_query)


def main() -> None:
    """Parse command-line arguments and export the live Food KG dump."""
    parser = argparse.ArgumentParser(description="Download the ORKG food knowledge graph")
    parser.add_argument(
        "--format",
        default="ttl",
        choices=sorted(RDF_FORMATS),
        help="RDF output format",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file path",
    )
    parser.add_argument(
        "--source-only",
        action="store_true",
        help="Export only the source ORKG subgraph without generated enrichment.",
    )
    parser.add_argument(
        "--provenance-for",
        type=Path,
        help="Export only incoming ORKG provenance for foods in a frozen snapshot.",
    )
    args = parser.parse_args()

    format_config = RDF_FORMATS[args.format]
    if args.output:
        output_file = args.output
    elif args.provenance_for:
        output_file = DEFAULT_OUTPUT_FILE.with_name(
            f"food_graph.provenance.orkg{format_config['extension']}"
        )
    else:
        output_file = DEFAULT_OUTPUT_FILE.with_suffix(format_config["extension"])

    retrieve_service = RetrieveService()
    if args.provenance_for:
        output_path = retrieve_service.export_orkg_provenance_for_snapshot(
            snapshot_file=args.provenance_for,
            output_file=output_file,
            rdf_format=args.format,
            progress=lambda completed, total: print(
                f"[provenance] batch {completed}/{total}",
                flush=True,
            ),
        )
    elif args.source_only:
        output_path = retrieve_service.export_orkg_source_graph(
            output_file=output_file,
            rdf_format=args.format,
        )
    else:
        output_path = retrieve_service.export_knowledge_graph(
            output_file=output_file,
            rdf_format=args.format,
        )
    print(f"Knowledge graph exported to {output_path}")


if __name__ == "__main__":
    main()
