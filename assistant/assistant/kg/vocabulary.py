from rdflib import RDF, RDFS, URIRef


ORKG_CLASS_PREFIX = "http://orkg.org/orkg/class/"
ORKG_PREDICATE_PREFIX = "http://orkg.org/orkg/predicate/"
ORKG_RESOURCE_PREFIX = "http://orkg.org/orkg/resource/"

AFRICAN_COUNTRIES = frozenset(
    {
        "algeria", "angola", "benin", "botswana", "burkina faso",
        "burundi", "cabo verde", "cameroon", "central african republic",
        "chad", "comoros", "democratic republic of the congo", "djibouti",
        "egypt", "equatorial guinea", "eritrea", "eswatini", "ethiopia",
        "gabon", "gambia", "ghana", "guinea", "guinea-bissau",
        "ivory coast", "kenya", "lesotho", "liberia", "libya",
        "madagascar", "malawi", "mali", "mauritania", "mauritius",
        "morocco", "mozambique", "namibia", "niger", "nigeria",
        "republic of the congo", "rwanda", "sao tome and principe",
        "senegal", "seychelles", "sierra leone", "somalia", "south africa",
        "south sudan", "sudan", "tanzania", "togo", "tunisia", "uganda",
        "zambia", "zimbabwe",
    }
)

FOOD_CLASS = URIRef(f"{ORKG_CLASS_PREFIX}C34019")
CONTRIBUTION_CLASS = URIRef(f"{ORKG_CLASS_PREFIX}Contribution")
USDA_FOOD_CLASS = URIRef(f"{ORKG_CLASS_PREFIX}C123036")
RAW_FOOD_CLASS = URIRef(f"{ORKG_CLASS_PREFIX}C77009")
FOOD_INGREDIENT_CLASS = URIRef(f"{ORKG_CLASS_PREFIX}C77007")

COMMON_NAME_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P142024")
LOCAL_NAME_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P142020")
FOOD_TYPE_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P142021")
FOOD_FORM_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P142022")
SCIENTIFIC_NAME_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P142023")
DESCRIPTION_PREDICATES = (
    URIRef(f"{ORKG_PREDICATE_PREFIX}P20098"),
    URIRef(f"{ORKG_PREDICATE_PREFIX}description"),
)
FOOD_COMPONENT_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P62073")
FOOD_COMPONENT_NAME_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P62093")
FOOD_COMPONENT_VALUE_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P5086")
SAMPLE_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P20080")
QUANTITY_VALUE_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P45075")
QUANTITY_UNIT_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P45076")
HAS_INGREDIENT_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P6003")
FOOD_GROUP_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P62002")
EATEN_WITH_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P151019")
USDA_FOOD_INGREDIENT_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P183194")
GEOGRAPHICAL_AREA_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P135009")
FOOD_IMAGE_PREDICATE = URIRef(f"{ORKG_PREDICATE_PREFIX}P142026")
FAO_WEST_AFRICA_CLASS = URIRef(f"{ORKG_CLASS_PREFIX}C133000")
VALUE_STATUS_PREDICATE = URIRef("https://tsotsa.org/predicate/value-status")


def local_id(iri: str) -> str:
    """Return the terminal path segment of an IRI."""
    return iri.rstrip("/").rsplit("/", 1)[-1]


def resource_iri(value: str) -> URIRef:
    """Convert an absolute IRI or ORKG resource identifier to ``URIRef``."""
    if value.startswith(("http://", "https://", "urn:")):
        return URIRef(value)
    return URIRef(f"{ORKG_RESOURCE_PREFIX}{value}")
