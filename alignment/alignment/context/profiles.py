import csv
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

from rdflib import Graph, RDF, RDFS, URIRef

from alignment.kg.foodon import FOODON_PREFIX
from alignment.kg.fdc import FDC_NUTRIENT_PREFIX
from alignment.kg.obo_context import load_context_snapshot
from alignment.kg.tsotsa import (
    ORKG_COMMON_NAME_IRI,
    ORKG_FOOD_COMPONENT_NAME_IRI,
    ORKG_FOOD_COMPONENT_IRI,
    ORKG_LOCAL_NAME_IRI,
    ORKG_SCIENTIFIC_NAME_IRI,
    load_tsotsa_graph,
)
from alignment.utils.terms import Term


ORKG_PREDICATE_PREFIX = "http://orkg.org/orkg/predicate/"
ORKG_FOOD_TYPE_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P142021")
ORKG_FOOD_FORM_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P142022")
ORKG_DESCRIPTION_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P20098")
ORKG_HAS_INGREDIENT_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P6003")
ORKG_GEOGRAPHICAL_AREA_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P135009")
ORKG_FOOD_COMPONENT_RELATION_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P62073")
ORKG_FOOD_GROUP_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P62002")
ORKG_EATEN_WITH_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P151019")
ORKG_COMPONENT_VALUE_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P5086")
ORKG_UNIT_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P45076")
IAO_DEFINITION_IRI = URIRef("http://purl.obolibrary.org/obo/IAO_0000115")


@dataclass(frozen=True)
class ContextProfile:
    """Represent labels and graph features available for one alignment entity.

    Attributes:
        iri: Stable identifier of the profiled entity.
        label: Preferred human-readable label.
        aliases: Alternate labels used by the lexical feature.
        kind: Source-specific entity category.
        facets: Named contextual values such as ingredients, units, hierarchy,
            food group, form, or geographic origin.
    """

    iri: str
    label: str
    aliases: tuple[str, ...]
    kind: str
    facets: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def contextual_values(self) -> tuple[str, ...]:
        """Return all distinct non-lexical values in the profile.

        Returns:
            Context values in deterministic facet and value order.
        """
        return tuple(
            dict.fromkeys(
                value
                for facet in sorted(self.facets)
                for value in self.facets[facet]
            )
        )


def build_tsotsa_profiles(
    graph_file: Path,
    graph_format: str,
    terms: list[Term],
) -> dict[str, ContextProfile]:
    """Build graph-aware profiles for selected TSOTSA entities.

    Args:
        graph_file: Local TSOTSA RDF snapshot.
        graph_format: RDFLib serialization name used to parse the snapshot.
        terms: TSOTSA terms that may occur in the candidate file.

    Returns:
        Profiles keyed by TSOTSA resource IRI.
    """
    graph = load_tsotsa_graph(graph_file, graph_format)
    return {
        term.iri: _tsotsa_profile(graph, term)
        for term in terms
    }


def build_target_profiles(
    terms: list[Term],
    target: str,
    foodon_ontology_file: Path,
    fdc_nutrients_file: Path,
    context_file: Path | None = None,
) -> dict[str, ContextProfile]:
    """Build profiles for one external alignment target.

    Args:
        terms: Target terms loaded from the pinned local snapshot.
        target: Target identifier such as ``foodon``, ``fdc``, or ``chebi``.
        foodon_ontology_file: FoodOn OWL snapshot used for hierarchy and
            definition context.
        fdc_nutrients_file: FDC nutrient table used for unit and group context.
        context_file: Optional separate structural context snapshot. It enriches
            profiles without changing the immutable lexical term snapshot.

    Returns:
        Target profiles keyed by external entity IRI.
    """
    profiles = {}
    for term in terms:
        profile = _profile_from_term(term)
        profiles[profile.iri] = profile
    if target == "foodon":
        _enrich_foodon_profiles(profiles, foodon_ontology_file)
    elif target == "fdc":
        _enrich_fdc_profiles(profiles, fdc_nutrients_file)
    if context_file:
        _enrich_context_snapshot(profiles, context_file)
    return profiles


def build_term_profiles(terms: list[Term]) -> dict[str, ContextProfile]:
    """Build lexical-only profiles when no structural snapshot is available.

    Args:
        terms: Canonical source or target terms.

    Returns:
        Profiles containing labels, aliases, and kinds without graph facets.
    """
    profiles = {}
    for term in terms:
        profile = _profile_from_term(term)
        profiles[profile.iri] = profile
    return profiles


def _profile_from_term(term: Term) -> ContextProfile:
    """Convert a canonical term into a context profile.

    Args:
        term: Canonical source or target term.

    Returns:
        Profile containing the term's lexical information.
    """
    return ContextProfile(
        iri=term.iri,
        label=term.label,
        aliases=term.aliases,
        kind=term.kind,
    )


def _tsotsa_profile(graph: Graph, term: Term) -> ContextProfile:
    """Extract selected TSOTSA neighbourhood values for one term.

    Args:
        graph: Parsed TSOTSA RDF snapshot.
        term: TSOTSA term to profile.

    Returns:
        Context profile populated from explicit graph assertions.
    """
    resource = URIRef(term.iri)
    predicates = {
        "type": (RDF.type,),
        "local_name": (ORKG_LOCAL_NAME_IRI,),
        "food_type": (ORKG_FOOD_TYPE_IRI,),
        "form": (ORKG_FOOD_FORM_IRI,),
        "scientific_name": (ORKG_SCIENTIFIC_NAME_IRI,),
        "common_name": (ORKG_COMMON_NAME_IRI,),
        "ingredient": (ORKG_HAS_INGREDIENT_IRI,),
        "description": (ORKG_DESCRIPTION_IRI,),
        "geography": (ORKG_GEOGRAPHICAL_AREA_IRI,),
        "component": (ORKG_FOOD_COMPONENT_RELATION_IRI,),
        "food_group": (ORKG_FOOD_GROUP_IRI,),
        "eaten_with": (ORKG_EATEN_WITH_IRI,),
    }
    facets: dict[str, tuple[str, ...]] = {}
    for facet, facet_predicates in predicates.items():
        values = {
            label
            for predicate in facet_predicates
            for value in graph.objects(resource, predicate)
            if (label := _value_label(graph, value))
        }
        if facet == "component":
            values.update(_component_labels(graph, resource))
        if values:
            facets[facet] = tuple(sorted(values))

    if term.kind == "component":
        units = _component_units(graph, resource)
        if units:
            facets["unit"] = units
    elif term.kind == "ingredient":
        used_by = {
            label
            for food in graph.subjects(ORKG_HAS_INGREDIENT_IRI, resource)
            if (label := _value_label(graph, food))
        }
        if used_by:
            facets["used_by"] = tuple(sorted(used_by))

    return ContextProfile(
        iri=term.iri,
        label=term.label,
        aliases=term.aliases,
        kind=term.kind,
        facets=facets,
    )


def _component_labels(graph: Graph, food: URIRef) -> set[str]:
    """Resolve canonical component names attached to a food observation.

    Args:
        graph: Parsed TSOTSA RDF graph.
        food: Food resource whose component observations are traversed.

    Returns:
        Human-readable component names.
    """
    labels = set()
    for observation in graph.objects(food, ORKG_FOOD_COMPONENT_RELATION_IRI):
        for component in graph.objects(observation, ORKG_FOOD_COMPONENT_NAME_IRI):
            if label := _value_label(graph, component):
                labels.add(label)
    return labels


def _component_units(graph: Graph, component: URIRef) -> tuple[str, ...]:
    """Find measurement units used with a canonical TSOTSA component.

    Args:
        graph: Parsed TSOTSA RDF graph.
        component: Canonical Food component resource.

    Returns:
        Sorted unit labels found through component observations and quantities.
    """
    units = set()
    for observation in graph.subjects(ORKG_FOOD_COMPONENT_NAME_IRI, component):
        for quantity in graph.objects(observation, ORKG_COMPONENT_VALUE_IRI):
            for unit in graph.objects(quantity, ORKG_UNIT_IRI):
                if label := _value_label(graph, unit):
                    units.add(label)
    return tuple(sorted(units))


def _enrich_foodon_profiles(
    profiles: dict[str, ContextProfile],
    ontology_file: Path,
) -> None:
    """Add FoodOn parent classes and definitions to existing profiles.

    Args:
        profiles: Mutable profile index created from FoodOn terms.
        ontology_file: Pinned FoodOn OWL file.

    Returns:
        None. Matching profile entries are replaced in ``profiles``.
    """
    graph = Graph()
    graph.parse(ontology_file)
    for iri, profile in list(profiles.items()):
        if not iri.startswith(FOODON_PREFIX):
            continue
        resource = URIRef(iri)
        facets = dict(profile.facets)
        parents = {
            label
            for parent in graph.objects(resource, RDFS.subClassOf)
            if isinstance(parent, URIRef)
            and (label := _value_label(graph, parent))
        }
        definitions = {
            str(value).strip()
            for value in graph.objects(resource, IAO_DEFINITION_IRI)
            if str(value).strip()
        }
        if parents:
            facets["hierarchy"] = tuple(sorted(parents))
        if definitions:
            facets["definition"] = tuple(sorted(definitions))
        profiles[iri] = ContextProfile(
            iri=profile.iri,
            label=profile.label,
            aliases=profile.aliases,
            kind=profile.kind,
            facets=facets,
        )


def _enrich_fdc_profiles(
    profiles: dict[str, ContextProfile],
    nutrients_file: Path,
) -> None:
    """Add official FDC unit, group, and nutrient number to profiles.

    Args:
        profiles: Mutable profile index created from FDC terms.
        nutrients_file: Normalized pinned FDC nutrient CSV.

    Returns:
        None. Matching profile entries are replaced in ``profiles``.
    """
    with nutrients_file.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            iri = f"{FDC_NUTRIENT_PREFIX}{row['fdc_nutrient_id'].strip()}"
            profile = profiles.get(iri)
            if profile is None:
                continue
            facets = dict(profile.facets)
            for field_name, facet_name in (
                ("unit_name", "unit"),
                ("group", "group"),
                ("nutrient_number", "nutrient_number"),
            ):
                value = row.get(field_name, "").strip()
                if value:
                    facets[facet_name] = (value,)
            profiles[iri] = ContextProfile(
                iri=profile.iri,
                label=profile.label,
                aliases=profile.aliases,
                kind=profile.kind,
                facets=facets,
            )


def _enrich_context_snapshot(
    profiles: dict[str, ContextProfile],
    context_file: Path,
) -> None:
    """Merge a separate structural snapshot into target profiles.

    Args:
        profiles: Mutable target profile index.
        context_file: Context JSONL kept separate from lexical terms.

    Returns:
        None. Matching entries in ``profiles`` are replaced.
    """
    for iri, context_facets in load_context_snapshot(context_file).items():
        profile = profiles.get(iri)
        if profile is None:
            continue
        facets = dict(profile.facets)
        for facet, values in context_facets.items():
            facets[facet] = tuple(dict.fromkeys((*facets.get(facet, ()), *values)))
        profiles[iri] = ContextProfile(
            iri=profile.iri,
            label=profile.label,
            aliases=profile.aliases,
            kind=profile.kind,
            facets=facets,
        )


def _value_label(graph: Graph, value) -> str | None:
    """Resolve an RDF value to a readable deterministic label.

    Args:
        graph: RDF graph used to resolve URI labels.
        value: RDF URI or literal value.

    Returns:
        Stripped label, literal text, or decoded IRI suffix.
    """
    if isinstance(value, URIRef):
        labels = sorted(
            str(label).strip()
            for label in graph.objects(value, RDFS.label)
            if str(label).strip()
        )
        if labels:
            return labels[0]
        return unquote(str(value).rstrip("/").rsplit("/", 1)[-1].rsplit("#", 1)[-1])
    text = str(value).strip()
    return text or None
