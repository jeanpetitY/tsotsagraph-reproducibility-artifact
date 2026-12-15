from collections import defaultdict
from pathlib import Path

from rdflib import Graph, RDF, RDFS, URIRef

from alignment.utils.terms import Term
from alignment.utils.text import normalize_label


ORKG_RESOURCE_PREFIX = "http://orkg.org/orkg/resource/"
ORKG_CLASS_PREFIX = "http://orkg.org/orkg/class/"
ORKG_PREDICATE_PREFIX = "http://orkg.org/orkg/predicate/"

ORKG_FOOD_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C34019")
ORKG_FOOD_INGREDIENT_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C77007")
ORKG_FOOD_COMPONENT_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C34009")
ORKG_FAO_WEST_AFRICA_IRI = URIRef(f"{ORKG_CLASS_PREFIX}C133000")
ORKG_CONTRIBUTION_IRI = URIRef(f"{ORKG_CLASS_PREFIX}Contribution")
ORKG_COMMON_NAME_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P142024")
ORKG_SCIENTIFIC_NAME_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P142023")
ORKG_LOCAL_NAME_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P142020")
ORKG_FOOD_COMPONENT_NAME_IRI = URIRef(f"{ORKG_PREDICATE_PREFIX}P62093")


def load_tsotsa_graph(graph_file: Path, graph_format: str) -> Graph:
    """Load the exported TSOTSA graph.

    Role:
        Parse the local ORKG/TSOTSA RDF dump before extracting alignable food,
        ingredient, and component resources.

    Args:
        graph_file: Path to the TSOTSA RDF dump.
        graph_format: RDFLib parser format, for example ``ttl``.

    Returns:
        Parsed RDFLib graph.
    """
    graph = Graph()
    graph.parse(graph_file, format=graph_format)
    return graph


def _text(value) -> str | None:
    """Convert an optional RDF value into stripped text.

    Role:
        Provide a common empty-value guard for labels and literal values.

    Args:
        value: RDFLib value, Python value, or ``None``.

    Returns:
        Non-empty stripped text, or ``None``.
    """
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _resource_label(graph: Graph, resource: URIRef) -> str:
    """Return the preferred readable label for an ORKG resource.

    Role:
        Prefer ``rdfs:label`` and fall back to the final ORKG resource
        identifier when no explicit label exists.

    Args:
        graph: Parsed TSOTSA RDF graph.
        resource: ORKG resource IRI to label.

    Returns:
        Human-readable label for the resource.
    """
    label = _text(graph.value(resource, RDFS.label))
    if label:
        return label
    return str(resource).removeprefix(ORKG_RESOURCE_PREFIX)


def _value_label(graph: Graph, value) -> str | None:
    """Return a readable label for an RDF object value.

    Role:
        Resolve URI objects through ``_resource_label`` and literal objects
        through text normalization.

    Args:
        graph: Parsed TSOTSA RDF graph.
        value: RDF object value, either a URIRef or literal-like value.

    Returns:
        Readable object label, or ``None`` when empty.
    """
    if isinstance(value, URIRef):
        return _resource_label(graph, value)
    return _text(value)


def _component_label(raw_label: str) -> str:
    """Clean an ORKG food-component label without losing semantic tokens.

    Role:
        Preserve semantic underscores such as those in ``Vitamin_A`` and
        ``Phytic_Acid``. Remove only the observed food-record prefix used by
        composite labels such as ``Bayad, raw01_Vit A-RAE`` and the legacy
        terminal ``01`` marker.

    Args:
        raw_label: Raw component label from ORKG or a generated fallback label.

    Returns:
        Component label faithful to ORKG, except for recognized generated
        record markers.
    """
    label = raw_label.strip()
    prefix, separator, component = label.partition("_")
    if separator and prefix.rstrip().endswith("01") and component.strip():
        label = component.strip()
    if label.endswith("01") and len(label) > 2:
        label = label[:-2]
    return label.strip()


def _aliases_for_resource(graph: Graph, resource: URIRef, kind: str) -> tuple[str, ...]:
    """Collect aliases for a TSOTSA resource.

    Role:
        Gather common names and scientific-name labels that should be searched
        alongside food and ingredient labels. Component links are handled
        separately because one source resource can contain conflicting values.

    Args:
        graph: Parsed TSOTSA RDF graph.
        resource: ORKG resource IRI.
        kind: TSOTSA term kind, such as ``food``, ``ingredient``, or
            ``component``.

    Returns:
        Sorted tuple of alias labels.
    """
    aliases = set()
    predicates = (ORKG_COMMON_NAME_IRI,) if kind in {"food", "ingredient"} else ()
    for predicate in predicates:
        aliases.update(
            text
            for value in graph.objects(resource, predicate)
            if (text := _value_label(graph, value))
        )
    for scientific_name in graph.objects(resource, ORKG_SCIENTIFIC_NAME_IRI):
        aliases.add(_resource_label(graph, scientific_name))
    return tuple(sorted(aliases))


def _component_identity(
    graph: Graph,
    resource: URIRef,
    raw_label: str,
) -> tuple[str, tuple[str, ...]]:
    """Resolve a component label without accepting conflicting linked names.

    Role:
        Prefer the sole explicit component name when the source provides one.
        When several names conflict, use the component suffix embedded in the
        resource label as an identity anchor and retain only matching values.
        This preserves normal records whose generated label ends with a dataset
        identifier while preventing conflicting values from becoming aliases.

    Args:
        graph: Parsed TSOTSA RDF graph.
        resource: Food component resource being normalized.
        raw_label: Resource label before export-specific cleanup.

    Returns:
        Canonical component label and compatible alias labels.
    """
    anchor = _component_label(raw_label)
    linked_names = _component_name_aliases(graph, resource)
    if len(linked_names) == 1:
        return linked_names[0], ()

    anchor_key = normalize_label(anchor)
    compatible_names = tuple(
        name
        for name in linked_names
        if normalize_label(name) == anchor_key
    )
    if not compatible_names:
        return anchor, ()

    label = compatible_names[0]
    aliases = tuple(name for name in compatible_names if name != label)
    return label, aliases


def _component_name_aliases(graph: Graph, resource: URIRef) -> tuple[str, ...]:
    """Return component-name labels explicitly attached to a component.

    Role:
        Extract values of the ORKG food-component-name predicate and normalize
        generated labels.

    Args:
        graph: Parsed TSOTSA RDF graph.
        resource: Food component resource IRI.

    Returns:
        Sorted tuple of component-name aliases.
    """
    names = {
        _component_label(text)
        for value in graph.objects(resource, ORKG_FOOD_COMPONENT_NAME_IRI)
        if (text := _value_label(graph, value))
    }
    return tuple(sorted(name for name in names if name))


def _common_name_aliases(graph: Graph, resource: URIRef) -> tuple[str, ...]:
    """Return common-name labels explicitly attached to a resource.

    Role:
        Extract ORKG common names used to improve food and ingredient matching.

    Args:
        graph: Parsed TSOTSA RDF graph.
        resource: Food or ingredient resource IRI.

    Returns:
        Sorted tuple of common-name aliases.
    """
    names = {
        text
        for value in graph.objects(resource, ORKG_COMMON_NAME_IRI)
        if (text := _value_label(graph, value))
    }
    return tuple(sorted(name for name in names if name))


def _is_orkg_resource(resource) -> bool:
    """Return whether an RDF term is an ORKG resource IRI.

    Role:
        Restrict extraction to URI resources in the ORKG resource namespace.

    Args:
        resource: RDF subject considered for extraction.

    Returns:
        ``True`` when the subject is an ORKG resource IRI.
    """
    return isinstance(resource, URIRef) and str(resource).startswith(
        ORKG_RESOURCE_PREFIX
    )


def _is_alignable_food_resource(graph: Graph, resource) -> bool:
    """Return whether an RDF term is an alignable ORKG food resource.

    Role:
        Keep URI resources from the ORKG resource namespace. Exclude a
        contribution only when its local-name property points to a separate
        canonical Food resource; standalone contributions remain alignable so
        source records without a canonical counterpart are not lost.

    Args:
        graph: Parsed TSOTSA RDF graph.
        resource: RDF subject considered for extraction.

    Returns:
        ``True`` for ORKG resources that can be aligned without duplicating a
        linked canonical Food resource.
    """
    if not _is_orkg_resource(resource):
        return False
    if (resource, RDF.type, ORKG_CONTRIBUTION_IRI) not in graph:
        return True
    return not any(
        (linked_resource, RDF.type, ORKG_FOOD_IRI) in graph
        for linked_resource in graph.objects(resource, ORKG_LOCAL_NAME_IRI)
    )


def _canonical_component_resources(graph: Graph) -> set[URIRef]:
    """Return canonical component resources referenced by observations.

    Role:
        Select URI objects of the ORKG food-component-name property that are
        explicitly typed as Food component. Observation nodes carry quantities
        and point to these reusable component identities; aligning the latter
        avoids repeating the same ontology typing for every food observation.

    Args:
        graph: Parsed TSOTSA RDF graph.

    Returns:
        Set of canonical ORKG Food component resource IRIs.
    """
    return {
        resource
        for resource in graph.objects(None, ORKG_FOOD_COMPONENT_NAME_IRI)
        if _is_orkg_resource(resource)
        and (resource, RDF.type, ORKG_FOOD_COMPONENT_IRI) in graph
    }


def extract_tsotsa_terms(graph_file: Path, graph_format: str) -> list[Term]:
    """Extract alignable TSOTSA resources from the RDF graph.

    Role:
        Select ORKG resources typed as Food, Food ingredient, or Food component
        and convert them into canonical ``Term`` objects for matching.

    Args:
        graph_file: Path to the TSOTSA RDF dump.
        graph_format: RDFLib parser format for the dump.

    Returns:
        List of TSOTSA source terms with labels, aliases, source, and kind.
    """
    graph = load_tsotsa_graph(graph_file, graph_format)
    resources_by_kind: dict[str, set[URIRef]] = defaultdict(set)

    for resource in graph.subjects(RDF.type, ORKG_FOOD_IRI):
        if _is_alignable_food_resource(graph, resource):
            resources_by_kind["food"].add(resource)

    for resource in graph.subjects(RDF.type, ORKG_FOOD_INGREDIENT_IRI):
        if _is_orkg_resource(resource):
            resources_by_kind["ingredient"].add(resource)

    resources_by_kind["component"].update(_canonical_component_resources(graph))

    terms: list[Term] = []
    for kind, resources in sorted(resources_by_kind.items()):
        for resource in sorted(resources, key=str):
            raw_label = _resource_label(graph, resource)
            label = raw_label
            aliases = _aliases_for_resource(graph, resource, kind)
            if kind == "component":
                label, component_aliases = _component_identity(
                    graph,
                    resource,
                    raw_label,
                )
                aliases = tuple(sorted(set(aliases) | set(component_aliases)))
            elif kind == "ingredient":
                common_names = _common_name_aliases(graph, resource)
                label = common_names[0] if common_names else label
            terms.append(
                Term(
                    iri=str(resource),
                    label=label,
                    aliases=aliases,
                    source="tsotsa",
                    kind=kind,
                )
            )

    return terms


def extract_fao_food_terms(graph_file: Path, graph_format: str) -> list[Term]:
    """Extract every explicitly typed FAO West Africa dataset member as food.

    Role:
        Build the complete 1,026-resource population used by the paper's FAO
        coverage denominator. Some ORKG dataset members are not additionally
        typed with the generic Food class, so the general alignment extractor
        would otherwise omit them from an end-to-end candidate-recall study.

    Args:
        graph_file: Path to the frozen TSOTSAGraph RDF snapshot.
        graph_format: RDFLib parser format for the snapshot.

    Returns:
        Food terms for all ORKG resources having explicit
        ``rdf:type C133000`` membership, including common and scientific names
        as aliases when present.
    """
    graph = load_tsotsa_graph(graph_file, graph_format)
    terms = []
    resources = {
        resource
        for resource in graph.subjects(RDF.type, ORKG_FAO_WEST_AFRICA_IRI)
        if _is_orkg_resource(resource)
    }
    for resource in sorted(resources, key=str):
        terms.append(
            Term(
                iri=str(resource),
                label=_resource_label(graph, resource),
                aliases=_aliases_for_resource(graph, resource, "food"),
                source="tsotsa",
                kind="food",
            )
        )
    return terms
