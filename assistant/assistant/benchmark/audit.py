"""Population audit used before constructing the grounded QA benchmark."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from typing import Any

from rdflib import Graph, Literal, URIRef

from assistant.kg.vocabulary import (
    FAO_WEST_AFRICA_CLASS,
    CONTRIBUTION_CLASS,
    FOOD_CLASS,
    FOOD_COMPONENT_NAME_PREDICATE,
    FOOD_COMPONENT_PREDICATE,
    FOOD_COMPONENT_VALUE_PREDICATE,
    GEOGRAPHICAL_AREA_PREDICATE,
    HAS_INGREDIENT_PREDICATE,
    QUANTITY_UNIT_PREDICATE,
    QUANTITY_VALUE_PREDICATE,
    RAW_FOOD_CLASS,
    SAMPLE_PREDICATE,
    RDF,
    VALUE_STATUS_PREDICATE,
    USDA_FOOD_CLASS,
)


def _decimal_value(value: object) -> Decimal | None:
    """Parse an RDF literal into a finite decimal value.

    Args:
        value: RDF term expected to contain a numeric lexical form.

    Returns:
        Parsed decimal, or ``None`` when parsing is not possible.
    """
    if not isinstance(value, Literal):
        return None
    try:
        parsed = Decimal(str(value))
    except InvalidOperation:
        return None
    return parsed if parsed.is_finite() else None


def _readable(graph: Graph, value: object) -> str:
    """Return a stable readable representation of an RDF term.

    Args:
        graph: Graph used to resolve labels.
        value: RDF resource or literal to render.

    Returns:
        Literal text, RDFS label, or terminal IRI segment.
    """
    if isinstance(value, Literal):
        return str(value).strip()
    if isinstance(value, URIRef):
        from rdflib import RDFS

        label = graph.value(value, RDFS.label)
        return str(label).strip() if isinstance(label, Literal) else str(value).rsplit("/", 1)[-1]
    return ""


def selected_food_resources(graph: Graph) -> set[URIRef]:
    """Return foods selected by the immutable release export policy.

    Args:
        graph: Parsed final TSOTSAGraph release.

    Returns:
        Food contributions and explicitly selected USDA, raw-food, and FAO
        West Africa resources, excluding generated name resources.
    """
    direct_contribution_foods = {
        food
        for food in graph.subjects(RDF.type, FOOD_CLASS)
        if isinstance(food, URIRef) and (food, RDF.type, CONTRIBUTION_CLASS) in graph
    }
    return direct_contribution_foods | {
        food
        for food_class in (USDA_FOOD_CLASS, RAW_FOOD_CLASS, FAO_WEST_AFRICA_CLASS)
        for food in graph.subjects(RDF.type, food_class)
        if isinstance(food, URIRef)
    }


def audit_benchmark_population(graph: Graph) -> dict[str, Any]:
    """Measure which graph facts are eligible for reproducible QA generation.

    Numeric facts are eligible only when their value parses, their unit is explicit,
    and their status is neither estimated nor trace. No nutritional basis is inferred.

    Args:
        graph: Parsed final TSOTSAGraph release.

    Returns:
        Population counts and exclusion reasons for benchmark documentation.
    """
    foods = selected_food_resources(graph)
    foods_with_components: set[URIRef] = set()
    foods_with_numeric_facts: set[URIRef] = set()
    exclusion_reasons: Counter[str] = Counter()
    unit_counts: Counter[str] = Counter()
    component_counts: Counter[str] = Counter()
    candidate_facts: list[tuple[URIRef, str, str, str, str, Decimal]] = []
    numeric_facts = 0

    for food in foods:
        for component in graph.objects(food, FOOD_COMPONENT_PREDICATE):
            if not isinstance(component, URIRef):
                continue
            foods_with_components.add(food)
            component_name = _readable(
                graph, graph.value(component, FOOD_COMPONENT_NAME_PREDICATE)
            )
            for quantity in graph.objects(component, FOOD_COMPONENT_VALUE_PREDICATE):
                if not isinstance(quantity, URIRef):
                    exclusion_reasons["non_resource_quantity"] += 1
                    continue
                status = _readable(
                    graph, graph.value(quantity, VALUE_STATUS_PREDICATE)
                ).casefold()
                raw_value = graph.value(quantity, QUANTITY_VALUE_PREDICATE)
                value = _decimal_value(raw_value)
                if value is None:
                    reason = f"status_{status}" if status == "trace" else "malformed_numeric_value"
                    exclusion_reasons[reason] += 1
                    continue
                numeric_facts += 1
                foods_with_numeric_facts.add(food)
                if status in {"estimated", "trace"}:
                    exclusion_reasons[f"status_{status}"] += 1
                    continue
                unit = _readable(graph, graph.value(quantity, QUANTITY_UNIT_PREDICATE))
                if not unit or unit.casefold() in {"none", "unknown", "(kcal)kj"}:
                    exclusion_reasons["missing_or_ambiguous_unit"] += 1
                    continue
                basis_terms = list(graph.objects(food, SAMPLE_PREDICATE))
                if len(basis_terms) != 1:
                    exclusion_reasons["missing_or_ambiguous_measurement_basis"] += 1
                    continue
                basis = _readable(graph, basis_terms[0])
                if not basis:
                    exclusion_reasons["missing_or_ambiguous_measurement_basis"] += 1
                    continue
                normalized_component = component_name.casefold().strip()
                normalized_unit = unit.casefold().strip()
                candidate_facts.append(
                    (
                        food,
                        component_name,
                        unit,
                        basis,
                        normalized_component,
                        value,
                    )
                )

    values_by_fact: dict[tuple[URIRef, str, str, str], set[Decimal]] = defaultdict(set)
    for food, _, unit, basis, normalized_component, value in candidate_facts:
        values_by_fact[
            (food, normalized_component, unit.casefold().strip(), basis.casefold().strip())
        ].add(value)
    conflicting_keys = {
        key for key, values in values_by_fact.items() if len(values) > 1
    }
    eligible_fao_facts = 0
    comparison_groups: dict[tuple[str, str, str], set[URIRef]] = defaultdict(set)
    for food, component_name, unit, basis, normalized_component, value in candidate_facts:
        fact_key = (
            food,
            normalized_component,
            unit.casefold().strip(),
            basis.casefold().strip(),
        )
        if fact_key in conflicting_keys:
            exclusion_reasons["conflicting_food_component_values"] += 1
            continue
        if (food, RDF.type, FAO_WEST_AFRICA_CLASS) in graph:
            eligible_fao_facts += 1
        unit_counts[unit] += 1
        component_counts[component_name or "[unlabelled]"] += 1
        comparison_groups[
            (
                normalized_component,
                unit.casefold().strip(),
                basis.casefold().strip(),
            )
        ].add(food)

    eligible_facts = len(candidate_facts) - exclusion_reasons[
        "conflicting_food_component_values"
    ]
    comparable_groups = sum(
        1 for group_foods in comparison_groups.values() if len(group_foods) >= 2
    )
    return {
        "graph_triples": len(graph),
        "food_resources": len(foods),
        "foods_with_components": len(foods_with_components),
        "foods_with_numeric_component_facts": len(foods_with_numeric_facts),
        "foods_with_ingredients": sum(
            1 for food in foods if any(graph.objects(food, HAS_INGREDIENT_PREDICATE))
        ),
        "foods_with_geographical_area": sum(
            1 for food in foods if any(graph.objects(food, GEOGRAPHICAL_AREA_PREDICATE))
        ),
        "numeric_component_facts": numeric_facts,
        "eligible_numeric_facts": eligible_facts,
        "eligible_fao_west_africa_facts": eligible_fao_facts,
        "eligible_comparison_groups": comparable_groups,
        "conflicting_food_component_groups": len(conflicting_keys),
        "exclusions": dict(sorted(exclusion_reasons.items())),
        "units": dict(unit_counts.most_common()),
        "components": dict(component_counts.most_common()),
        "policy": {
            "numeric_basis_inferred": False,
            "estimated_values_in_gold": False,
            "trace_values_in_gold": False,
            "comparisons_require_same_component_and_unit": True,
            "comparisons_require_explicit_equal_measurement_basis": True,
            "conflicting_values_in_gold": False,
        },
    }
