"""Deterministic candidate generation for the grounded QA benchmark."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable

from rdflib import DCTERMS, PROV, Graph, Literal, RDF, RDFS, URIRef

from assistant.benchmark.audit import selected_food_resources
from assistant.kg.vocabulary import (
    AFRICAN_COUNTRIES,
    COMMON_NAME_PREDICATE,
    FOOD_INGREDIENT_CLASS,
    FOOD_COMPONENT_NAME_PREDICATE,
    FOOD_COMPONENT_PREDICATE,
    FOOD_COMPONENT_VALUE_PREDICATE,
    GEOGRAPHICAL_AREA_PREDICATE,
    HAS_INGREDIENT_PREDICATE,
    QUANTITY_UNIT_PREDICATE,
    QUANTITY_VALUE_PREDICATE,
    SAMPLE_PREDICATE,
    VALUE_STATUS_PREDICATE,
)
from assistant.models.schemas import BenchmarkQuestion, GoldAnswer, QuestionCategory


@dataclass(frozen=True)
class NumericFact:
    """One nutrition assertion eligible for automatic question generation."""

    food: URIRef
    food_label: str
    component: URIRef
    component_label: str
    quantity: URIRef
    value: Decimal
    value_lexical: str
    unit: str
    unit_term: object
    basis: str
    basis_term: object
    source_iris: tuple[str, ...]


CULTURAL_FOCUS_LABELS = frozenset({"keleng keleng", "eru fufu"})

NON_INGREDIENT_LABELS = frozenset(
    {
        "black",
        "boiled",
        "boiled as part of a recipe",
        "boiled without salt",
        "brown",
        "combined varieties",
        "cooking liquid",
        "deep fried",
        "degermed",
        "dried",
        "drained",
        "dry",
        "fatty",
        "fermented",
        "fillet",
        "flesh",
        "fortified",
        "fresh",
        "fruit",
        "flying",
        "flour",
        "green",
        "grilled without salt or fat",
        "ground",
        "hard type",
        "lean",
        "leaves",
        "liquid",
        "not soaked",
        "orange flesh",
        "plain",
        "powder",
        "prepared",
        "previously fried",
        "raw",
        "red",
        "ripe",
        "root",
        "salted",
        "seed",
        "shelled",
        "skin",
        "soaked",
        "steamed without salt",
        "stewed as part of a recipe",
        "sweet",
        "tuber",
        "unfortified",
        "unripe",
        "unripe green",
        "white",
        "whole",
        "whole grains",
        "wild",
        "without flavouring",
        "yellow",
        "yellow brown",
        "cooked",
        "mature",
        "soft",
        "to",
        "tô",
        "colostrum",
    }
)

NON_INGREDIENT_PATTERNS = (
    re.compile(
        r"(?i)\b(?:as part of a recipe|boiled|cooked|deep fried|drained|"
        r"fortified|grilled|not soaked|raw|soaked|steamed|stewed|"
        r"unfortified|without salt(?: or fat)?)\b"
    ),
    re.compile(r"(?i)^from\b"),
    re.compile(r"(?i)^fermented\s*(?:\([^)]*\))?$"),
    re.compile(r"(?i)\bca\.?\s*\d+\s*%?\s*fat\b"),
)


def _readable(graph: Graph, value: object) -> str:
    """Render an RDF term using its readable label when available.

    Args:
        graph: Graph used for label lookup.
        value: Literal or URI resource to render.

    Returns:
        Human-readable lexical value.
    """
    if isinstance(value, Literal):
        return clean_display_label(str(value))
    if isinstance(value, URIRef):
        label = graph.value(value, RDFS.label)
        if isinstance(label, Literal) and str(label).strip():
            return clean_display_label(str(label))
        return clean_display_label(str(value).rstrip("/").rsplit("/", 1)[-1])
    return ""


def clean_display_label(value: str) -> str:
    """Normalize machine-oriented separators in a display label.

    Args:
        value: Raw RDF label or literal text.

    Returns:
        Trimmed label with underscores rendered as spaces.
    """
    cleaned = value.strip()
    cleaned = re.sub(
        r"(?i)(?:[_\s-]+)(?:fruitveg81|food101|uecfood256|fao|usda)$",
        "",
        cleaned,
    )
    cleaned = re.sub(r"(?i)(?<!\d)0\d$", "", cleaned)
    return " ".join(cleaned.replace("_", " ").split())


def food_display_label(graph: Graph, food: URIRef) -> str:
    """Choose a natural food label, preferring its common name.

    Args:
        graph: Graph containing food labels and names.
        food: Food resource to render.

    Returns:
        Preferred readable label.
    """
    common_names = sorted(
        {
            label
            for value in graph.objects(food, COMMON_NAME_PREDICATE)
            if (label := _readable(graph, value))
        },
        key=lambda value: (len(value), value.casefold()),
    )
    return common_names[0] if common_names else _readable(graph, food)


def _stable_wording(identity: object, templates: tuple[str, ...], **values: str) -> str:
    """Choose one natural-language template deterministically.

    Args:
        identity: Stable semantic identifier used to select a template.
        templates: Complete question templates using named placeholders.
        **values: Placeholder values inserted into the selected template.

    Returns:
        A reproducible natural-language question.
    """
    digest = hashlib.sha256(str(identity).encode("utf-8")).digest()
    return templates[digest[0] % len(templates)].format(**values)


def _relation_object_label(graph: Graph, resource: URIRef) -> str:
    """Return a semantic object name, preferring an explicit common name.

    Args:
        graph: Graph containing the relation object.
        resource: Related resource whose readable name is required.

    Returns:
        Clean common name or fallback RDF label.
    """
    common_names = sorted(
        {
            label
            for value in graph.objects(resource, COMMON_NAME_PREDICATE)
            if (label := _readable(graph, value))
        },
        key=lambda value: (len(value), value.casefold()),
    )
    return common_names[0] if common_names else _readable(graph, resource)


def _ingredient_identity(label: str) -> str:
    """Normalize superficial singular/plural variation in ingredient names.

    Args:
        label: Clean ingredient display label.

    Returns:
        Comparison key used only to reject duplicate answer concepts.
    """
    normalized = re.sub(r"[^a-z]+", " ", label.casefold()).strip()
    words = normalized.split()
    if not words:
        return normalized
    final = words[-1]
    if final.endswith("oes") and len(final) > 4:
        final = final[:-2]
    elif final.endswith("ies") and len(final) > 4:
        final = f"{final[:-3]}y"
    elif final.endswith("s") and not final.endswith("ss") and len(final) > 3:
        final = final[:-1]
    return " ".join([*words[:-1], final])


def _clean_ingredient_objects(graph: Graph, food: URIRef) -> list[tuple[URIRef, str]]:
    """Select only structurally and lexically valid ingredient resources.

    Args:
        graph: Parsed immutable graph release.
        food: Food whose ingredient assertions are inspected.

    Returns:
        Ingredient resources paired with clean semantic names. An empty list
        means that the complete relation is unsafe for automatic QA.
    """
    food_label = food_display_label(graph, food)
    if len(food_label.strip()) < 4 or not _country_objects(graph, food):
        return []
    resources = sorted(
        {
            value
            for value in graph.objects(food, HAS_INGREDIENT_PREDICATE)
            if isinstance(value, URIRef)
        },
        key=str,
    )
    if not 2 <= len(resources) <= 15:
        return []
    ingredients: list[tuple[URIRef, str]] = []
    for resource in resources:
        if (resource, RDF.type, FOOD_INGREDIENT_CLASS) not in graph:
            return []
        common_values = list(graph.objects(resource, COMMON_NAME_PREDICATE))
        if len(common_values) != 1:
            return []
        label = _readable(graph, common_values[0])
        normalized = label.casefold().strip(" .,;:-_()")
        if (
            not label
            or normalized in NON_INGREDIENT_LABELS
            or "ingredient" in normalized
            or any(character.isdigit() for character in normalized)
            or any(pattern.search(normalized) for pattern in NON_INGREDIENT_PATTERNS)
        ):
            return []
        food_normalized = clean_display_label(food_label).casefold()
        ingredient_tokens = re.findall(r"[a-z]+", normalized)
        if len(ingredient_tokens) >= 2 and normalized in food_normalized:
            return []
        ingredients.append((resource, label))
    normalized_labels = {_ingredient_identity(label) for _, label in ingredients}
    if len(normalized_labels) != len(ingredients):
        return []
    return ingredients


def _country_objects(graph: Graph, food: URIRef) -> list[tuple[URIRef, str]]:
    """Return explicit African country objects attached to a food.

    Args:
        graph: Parsed immutable graph release.
        food: Food whose geographic assertions are inspected.

    Returns:
        Country resources paired with normalized display labels.
    """
    countries: list[tuple[URIRef, str]] = []
    for resource in graph.objects(food, GEOGRAPHICAL_AREA_PREDICATE):
        if not isinstance(resource, URIRef):
            continue
        label = _readable(graph, resource)
        if label.casefold() in AFRICAN_COUNTRIES:
            countries.append((resource, label))
    return sorted(set(countries), key=lambda item: (item[1].casefold(), str(item[0])))


def _decimal(value: object) -> Decimal | None:
    """Parse a finite decimal from an RDF literal.

    Args:
        value: RDF term expected to contain a numeric lexical form.

    Returns:
        Parsed decimal, or ``None`` for malformed and non-finite values.
    """
    if not isinstance(value, Literal):
        return None
    try:
        parsed = Decimal(str(value))
    except InvalidOperation:
        return None
    return parsed if parsed.is_finite() else None


def _sources(graph: Graph, *resources: URIRef) -> tuple[str, ...]:
    """Collect explicit provenance sources for graph resources.

    Args:
        graph: Graph containing PROV-O and Dublin Core assertions.
        *resources: Resources whose direct provenance is collected.

    Returns:
        Sorted source IRIs, excluding the TSOTSAGraph graph identifier.
    """
    sources: set[str] = set()
    for resource in resources:
        for predicate in (PROV.wasDerivedFrom, DCTERMS.source):
            for source in graph.objects(resource, predicate):
                if isinstance(source, URIRef) and not str(source).endswith("/food-kg"):
                    sources.add(str(source))
    return tuple(sorted(sources))


def _provenance_triples(
    graph: Graph,
    resources: Iterable[URIRef],
    source_iris: Iterable[str],
) -> list[tuple[object, object, object]]:
    """Return existing provenance assertions connecting resources to sources."""
    triples: list[tuple[object, object, object]] = []
    for resource in resources:
        for source_iri in source_iris:
            source = URIRef(source_iri)
            for predicate in (PROV.wasDerivedFrom, DCTERMS.source):
                triple = (resource, predicate, source)
                if triple in graph:
                    triples.append(triple)
    return triples


def _triple_line(subject: object, predicate: object, obj: object) -> str:
    """Serialize one RDF triple as a self-contained N-Triples line.

    Args:
        subject: RDF triple subject.
        predicate: RDF triple predicate.
        obj: RDF triple object.

    Returns:
        N-Triples representation suitable for independent validation.
    """
    return f"{subject.n3()} {predicate.n3()} {obj.n3()} ."


def _evidence_lines(graph: Graph, triples: Iterable[tuple[object, object, object]]) -> list[str]:
    """Serialize existing graph triples and their readable labels.

    Args:
        graph: Source graph used to confirm triples and add labels.
        triples: Candidate evidence triples.

    Returns:
        Sorted unique N-Triples lines that exist in the graph.
    """
    selected: set[tuple[object, object, object]] = set()
    resources: set[URIRef] = set()
    for triple in triples:
        if triple in graph:
            selected.add(triple)
            for term in (triple[0], triple[2]):
                if isinstance(term, URIRef):
                    resources.add(term)
    for resource in resources:
        for label in graph.objects(resource, RDFS.label):
            selected.add((resource, RDFS.label, label))
    return sorted(_triple_line(*triple) for triple in selected)


def _question_id(category: QuestionCategory, *parts: object) -> str:
    """Build a stable question identifier from its semantic inputs.

    Args:
        category: Benchmark question family.
        *parts: Ordered RDF resources or values defining the question.

    Returns:
        Stable identifier independent of candidate ordering.
    """
    identity = "\x1f".join(str(part) for part in parts)
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return f"{category.value}.{digest}"


def _split_for_foods(food_iris: Iterable[URIRef], development_ratio: float) -> str | None:
    """Assign foods to a stable split and reject cross-split questions.

    Args:
        food_iris: Food resources involved in one question.
        development_ratio: Fraction of hash buckets assigned to development.

    Returns:
        ``development`` or ``test`` when all foods share a split; otherwise
        ``None`` to prevent entity leakage.
    """
    threshold = int(development_ratio * 10_000)
    splits = {
        "development"
        if int(hashlib.sha256(str(food).encode("utf-8")).hexdigest()[:8], 16) % 10_000
        < threshold
        else "test"
        for food in food_iris
    }
    return splits.pop() if len(splits) == 1 else None


def _sparql_term(value: object) -> str:
    """Render an RDF term for insertion in an executable SPARQL query."""
    return value.n3()


def _numeric_facts(
    graph: Graph,
    foods: set[URIRef],
    labels: dict[URIRef, str],
) -> list[NumericFact]:
    """Extract conflict-free numeric facts with explicit unit, basis, and source.

    Args:
        graph: Parsed immutable graph release.
        foods: Food population selected by the release policy.
        labels: Unambiguous display label for each retained food.

    Returns:
        Numeric facts eligible for lookup and comparison questions.
    """
    candidates: list[NumericFact] = []
    for food in sorted(foods, key=str):
        if food not in labels:
            continue
        basis_terms = list(graph.objects(food, SAMPLE_PREDICATE))
        if len(basis_terms) != 1:
            continue
        basis_term = basis_terms[0]
        basis = _readable(graph, basis_term)
        if not basis:
            continue
        for component in graph.objects(food, FOOD_COMPONENT_PREDICATE):
            if not isinstance(component, URIRef):
                continue
            component_term = graph.value(component, FOOD_COMPONENT_NAME_PREDICATE)
            component_label = _readable(graph, component_term)
            if not component_label:
                continue
            for quantity in graph.objects(component, FOOD_COMPONENT_VALUE_PREDICATE):
                if not isinstance(quantity, URIRef):
                    continue
                status = _readable(
                    graph, graph.value(quantity, VALUE_STATUS_PREDICATE)
                ).casefold()
                if status in {"estimated", "trace"}:
                    continue
                value_term = graph.value(quantity, QUANTITY_VALUE_PREDICATE)
                value = _decimal(value_term)
                unit_term = graph.value(quantity, QUANTITY_UNIT_PREDICATE)
                unit = _readable(graph, unit_term)
                if (
                    value is None
                    or not isinstance(value_term, Literal)
                    or not unit
                    or unit.casefold() in {"none", "unknown", "(kcal)kj"}
                ):
                    continue
                sources = _sources(graph, food, component, quantity)
                if not sources:
                    continue
                candidates.append(
                    NumericFact(
                        food=food,
                        food_label=labels[food],
                        component=component,
                        component_label=component_label,
                        quantity=quantity,
                        value=value,
                        value_lexical=str(value_term),
                        unit=unit,
                        unit_term=unit_term,
                        basis=basis,
                        basis_term=basis_term,
                        source_iris=sources,
                    )
                )

    grouped: dict[tuple[URIRef, str, str, str], list[NumericFact]] = defaultdict(list)
    for fact in candidates:
        key = (
            fact.food,
            fact.component_label.casefold(),
            _sparql_term(fact.unit_term),
            _sparql_term(fact.basis_term),
        )
        grouped[key].append(fact)
    return [
        facts[0]
        for facts in grouped.values()
        if len({fact.value for fact in facts}) == 1
    ]


def _lookup_question(
    graph: Graph,
    fact: NumericFact,
    split: str,
) -> BenchmarkQuestion:
    """Create one numeric nutrient lookup question from an eligible fact."""
    component_term = graph.value(fact.component, FOOD_COMPONENT_NAME_PREDICATE)
    value_term = graph.value(fact.quantity, QUANTITY_VALUE_PREDICATE)
    triples = [
        (fact.food, FOOD_COMPONENT_PREDICATE, fact.component),
        (fact.component, FOOD_COMPONENT_NAME_PREDICATE, component_term),
        (fact.component, FOOD_COMPONENT_VALUE_PREDICATE, fact.quantity),
        (fact.quantity, QUANTITY_VALUE_PREDICATE, value_term),
        (fact.quantity, QUANTITY_UNIT_PREDICATE, fact.unit_term),
        (fact.food, SAMPLE_PREDICATE, fact.basis_term),
    ]
    triples.extend(
        _provenance_triples(
            graph,
            (fact.food, fact.component, fact.quantity),
            fact.source_iris,
        )
    )
    sparql = f"""SELECT ?value ?unit ?basis WHERE {{
  <{fact.food}> <{FOOD_COMPONENT_PREDICATE}> <{fact.component}> .
  <{fact.component}> <{FOOD_COMPONENT_VALUE_PREDICATE}> <{fact.quantity}> .
  <{fact.quantity}> <{QUANTITY_VALUE_PREDICATE}> ?value ;
      <{QUANTITY_UNIT_PREDICATE}> ?unit .
  <{fact.food}> <{SAMPLE_PREDICATE}> ?basis .
}}"""
    question = _stable_wording(
        f"lookup:{fact.food}:{fact.component}",
        (
            "How much {component} is reported in {food} on a {basis} basis?",
            "What is the reported {component} content of {food} on a {basis} basis?",
        ),
        component=fact.component_label,
        food=fact.food_label,
        basis=fact.basis,
    )
    return BenchmarkQuestion(
        id=_question_id(QuestionCategory.NUTRIENT_LOOKUP, fact.food, fact.component),
        question=question,
        category=QuestionCategory.NUTRIENT_LOOKUP,
        difficulty="simple",
        origin="graph-derived",
        split=split,
        answer=GoldAnswer(
            canonical=fact.value_lexical,
            unit=fact.unit,
            tolerance=0.0,
            entity_iris=[str(fact.component)],
        ),
        sparql=sparql,
        supporting_triples=_evidence_lines(graph, triples),
        source_iris=list(fact.source_iris),
        food_iris=[str(fact.food)],
    )


def _ingredient_question(
    graph: Graph,
    food: URIRef,
    food_label: str,
    split: str,
) -> BenchmarkQuestion | None:
    """Create an automatically safe ingredient-list question.

    Args:
        graph: Parsed immutable graph release.
        food: Food used as the question subject.
        food_label: Natural display name for the food.
        split: Stable benchmark partition for the food.

    Returns:
        Grounded ingredient question, or ``None`` when any linked object looks
        like a preparation descriptor or lacks a clean semantic name.
    """
    ingredients = _clean_ingredient_objects(graph, food)
    if not ingredients:
        return None
    resources = [resource for resource, _ in ingredients]
    labels = sorted({label for _, label in ingredients}, key=str.casefold)
    sources = _sources(graph, food, *resources)
    if not sources:
        return None
    triples: list[tuple[object, object, object]] = [
        (food, HAS_INGREDIENT_PREDICATE, resource) for resource in resources
    ]
    for resource in resources:
        name = next(graph.objects(resource, COMMON_NAME_PREDICATE))
        triples.append((resource, COMMON_NAME_PREDICATE, name))
    triples.extend(_provenance_triples(graph, (food, *resources), sources))
    question = _stable_wording(
        f"ingredient:{food}",
        (
            "What ingredients are reported for {food}?",
            "Which ingredients are listed for {food}?",
        ),
        food=food_label,
    )
    return BenchmarkQuestion(
        id=_question_id(QuestionCategory.INGREDIENT_RELATION, food),
        question=question,
        category=QuestionCategory.INGREDIENT_RELATION,
        difficulty="simple",
        origin="graph-derived",
        split=split,
        answer=GoldAnswer(
            canonical=labels,
            entity_iris=[str(resource) for resource in resources],
        ),
        sparql=f"""SELECT DISTINCT ?answer WHERE {{
  <{food}> <{HAS_INGREDIENT_PREDICATE}> ?ingredient .
  ?ingredient <{COMMON_NAME_PREDICATE}> ?nameResource .
  OPTIONAL {{ ?nameResource <{RDFS.label}> ?nameLabel . }}
  BIND(COALESCE(?nameLabel, STR(?nameResource)) AS ?rawAnswer)
  BIND(REPLACE(STR(?rawAnswer), "_", " ") AS ?answer)
}}""",
        supporting_triples=_evidence_lines(graph, triples),
        source_iris=list(sources),
        food_iris=[str(food)],
    )


def _country_question(
    graph: Graph,
    food: URIRef,
    food_label: str,
    split: str,
) -> BenchmarkQuestion | None:
    """Create a country-consumption question from explicit geographic links.

    Args:
        graph: Parsed immutable graph release.
        food: Food used as the question subject.
        food_label: Natural display name for the food.
        split: Stable benchmark partition for the food.

    Returns:
        Country question, or ``None`` when no explicit African country exists.
    """
    countries = _country_objects(graph, food)
    if not countries:
        return None
    resources = [resource for resource, _ in countries]
    labels = [label for _, label in countries]
    sources = _sources(graph, food, *resources)
    if not sources:
        return None
    triples = [
        (food, GEOGRAPHICAL_AREA_PREDICATE, resource) for resource in resources
    ]
    triples.extend(_provenance_triples(graph, (food, *resources), sources))
    wording = (
        f"In which country is {food_label} consumed?"
        if len(countries) == 1
        else f"In which countries is {food_label} consumed?"
    )
    values = " ".join(f"<{resource}>" for resource in resources)
    return BenchmarkQuestion(
        id=_question_id(QuestionCategory.GEOGRAPHIC_PROVENANCE, food, *resources),
        question=wording,
        category=QuestionCategory.GEOGRAPHIC_PROVENANCE,
        difficulty="simple",
        origin="graph-derived",
        split=split,
        answer=GoldAnswer(
            canonical=labels,
            entity_iris=[str(resource) for resource in resources],
        ),
        sparql=f"""SELECT DISTINCT ?answer WHERE {{
  VALUES ?country {{ {values} }}
  <{food}> <{GEOGRAPHICAL_AREA_PREDICATE}> ?country .
  OPTIONAL {{ ?country <{RDFS.label}> ?countryLabel . }}
  BIND(COALESCE(?countryLabel, STR(?country)) AS ?answer)
}}""",
        supporting_triples=_evidence_lines(graph, triples),
        source_iris=list(sources),
        food_iris=[str(food)],
    )


def _composition_question(
    graph: Graph,
    food: URIRef,
    food_label: str,
    split: str,
) -> BenchmarkQuestion | None:
    """Create a food-composition list question with component evidence."""
    components = sorted(
        {obj for obj in graph.objects(food, FOOD_COMPONENT_PREDICATE) if isinstance(obj, URIRef)},
        key=str,
    )
    named = [
        (component, graph.value(component, FOOD_COMPONENT_NAME_PREDICATE))
        for component in components
    ]
    labels = sorted({_readable(graph, name) for _, name in named if _readable(graph, name)})
    sources = _sources(graph, food, *components)
    if not labels or not sources:
        return None
    triples = [(food, FOOD_COMPONENT_PREDICATE, component) for component in components]
    triples.extend(
        (component, FOOD_COMPONENT_NAME_PREDICATE, name)
        for component, name in named
        if name is not None
    )
    triples.extend(_provenance_triples(graph, (food, *components), sources))
    question = _stable_wording(
        f"composition:{food}",
        (
            "Which nutritional components are reported for {food}?",
            "What nutritional components does {food} contain?",
            "What nutrients are listed for {food}?",
        ),
        food=food_label,
    )
    return BenchmarkQuestion(
        id=_question_id(QuestionCategory.FOOD_COMPOSITION, food),
        question=question,
        category=QuestionCategory.FOOD_COMPOSITION,
        difficulty="complex",
        origin="graph-derived",
        split=split,
        answer=GoldAnswer(
            canonical=labels,
            entity_iris=[str(component) for component in components],
        ),
        sparql=f"""SELECT DISTINCT ?name WHERE {{
  <{food}> <{FOOD_COMPONENT_PREDICATE}> ?component .
  ?component <{FOOD_COMPONENT_NAME_PREDICATE}> ?nameResource .
  OPTIONAL {{ ?nameResource <{RDFS.label}> ?nameLabel . }}
  BIND(COALESCE(?nameLabel, STR(?nameResource)) AS ?rawName)
  BIND(REPLACE(STR(?rawName), "_", " ") AS ?name)
}}""",
        supporting_triples=_evidence_lines(graph, triples),
        source_iris=list(sources),
        food_iris=[str(food)],
    )


def _comparison_questions(
    graph: Graph,
    facts: list[NumericFact],
    development_ratio: float,
) -> list[BenchmarkQuestion]:
    """Create valid pairwise comparisons with equal component, unit, and basis."""
    groups: dict[tuple[str, str, str], list[NumericFact]] = defaultdict(list)
    for fact in facts:
        groups[(
            fact.component_label.casefold(),
            _sparql_term(fact.unit_term),
            _sparql_term(fact.basis_term),
        )].append(fact)
    questions: list[BenchmarkQuestion] = []
    for group in groups.values():
        ordered = sorted(group, key=lambda fact: (str(fact.food), str(fact.component)))
        for left, right in zip(ordered[::2], ordered[1::2], strict=False):
            if left.food == right.food or left.value == right.value:
                continue
            split = _split_for_foods((left.food, right.food), development_ratio)
            if split is None:
                continue
            winner = left if left.value > right.value else right
            triples = []
            for fact in (left, right):
                component_term = graph.value(fact.component, FOOD_COMPONENT_NAME_PREDICATE)
                value_term = graph.value(fact.quantity, QUANTITY_VALUE_PREDICATE)
                triples.extend(
                    [
                        (fact.food, FOOD_COMPONENT_PREDICATE, fact.component),
                        (fact.component, FOOD_COMPONENT_NAME_PREDICATE, component_term),
                        (fact.component, FOOD_COMPONENT_VALUE_PREDICATE, fact.quantity),
                        (fact.quantity, QUANTITY_VALUE_PREDICATE, value_term),
                        (fact.quantity, QUANTITY_UNIT_PREDICATE, fact.unit_term),
                        (fact.food, SAMPLE_PREDICATE, fact.basis_term),
                    ]
                )
            sources = sorted(set(left.source_iris) | set(right.source_iris))
            for fact in (left, right):
                triples.extend(
                    _provenance_triples(
                        graph,
                        (fact.food, fact.component, fact.quantity),
                        fact.source_iris,
                    )
                )
            branches = []
            for fact in (left, right):
                branches.append(
                    f"""{{
    <{fact.food}> <{FOOD_COMPONENT_PREDICATE}> <{fact.component}> ;
        <{SAMPLE_PREDICATE}> {_sparql_term(fact.basis_term)} .
    <{fact.component}> <{FOOD_COMPONENT_VALUE_PREDICATE}> <{fact.quantity}> .
    <{fact.quantity}> <{QUANTITY_VALUE_PREDICATE}> ?value ;
        <{QUANTITY_UNIT_PREDICATE}> {_sparql_term(fact.unit_term)} .
    BIND(<{fact.food}> AS ?food)
  }}"""
                )
            sparql = (
                "SELECT ?food ?value WHERE {\n  "
                + "\n  UNION\n  ".join(branches)
                + "\n} ORDER BY DESC(?value) LIMIT 1"
            )
            questions.append(
                BenchmarkQuestion(
                    id=_question_id(
                        QuestionCategory.NUTRIENT_COMPARISON,
                        left.food,
                        right.food,
                        left.component_label.casefold(),
                        left.unit.casefold(),
                        left.basis.casefold(),
                    ),
                    question=(
                        f"Which food contains more {left.component_label}, "
                        f"{left.food_label} or {right.food_label}, when both are measured "
                        f"in {left.unit} on a {left.basis} basis?"
                    ),
                    category=QuestionCategory.NUTRIENT_COMPARISON,
                    difficulty="moderate",
                    origin="graph-derived",
                    split=split,
                    answer=GoldAnswer(
                        canonical=winner.food_label,
                        variants=[],
                        entity_iris=[str(winner.food)],
                    ),
                    sparql=sparql,
                    supporting_triples=_evidence_lines(graph, triples),
                    source_iris=sources,
                    food_iris=[str(left.food), str(right.food)],
                )
            )
    return questions


def _ranked_sample(
    questions: Iterable[BenchmarkQuestion],
    limit: int,
    seed: int,
    development_ratio: float,
    priority_food_iris: set[str] | None = None,
) -> list[BenchmarkQuestion]:
    """Select a deterministic sample stratified by development/test split.

    Args:
        questions: Candidate population for one category.
        limit: Maximum number of questions retained.
        seed: Hash-ranking seed.
        development_ratio: Target development proportion in the sample.
        priority_food_iris: Foods that must rank first when eligible.

    Returns:
        Hash-ranked sample with the requested split ratio when pools permit it.
    """
    priority_food_iris = priority_food_iris or set()
    ranked_by_split: dict[str, list[BenchmarkQuestion]] = {}
    for split in ("development", "test"):
        ranked_by_split[split] = sorted(
            (item for item in questions if item.split == split),
            key=lambda item: (
                not bool(set(item.food_iris) & priority_food_iris),
                hashlib.sha256(f"{seed}:{item.id}".encode("utf-8")).hexdigest(),
            ),
        )
    development_limit = round(limit * development_ratio)
    selected = [
        *ranked_by_split["development"][:development_limit],
        *ranked_by_split["test"][: limit - development_limit],
    ]
    if len(selected) < limit:
        selected_ids = {item.id for item in selected}
        remainder = sorted(
            (
                item
                for split_items in ranked_by_split.values()
                for item in split_items
                if item.id not in selected_ids
            ),
            key=lambda item: hashlib.sha256(
                f"{seed}:{item.id}".encode("utf-8")
            ).hexdigest(),
        )
        selected.extend(remainder[: limit - len(selected)])
    return selected


def generate_benchmark_candidates(
    graph: Graph,
    per_category: int = 100,
    seed: int = 42,
    development_ratio: float = 0.2,
) -> tuple[list[BenchmarkQuestion], dict[str, object]]:
    """Generate a deterministic benchmark requiring no manual review.

    Args:
        graph: Parsed immutable TSOTSAGraph release.
        per_category: Maximum candidates retained for each automatic category.
        seed: Hash-ranking seed recorded for reproducibility.
        development_ratio: Food-level proportion assigned to development.

    Returns:
        Automatically verified benchmark questions and generation statistics.
    """
    if per_category < 1:
        raise ValueError("per_category must be at least 1.")
    if not 0 < development_ratio < 1:
        raise ValueError("development_ratio must be between 0 and 1.")

    foods = selected_food_resources(graph)
    raw_labels = {food: food_display_label(graph, food) for food in foods}
    label_counts = Counter(label.casefold() for label in raw_labels.values() if label)
    labels = {
        food: label
        for food, label in raw_labels.items()
        if label and label_counts[label.casefold()] == 1
    }
    priority_food_iris = {
        str(food)
        for food, label in labels.items()
        if label.casefold() in CULTURAL_FOCUS_LABELS
    }
    facts = _numeric_facts(graph, foods, labels)
    candidates: dict[QuestionCategory, list[BenchmarkQuestion]] = defaultdict(list)

    facts_by_food: dict[URIRef, list[NumericFact]] = defaultdict(list)
    for fact in facts:
        facts_by_food[fact.food].append(fact)
    lookup_facts = [
        min(
            food_facts,
            key=lambda fact: hashlib.sha256(
                f"{seed}:{fact.food}:{fact.component}".encode("utf-8")
            ).hexdigest(),
        )
        for food_facts in facts_by_food.values()
    ]
    for fact in lookup_facts:
        split = _split_for_foods((fact.food,), development_ratio)
        if split:
            candidates[QuestionCategory.NUTRIENT_LOOKUP].append(
                _lookup_question(graph, fact, split)
            )
    candidates[QuestionCategory.NUTRIENT_COMPARISON].extend(
        _comparison_questions(graph, facts, development_ratio)
    )

    for food, label in sorted(labels.items(), key=lambda item: str(item[0])):
        split = _split_for_foods((food,), development_ratio)
        if split is None:
            continue
        composition = _composition_question(graph, food, label, split)
        if composition:
            candidates[QuestionCategory.FOOD_COMPOSITION].append(composition)
        ingredient = _ingredient_question(graph, food, label, split)
        if ingredient:
            candidates[QuestionCategory.INGREDIENT_RELATION].append(ingredient)
        geography = _country_question(graph, food, label, split)
        if geography:
            candidates[QuestionCategory.GEOGRAPHIC_PROVENANCE].append(geography)

    selected = [
        question
        for category in (
            QuestionCategory.NUTRIENT_LOOKUP,
            QuestionCategory.NUTRIENT_COMPARISON,
            QuestionCategory.FOOD_COMPOSITION,
            QuestionCategory.INGREDIENT_RELATION,
            QuestionCategory.GEOGRAPHIC_PROVENANCE,
        )
        for question in _ranked_sample(
            candidates[category],
            per_category,
            seed,
            development_ratio,
            priority_food_iris,
        )
    ]
    selected.sort(key=lambda item: item.id)
    summary = {
        "seed": seed,
        "development_ratio": development_ratio,
        "per_category": per_category,
        "selected_foods": len(foods),
        "foods_with_unambiguous_labels": len(labels),
        "ambiguous_or_missing_food_labels": len(foods) - len(labels),
        "cultural_focus_foods": sorted(priority_food_iris),
        "eligible_numeric_facts_with_explicit_basis": len(facts),
        "foods_eligible_for_numeric_lookup": len(facts_by_food),
        "available_candidates": {
            category.value: len(candidates[category])
            for category in candidates
        },
        "selected_candidates": dict(Counter(item.category.value for item in selected)),
        "split_counts": dict(Counter(item.split for item in selected)),
        "unique_foods_in_selected_candidates": len(
            {food for item in selected for food in item.food_iris}
        ),
        "automatic_categories": [
            category.value
            for category in (
                QuestionCategory.NUTRIENT_LOOKUP,
                QuestionCategory.NUTRIENT_COMPARISON,
                QuestionCategory.FOOD_COMPOSITION,
                QuestionCategory.INGREDIENT_RELATION,
                QuestionCategory.GEOGRAPHIC_PROVENANCE,
            )
        ],
        "automatic_quality_policy": {
            "ingredient_relation": (
                "Keep only complete ingredient sets with two or more typed ingredient "
                "resources, one clean common name each, and no preparation descriptors."
            ),
            "geographic_provenance": (
                "Keep only explicit country links whose labels match the pinned African "
                "country vocabulary."
            ),
            "food_composition": (
                "Keep only named component resources with explicit source provenance."
            ),
        },
        "question_wording_policy": (
            "Primary benchmark questions are system-neutral and do not name "
            "TSOTSAGraph or any evaluated method."
        ),
        "food_label_policy": (
            "Display labels prefer ORKG common names; known dataset suffixes and "
            "terminal curation indices are removed only from displayed fallback labels. "
            "Food IRIs and provenance remain unchanged."
        ),
    }
    return selected, summary


def write_benchmark_candidates(
    questions: list[BenchmarkQuestion],
    output_file: Path,
) -> None:
    """Write benchmark candidates as deterministic UTF-8 JSONL.

    Args:
        questions: Validated candidates to serialize.
        output_file: Destination JSONL file.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as stream:
        for question in questions:
            stream.write(question.model_dump_json(exclude_none=True))
            stream.write("\n")


def write_benchmark_splits(
    questions: list[BenchmarkQuestion],
    development_output: Path,
    test_output: Path,
) -> dict[str, int]:
    """Write deterministic development and test benchmark partitions.

    Args:
        questions: Complete benchmark whose records already declare a split.
        development_output: Destination for development questions.
        test_output: Destination for held-out test questions.

    Returns:
        Number of questions written to each partition.
    """
    partitions = {
        "development": (
            development_output,
            [question for question in questions if question.split == "development"],
        ),
        "test": (
            test_output,
            [question for question in questions if question.split == "test"],
        ),
    }
    for output_file, records in partitions.values():
        write_benchmark_candidates(records, output_file)
    return {name: len(records) for name, (_, records) in partitions.items()}
