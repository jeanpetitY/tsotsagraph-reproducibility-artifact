from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rdflib import Graph, Literal, URIRef

from assistant.kg.vocabulary import (
    COMMON_NAME_PREDICATE,
    CONTRIBUTION_CLASS,
    DESCRIPTION_PREDICATES,
    FOOD_CLASS,
    FOOD_COMPONENT_NAME_PREDICATE,
    FOOD_COMPONENT_PREDICATE,
    FOOD_COMPONENT_VALUE_PREDICATE,
    FOOD_IMAGE_PREDICATE,
    FAO_WEST_AFRICA_CLASS,
    GEOGRAPHICAL_AREA_PREDICATE,
    HAS_INGREDIENT_PREDICATE,
    QUANTITY_UNIT_PREDICATE,
    QUANTITY_VALUE_PREDICATE,
    RAW_FOOD_CLASS,
    RDF,
    RDFS,
    USDA_FOOD_INGREDIENT_PREDICATE,
    USDA_FOOD_CLASS,
    VALUE_STATUS_PREDICATE,
    local_id,
    resource_iri,
)


@dataclass(frozen=True)
class Entity:
    iri: str
    label: str
    kind: str | None = None
    score: float | None = None


class KnowledgeGraphStore:
    def __init__(self, graph_file: Path | Graph, graph_format: str = "ttl") -> None:
        """Initialize graph lookup indexes from a file or parsed graph.

        Args:
            graph_file: Immutable RDF file or an already parsed graph.
            graph_format: RDF parser format used when ``graph_file`` is a path.
        """
        self.graph_file = graph_file if isinstance(graph_file, Path) else None
        self.graph_format = graph_format
        self.graph = graph_file if isinstance(graph_file, Graph) else Graph()
        if isinstance(graph_file, Path):
            self.graph.parse(graph_file, format=graph_format)
        self._label_index: dict[str, list[URIRef]] = defaultdict(list)
        self._foods_cache: set[URIRef] | None = None
        self._build_label_index()

    def _build_label_index(self) -> None:
        for subject, label in self.graph.subject_objects(RDFS.label):
            if isinstance(subject, URIRef) and isinstance(label, Literal):
                normalized = self.normalize(str(label))
                if normalized:
                    self._label_index[normalized].append(subject)

    def resolve_entities(self, query: str, limit: int = 10) -> list[Entity]:
        normalized_query = self.normalize(query)
        if not normalized_query:
            return []

        scored: list[tuple[int, URIRef]] = []
        for normalized_label, subjects in self._label_index.items():
            score = self._text_score(normalized_query, normalized_label)
            if score <= 0:
                continue
            for subject in subjects:
                scored.append((score, subject))

        unique: dict[str, tuple[int, URIRef]] = {}
        for score, subject in scored:
            key = str(subject)
            if key not in unique or score > unique[key][0]:
                unique[key] = (score, subject)

        ordered = sorted(unique.values(), key=lambda item: item[0], reverse=True)
        return [
            Entity(
                iri=str(subject),
                label=self.label(subject),
                kind=self.entity_kind(subject),
                score=float(score),
            )
            for score, subject in ordered[:limit]
        ]

    def foods_by_country(self, country: str, limit: int = 20) -> list[dict[str, Any]]:
        country_iris = {
            subject
            for subject, label in self.graph.subject_objects(RDFS.label)
            if isinstance(subject, URIRef)
            and isinstance(label, Literal)
            and country.casefold() in str(label).casefold()
        }
        foods = []
        seen = set()
        for country_iri in country_iris:
            for food in self.graph.subjects(GEOGRAPHICAL_AREA_PREDICATE, country_iri):
                if not isinstance(food, URIRef) or str(food) in seen:
                    continue
                if not self.is_food(food):
                    continue
                seen.add(str(food))
                foods.append(self.food_summary(food))
        return sorted(foods, key=lambda item: item["label"])[:limit]

    def nutrition_for_food_query(self, query: str, limit: int = 20) -> dict[str, Any] | None:
        food = self.best_food_match(query)
        if food is None:
            return None
        return {
            **self.food_summary(food),
            "components": self.food_components(food, limit=limit),
        }

    def meals_with_ingredient(self, ingredient_query: str, limit: int = 20) -> list[dict[str, Any]]:
        normalized = self.normalize(ingredient_query)
        matches = []
        seen = set()
        for food in self.foods():
            direct_ingredients = self.ingredient_labels(food)
            usda_ingredients = [
                str(value)
                for value in self.graph.objects(food, USDA_FOOD_INGREDIENT_PREDICATE)
                if isinstance(value, Literal)
            ]
            haystack = " ".join([*direct_ingredients, *usda_ingredients]).casefold()
            if normalized not in self.normalize(haystack):
                continue
            if str(food) in seen:
                continue
            seen.add(str(food))
            matches.append(
                {
                    **self.food_summary(food),
                    "matched_ingredients": direct_ingredients[:8],
                    "ingredient_text": usda_ingredients[0][:500] if usda_ingredients else "",
                }
            )
        return sorted(matches, key=lambda item: item["label"])[:limit]

    def food_components(self, food: URIRef, limit: int = 30) -> list[dict[str, str]]:
        """Return structured nutritional component facts for a food.

        Args:
            food: Food resource whose direct components are read.
            limit: Maximum number of component facts returned.

        Returns:
            Component names, numeric values, units, statuses, and evidence IRIs.
        """
        components = []
        for component in self.graph.objects(food, FOOD_COMPONENT_PREDICATE):
            if not isinstance(component, URIRef):
                continue
            name = self.first_readable(component, FOOD_COMPONENT_NAME_PREDICATE)
            if not name:
                name = self.label(component).split("_")[-1]
            quantities = list(self.graph.objects(component, FOOD_COMPONENT_VALUE_PREDICATE))
            if not quantities:
                components.append(
                    {"name": name, "value": "", "unit": "", "status": "", "iri": str(component)}
                )
                continue
            for quantity in quantities:
                numeric_value = self.first_readable(quantity, QUANTITY_VALUE_PREDICATE)
                unit = self.first_readable(quantity, QUANTITY_UNIT_PREDICATE)
                status = self.first_readable(quantity, VALUE_STATUS_PREDICATE)
                rendered_value = " ".join(part for part in (numeric_value, unit) if part)
                components.append(
                    {
                        "name": name,
                        "value": rendered_value,
                        "numeric_value": numeric_value,
                        "unit": unit,
                        "status": status,
                        "iri": str(component),
                        "quantity_iri": str(quantity),
                    }
                )
        return sorted(components, key=lambda item: item["name"])[:limit]

    def ingredient_labels(self, food: URIRef) -> list[str]:
        labels = []
        for ingredient in self.graph.objects(food, HAS_INGREDIENT_PREDICATE):
            readable = self.readable_value(ingredient)
            if readable:
                labels.append(readable)
        return sorted(set(labels))

    def food_summary(self, food: URIRef) -> dict[str, Any]:
        return {
            "iri": str(food),
            "id": local_id(str(food)),
            "label": self.label(food),
            "description": self.description(food),
            "country": self.country_labels(food),
            "ingredients": self.ingredient_labels(food)[:10],
            "images": self.image_values(food)[:3],
        }

    def best_food_match(self, query: str) -> URIRef | None:
        direct_food = self.best_food_label_match(query)
        if direct_food is not None:
            return direct_food

        matches = self.resolve_entities(query, limit=30)
        for match in matches:
            iri = resource_iri(match.iri)
            if self.is_food(iri):
                return iri
        return None

    def best_food_label_match(self, query: str) -> URIRef | None:
        normalized = self.normalize(query)
        best_score = 0
        best_food = None
        for food in self.foods():
            searchable = " ".join(
                [
                    self.label(food),
                    *(
                        self.readable_value(value)
                        for value in self.graph.objects(food, COMMON_NAME_PREDICATE)
                    ),
                ]
            )
            normalized_label = self.normalize(self.label(food))
            normalized_searchable = self.normalize(searchable)
            score = self._text_score(normalized, normalized_searchable)
            if normalized_label.startswith(normalized):
                score += 50
            if any(self.graph.objects(food, FOOD_COMPONENT_PREDICATE)):
                score += 100
            if score <= best_score:
                continue
            best_score = score
            best_food = food
        return best_food

    def foods(self) -> set[URIRef]:
        """Return foods selected by the release export policy.

        Returns:
            Food contributions plus explicitly selected USDA, raw-food, and
            FAO West Africa resources. Generated name resources are excluded.
        """
        if self._foods_cache is not None:
            return set(self._foods_cache)
        foods = {
            food
            for food in self.graph.subjects(RDF.type, FOOD_CLASS)
            if isinstance(food, URIRef)
            and (food, RDF.type, CONTRIBUTION_CLASS) in self.graph
        }
        for food_class in (USDA_FOOD_CLASS, RAW_FOOD_CLASS, FAO_WEST_AFRICA_CLASS):
            foods.update(
                food
                for food in self.graph.subjects(RDF.type, food_class)
                if isinstance(food, URIRef)
            )
        self._foods_cache = foods
        return set(foods)

    def is_food(self, value: URIRef) -> bool:
        """Check whether a resource belongs to the exported food population.

        Args:
            value: RDF resource to classify.

        Returns:
            ``True`` when the resource satisfies the release selection policy.
        """
        return value in self.foods()

    def label(self, value: URIRef) -> str:
        label = self.graph.value(value, RDFS.label)
        if isinstance(label, Literal) and str(label).strip():
            return str(label).strip()
        return local_id(str(value))

    def description(self, value: URIRef) -> str:
        for predicate in DESCRIPTION_PREDICATES:
            for description in self.graph.objects(value, predicate):
                if isinstance(description, Literal) and str(description).strip():
                    return str(description).strip()
        return ""

    def country_labels(self, food: URIRef) -> list[str]:
        labels = []
        for country in self.graph.objects(food, GEOGRAPHICAL_AREA_PREDICATE):
            readable = self.readable_value(country)
            if readable:
                labels.append(readable)
        return sorted(set(labels))

    def image_values(self, food: URIRef) -> list[str]:
        return [
            str(value)
            for value in self.graph.objects(food, FOOD_IMAGE_PREDICATE)
            if isinstance(value, Literal)
        ]

    def first_readable(self, subject: URIRef, predicate: URIRef) -> str:
        for value in self.graph.objects(subject, predicate):
            readable = self.readable_value(value)
            if readable:
                return readable
        return ""

    def readable_value(self, value: object) -> str:
        if isinstance(value, URIRef):
            return self.label(value)
        if isinstance(value, Literal):
            return str(value).strip()
        return ""

    def entity_kind(self, value: URIRef) -> str | None:
        if self.is_food(value):
            return "food"
        return None

    @staticmethod
    def normalize(value: str) -> str:
        return " ".join(value.casefold().replace(",", " ").split())

    @staticmethod
    def _text_score(query: str, label: str) -> int:
        if query == label:
            return 100
        if query in label:
            return 80
        query_tokens = set(query.split())
        label_tokens = set(label.split())
        overlap = query_tokens & label_tokens
        if not overlap:
            return 0
        return len(overlap) * 10
