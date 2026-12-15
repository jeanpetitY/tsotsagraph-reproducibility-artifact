from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Iterator

from rdflib import Graph, Literal, URIRef

from indexation.records import IndexRecord
from indexation.vocabulary import (
    BEVERAGE_CLASS,
    COMMON_NAME_PREDICATE,
    CONTRIBUTION_CLASS,
    FAO_WEST_AFRICA_CLASS,
    FOOD_CLASS,
    FOOD_COMPONENT_CLASS,
    FOOD_COMPONENT_NAME_PREDICATE,
    FOOD_COMPONENT_PREDICATE,
    FOOD_COMPONENT_VALUE_PREDICATE,
    FOOD_INGREDIENT_CLASS,
    FOOD_NAME_PREDICATE,
    FRUIT_CLASS,
    INDEXED_ROOT_CLASSES,
    ORKG_CLASS_PREFIX,
    ORKG_PREDICATE_PREFIX,
    ORKG_RESOURCE_PREFIX,
    GEOGRAPHICAL_AREA_PREDICATE,
    HAS_DESCRIPTION_PREDICATE,
    HAS_INGREDIENT_PREDICATE,
    LOCAL_NAME_PREDICATE,
    NUMERIC_VALUE_PREDICATE,
    RAW_FOOD_CLASS,
    RDF,
    RDFS,
    SAMPLE_PREDICATE,
    USDA_CLASS,
    USDA_FOOD_INGREDIENT_PREDICATE,
    USDA_FOOD_NAME_PREDICATE,
    UNIT_PREDICATE,
    VEGETABLE_CLASS,
    is_orkg_iri,
    local_id,
)

PROV_WAS_DERIVED_FROM = URIRef("http://www.w3.org/ns/prov#wasDerivedFrom")


NAME_PREDICATE_LABELS = {
    "also known as",
    "common name",
    "food name",
    "local name",
    "scientific name",
    "usda food name",
}

MAX_NUTRITION_SECTION_CHARS = 1200


class GraphRecordExtractor:
    def __init__(self, graph: Graph) -> None:
        self.graph = graph
        self.predicate_labels = {
            predicate: self.label_for(predicate)
            for predicate in set(graph.predicates(None, None))
            if isinstance(predicate, URIRef)
        }

    @classmethod
    def from_file(cls, graph_file: str, graph_format: str = "ttl") -> "GraphRecordExtractor":
        graph = Graph()
        graph.parse(graph_file, format=graph_format)
        return cls(graph)

    def iter_records(self, kinds: set[str] | None = None) -> Iterator[IndexRecord]:
        selected = kinds or {"food", "component", "ingredient", "class", "predicate"}
        if "food" in selected:
            yield from self.iter_food_records()
        if "component" in selected:
            yield from self.iter_component_records()
        if "ingredient" in selected:
            yield from self.iter_ingredient_records()
        if "class" in selected:
            yield from self.iter_class_records()
        if "predicate" in selected:
            yield from self.iter_predicate_records()

    def iter_food_records(self) -> Iterator[IndexRecord]:
        """Yield retrieval sections for every selected food resource."""
        for resource in sorted(self.selected_foods(), key=str):
            yield from self.build_food_section_records(resource)

    def build_food_section_records(self, resource: URIRef) -> Iterator[IndexRecord]:
        """Build focused profile, nutrition, ingredient, geography, and provenance records.

        Args:
            resource: ORKG IRI of the food for which retrieval records are built.

        Yields:
            One stable profile record and one record for each non-empty factual
            section. All records retain the same food IRI and differ by section.
        """
        rdf_label = self.label_for(resource)
        label = self.preferred_food_label(resource)
        aliases = self.aliases_for(resource)
        class_labels = self.class_labels_for(resource)
        description = self.food_description(resource)
        ingredient_facts = self.ingredient_facts_for(resource)
        ingredients = tuple(
            sorted({fact["label"] for fact in ingredient_facts}, key=self.text_sort_key)
        )
        nutrition_facts = self.nutrition_facts_for(resource)
        area_pairs = self.linked_resource_pairs(resource, GEOGRAPHICAL_AREA_PREDICATE)
        areas = tuple(label_value for _, label_value in area_pairs)
        source_pairs = self.provenance_sources_for(resource)
        source_iris = tuple(iri for iri, _ in source_pairs)
        source_labels = tuple(label_value for _, label_value in source_pairs)

        common_metadata = {
            "food_iri": str(resource),
            "food_id": local_id(str(resource)),
            "rdf_label": rdf_label,
            "component_count": len(nutrition_facts),
            "ingredient_count": len(ingredients),
        }

        profile_text = self.join_parts(
            [
                f"Food profile: {label}.",
                self.format_list("Aliases", aliases),
                self.format_list("Classes", class_labels),
                f"Description: {description}." if description else "",
                f"ORKG resource id: {local_id(str(resource))}.",
            ]
        )
        yield self.food_section_record(
            resource=resource,
            section="profile",
            label=label,
            text=profile_text,
            aliases=aliases,
            classes=class_labels,
            metadata=common_metadata,
        )

        if nutrition_facts:
            nutrition_chunks = self.chunk_nutrition_facts(label, nutrition_facts)
            for chunk_index, chunk in enumerate(nutrition_chunks, start=1):
                section = (
                    "nutrition"
                    if len(nutrition_chunks) == 1
                    else f"nutrition-{chunk_index:03d}"
                )
                facts = "; ".join(str(fact["text"]) for fact in chunk)
                metadata = {
                    **common_metadata,
                    "section_type": "nutrition",
                    "chunk_index": chunk_index,
                    "chunk_count": len(nutrition_chunks),
                    "chunk_component_count": len(chunk),
                    "components": [str(fact["name"]) for fact in chunk],
                    "component_iris": sorted(
                        {
                            str(fact["component_iri"])
                            for fact in chunk
                            if fact["component_iri"]
                        }
                    ),
                    "quantity_iris": sorted(
                        {
                            str(fact["quantity_iri"])
                            for fact in chunk
                            if fact["quantity_iri"]
                        }
                    ),
                    "samples": sorted(
                        {
                            str(fact["sample"])
                            for fact in chunk
                            if fact["sample"]
                        }
                    ),
                }
                yield self.food_section_record(
                    resource=resource,
                    section=section,
                    label=label,
                    text=f"Nutritional composition of {label}: {facts}.",
                    aliases=aliases,
                    classes=class_labels,
                    metadata=metadata,
                )

        if ingredients:
            yield self.food_section_record(
                resource=resource,
                section="ingredients",
                label=label,
                text=f"Ingredients of {label}: {', '.join(ingredients)}.",
                aliases=aliases,
                classes=class_labels,
                metadata={
                    **common_metadata,
                    "ingredients": list(ingredients),
                    "ingredient_iris": sorted(
                        {
                            str(fact["ingredient_iri"])
                            for fact in ingredient_facts
                            if fact["ingredient_iri"]
                        }
                    ),
                },
            )

        if areas:
            yield self.food_section_record(
                resource=resource,
                section="geography",
                label=label,
                text=f"Geographical areas associated with {label}: {', '.join(areas)}.",
                aliases=aliases,
                classes=class_labels,
                metadata={
                    **common_metadata,
                    "geographical_areas": list(areas),
                    "geographical_area_iris": [iri for iri, _ in area_pairs if iri],
                },
            )

        if source_pairs:
            source_descriptions = "; ".join(
                f"{source_label} ({source_iri})"
                for source_iri, source_label in source_pairs
            )
            yield self.food_section_record(
                resource=resource,
                section="provenance",
                label=label,
                text=f"Provenance of {label}: derived from {source_descriptions}.",
                aliases=aliases,
                classes=class_labels,
                metadata={
                    **common_metadata,
                    "source_iris": list(source_iris),
                    "source_labels": list(source_labels),
                },
            )

    def food_section_record(
        self,
        resource: URIRef,
        section: str,
        label: str,
        text: str,
        aliases: tuple[str, ...],
        classes: tuple[str, ...],
        metadata: dict[str, object],
    ) -> IndexRecord:
        """Create a deterministic food section record.

        Args:
            resource: Food resource represented by the record.
            section: Retrieval section name used in the point identity.
            label: Human-readable food name.
            text: Canonical text sent to the embedding model.
            aliases: Alternative food names used for retrieval and rendering.
            classes: RDF class labels attached to the food.
            metadata: Filterable RDF-derived payload fields.

        Returns:
            A food record whose hash changes exactly when its canonical section
            content changes.
        """
        canonical = json.dumps(
            {"text": text, "metadata": metadata},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return IndexRecord(
            kind="food",
            iri=str(resource),
            label=label,
            text=text,
            content_hash=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            section=section,
            aliases=aliases,
            classes=classes,
            metadata={"section_type": section.split("-", 1)[0], **metadata},
        )

    @staticmethod
    def chunk_nutrition_facts(
        label: str,
        facts: tuple[dict[str, str | None], ...],
        max_chars: int = MAX_NUTRITION_SECTION_CHARS,
    ) -> tuple[tuple[dict[str, str | None], ...], ...]:
        """Partition nutrition facts before the embedding model can truncate them.

        Args:
            label: Food name repeated at the beginning of every chunk.
            facts: Deterministically ordered nutrition fact dictionaries.
            max_chars: Approximate maximum text length for each retrieval point.

        Returns:
            Ordered fact chunks. A single unusually long fact remains intact so
            no RDF evidence is silently discarded.
        """
        prefix_length = len(f"Nutritional composition of {label}: ")
        chunks: list[list[dict[str, str | None]]] = []
        current: list[dict[str, str | None]] = []
        current_length = prefix_length
        for fact in facts:
            fact_length = len(str(fact["text"])) + (2 if current else 1)
            if current and current_length + fact_length > max_chars:
                chunks.append(current)
                current = []
                current_length = prefix_length
            current.append(fact)
            current_length += fact_length
        if current:
            chunks.append(current)
        return tuple(tuple(chunk) for chunk in chunks)

    def preferred_food_label(self, resource: URIRef) -> str:
        """Return a user-facing food name, preferring curated name properties.

        Args:
            resource: Food resource whose display label is requested.

        Returns:
            The first common, food, or local name, falling back to `rdfs:label`.
        """
        for predicate in (
            COMMON_NAME_PREDICATE,
            FOOD_NAME_PREDICATE,
            LOCAL_NAME_PREDICATE,
            USDA_FOOD_NAME_PREDICATE,
        ):
            values = sorted(
                filter(None, (self.readable_value(value) for value in self.graph.objects(resource, predicate))),
                key=self.text_sort_key,
            )
            if values:
                return values[0]
        return self.label_for(resource)

    def food_description(self, resource: URIRef) -> str | None:
        """Return an explicit description attached to a food, when present.

        Args:
            resource: Food resource to inspect.

        Returns:
            The first readable description value, or `None`.
        """
        descriptions = {
            description
            for value in self.graph.objects(resource, HAS_DESCRIPTION_PREDICATE)
            if (description := self.readable_value(value))
        }
        if descriptions:
            return min(descriptions, key=self.text_sort_key)
        return self.first_literal_by_predicate_label(resource, {"description"})

    def nutrition_facts_for(self, food: URIRef) -> tuple[dict[str, str | None], ...]:
        """Extract component names, values, units, and sample bases for a food.

        Args:
            food: Food resource whose nutritional observations are inspected.

        Returns:
            Deterministically ordered fact dictionaries. Components lacking a
            numeric value remain represented as reported with no value.
        """
        facts = []
        for component in self.graph.objects(food, FOOD_COMPONENT_PREDICATE):
            if not isinstance(component, URIRef):
                continue
            names = tuple(
                filter(
                    None,
                    (
                        self.readable_value(value)
                        for value in self.graph.objects(component, FOOD_COMPONENT_NAME_PREDICATE)
                    ),
                )
            )
            if not names:
                continue
            quantity = self.graph.value(component, FOOD_COMPONENT_VALUE_PREDICATE)
            value = (
                self.readable_value(self.graph.value(quantity, NUMERIC_VALUE_PREDICATE))
                if quantity is not None
                else None
            )
            unit = (
                self.readable_value(self.graph.value(quantity, UNIT_PREDICATE))
                if quantity is not None
                else None
            )
            sample = self.readable_value(self.graph.value(component, SAMPLE_PREDICATE))
            for name in names:
                value_text = "value not provided"
                if value is not None:
                    value_text = f"{value} {unit}".strip() if unit else value
                elif unit:
                    value_text = f"value not provided; unit {unit}"
                sample_text = f"; sample or basis: {sample}" if sample else ""
                facts.append(
                    {
                        "name": name,
                        "component_iri": str(component),
                        "quantity_iri": (
                            str(quantity) if isinstance(quantity, URIRef) else None
                        ),
                        "value": value,
                        "unit": unit,
                        "sample": sample,
                        "text": f"{name}: {value_text}{sample_text}",
                    }
                )
        return tuple(
            sorted(
                facts,
                key=lambda fact: (
                    *self.text_sort_key(str(fact["name"])),
                    *self.text_sort_key(str(fact["text"])),
                ),
            )
        )

    def ingredient_facts_for(
        self, resource: URIRef
    ) -> tuple[dict[str, str | None], ...]:
        """Extract ingredient labels together with their evidence IRIs.

        Args:
            resource: Food resource whose ingredient assertions are inspected.

        Returns:
            Deterministically ordered ingredient facts. Literal USDA ingredient
            text is retained with no ingredient IRI.
        """
        facts: list[dict[str, str | None]] = []
        for ingredient in self.graph.objects(resource, HAS_INGREDIENT_PREDICATE):
            ingredient_iri = str(ingredient) if isinstance(ingredient, URIRef) else None
            if isinstance(ingredient, URIRef):
                common_names = self.linked_labels(ingredient, COMMON_NAME_PREDICATE)
                labels = common_names or (self.label_for(ingredient),)
            else:
                readable = self.readable_value(ingredient)
                labels = (readable,) if readable else ()
            facts.extend(
                {"label": label, "ingredient_iri": ingredient_iri}
                for label in labels
            )
        for ingredient in self.graph.objects(resource, USDA_FOOD_INGREDIENT_PREDICATE):
            label = self.readable_value(ingredient)
            if label:
                facts.append({"label": label, "ingredient_iri": None})
        return tuple(
            sorted(
                facts,
                key=lambda fact: (
                    *self.text_sort_key(str(fact["label"])),
                    str(fact["ingredient_iri"] or ""),
                ),
            )
        )

    def linked_labels(self, resource: URIRef, predicate: URIRef) -> tuple[str, ...]:
        """Return sorted readable values connected through one predicate.

        Args:
            resource: Subject resource to inspect.
            predicate: RDF predicate selecting the desired values.

        Returns:
            Unique human-readable object values in deterministic order.
        """
        labels = {
            label
            for value in self.graph.objects(resource, predicate)
            if (label := self.readable_value(value))
        }
        return tuple(sorted(labels, key=self.text_sort_key))

    def linked_resource_pairs(
        self, resource: URIRef, predicate: URIRef
    ) -> tuple[tuple[str | None, str], ...]:
        """Return linked values as deterministic IRI and label pairs.

        Args:
            resource: Subject resource to inspect.
            predicate: RDF predicate selecting linked evidence values.

        Returns:
            Unique `(IRI, label)` pairs. Literal values have a null IRI.
        """
        pairs = {
            (
                str(value) if isinstance(value, URIRef) else None,
                label,
            )
            for value in self.graph.objects(resource, predicate)
            if (label := self.readable_value(value))
        }
        return tuple(
            sorted(
                pairs,
                key=lambda pair: (*self.text_sort_key(pair[1]), pair[0] or ""),
            )
        )

    def provenance_sources_for(self, food: URIRef) -> tuple[tuple[str, str], ...]:
        """Collect direct and observation-level provenance for a food.

        Args:
            food: Food resource whose supporting source resources are requested.

        Returns:
            Sorted `(source IRI, source label)` pairs from the food, its
            nutritional observations, and its ingredient observations.
        """
        subjects = {food}
        subjects.update(
            value
            for predicate in (FOOD_COMPONENT_PREDICATE, HAS_INGREDIENT_PREDICATE)
            for value in self.graph.objects(food, predicate)
            if isinstance(value, URIRef)
        )
        sources = {
            source
            for subject in subjects
            for source in self.graph.objects(subject, PROV_WAS_DERIVED_FROM)
            if isinstance(source, URIRef)
        }
        return tuple(sorted(((str(source), self.label_for(source)) for source in sources)))

    def iter_component_records(self) -> Iterator[IndexRecord]:
        component_classes = self.class_descendants(FOOD_COMPONENT_CLASS)
        components_by_name: dict[str, dict[str, object]] = defaultdict(
            lambda: {
                "label": "",
                "aliases": set(),
                "iris": set(),
                "source_resources": set(),
            }
        )

        for resource in sorted(self.resources_typed_as(component_classes), key=str):
            for component_name in self.graph.objects(resource, FOOD_COMPONENT_NAME_PREDICATE):
                label = self.readable_value(component_name)
                if not label:
                    continue

                key = self.normalize_text(label)
                entry = components_by_name[key]
                entry["label"] = entry["label"] or label
                entry["aliases"].add(label)
                entry["source_resources"].add(str(resource))
                if isinstance(component_name, URIRef):
                    entry["iris"].add(str(component_name))

        for key, entry in sorted(components_by_name.items()):
            aliases = tuple(sorted(str(alias) for alias in entry["aliases"]))
            label = min(aliases, key=self.text_sort_key)
            source_resources = tuple(sorted(str(iri) for iri in entry["source_resources"]))
            iris = sorted(str(iri) for iri in entry["iris"])
            iri = iris[0] if iris else self.synthetic_iri("component", key)
            text = self.join_parts(
                [
                    f"Food component: {label}.",
                    self.format_list("Aliases", aliases),
                    "Used as a nutritional component in the TSOTSA food knowledge graph.",
                ]
            )
            yield IndexRecord(
                kind="component",
                iri=iri,
                label=label,
                aliases=aliases,
                classes=("Food component",),
                text=text,
                content_hash=self.name_record_hash(key, aliases, source_resources),
                metadata={"occurrence_count": len(source_resources)},
            )

    def iter_ingredient_records(self) -> Iterator[IndexRecord]:
        ingredient_classes = self.class_descendants(FOOD_INGREDIENT_CLASS)
        ingredients_by_name: dict[str, dict[str, object]] = defaultdict(
            lambda: {
                "label": "",
                "aliases": set(),
                "iris": set(),
                "source_resources": set(),
            }
        )

        for resource in sorted(self.resources_typed_as(ingredient_classes), key=str):
            for common_name in self.graph.objects(resource, COMMON_NAME_PREDICATE):
                label = self.readable_value(common_name)
                if not label:
                    continue

                key = self.normalize_text(label)
                entry = ingredients_by_name[key]
                entry["label"] = entry["label"] or label
                entry["aliases"].add(label)
                entry["source_resources"].add(str(resource))
                if isinstance(common_name, URIRef):
                    entry["iris"].add(str(common_name))

        for key, entry in sorted(ingredients_by_name.items()):
            aliases = tuple(sorted(str(alias) for alias in entry["aliases"]))
            label = min(aliases, key=self.text_sort_key)
            source_resources = tuple(sorted(str(iri) for iri in entry["source_resources"]))
            iris = sorted(str(iri) for iri in entry["iris"])
            iri = iris[0] if iris else self.synthetic_iri("ingredient", key)
            text = self.join_parts(
                [
                    f"Food ingredient: {label}.",
                    self.format_list("Aliases", aliases),
                    "Used as a food ingredient in the TSOTSA food knowledge graph.",
                ]
            )
            yield IndexRecord(
                kind="ingredient",
                iri=iri,
                label=label,
                aliases=aliases,
                classes=("Food ingredient",),
                text=text,
                content_hash=self.name_record_hash(key, aliases, source_resources),
                metadata={"occurrence_count": len(source_resources)},
            )

    def iter_class_records(self) -> Iterator[IndexRecord]:
        classes: set[URIRef] = set()
        for root_class in INDEXED_ROOT_CLASSES:
            classes.update(self.class_descendants(root_class))

        for resource in sorted(classes, key=str):
            label = self.label_for(resource)
            parent_labels = tuple(
                sorted(
                    (
                        self.label_for(parent)
                        for parent in self.graph.objects(resource, RDFS.subClassOf)
                        if isinstance(parent, URIRef)
                    ),
                    key=self.text_sort_key,
                )
            )
            text = self.join_parts(
                [
                    f"Class: {label}.",
                    self.format_list("Parent classes", parent_labels),
                    f"ORKG class id: {local_id(str(resource))}.",
                ]
            )
            yield IndexRecord(
                kind="class",
                iri=str(resource),
                label=label,
                aliases=(),
                classes=parent_labels,
                text=text,
                content_hash=self.content_hash(resource),
            )

    def iter_predicate_records(self) -> Iterator[IndexRecord]:
        used_predicates = {
            predicate
            for predicate in self.graph.predicates(None, None)
            if isinstance(predicate, URIRef)
            and str(predicate).startswith(ORKG_PREDICATE_PREFIX)
        }
        for resource in sorted(used_predicates, key=str):
            label = self.label_for(resource)
            text = self.join_parts(
                [
                    f"Predicate: {label}.",
                    f"ORKG predicate id: {local_id(str(resource))}.",
                    "Used as a graph relationship in the TSOTSA food knowledge graph.",
                ]
            )
            yield IndexRecord(
                kind="predicate",
                iri=str(resource),
                label=label,
                text=text,
                content_hash=self.content_hash(resource),
            )

    def build_resource_record(self, kind: str, resource: URIRef) -> IndexRecord:
        label = self.label_for(resource)
        aliases = self.aliases_for(resource)
        class_labels = self.class_labels_for(resource)
        components = self.component_labels_for_food(resource) if kind == "food" else ()
        ingredients = self.ingredient_labels_for(resource)
        description = self.first_literal_by_predicate_label(resource, {"description"})

        text = self.join_parts(
            [
                f"{kind.title()}: {label}.",
                self.format_list("Aliases", aliases),
                self.format_list("Classes", class_labels),
                f"Description: {description}." if description else "",
                self.format_list("Components", components),
                self.format_list("Ingredients", ingredients),
                f"ORKG resource id: {local_id(str(resource))}.",
            ]
        )

        metadata = {
            "component_count": len(components),
            "ingredient_count": len(ingredients),
        }
        if description:
            metadata["description"] = description

        return IndexRecord(
            kind=kind,
            iri=str(resource),
            label=label,
            aliases=aliases,
            classes=class_labels,
            text=text,
            content_hash=self.content_hash(resource, include_linked=kind == "food"),
            metadata=metadata,
        )

    def class_descendants(self, root_class: URIRef) -> set[URIRef]:
        descendants = {root_class}
        pending = [root_class]
        while pending:
            parent = pending.pop()
            for child in self.graph.subjects(RDFS.subClassOf, parent):
                if isinstance(child, URIRef) and child not in descendants:
                    descendants.add(child)
                    pending.append(child)
        return descendants

    def resources_typed_as(self, classes: Iterable[URIRef]) -> set[URIRef]:
        resources: set[URIRef] = set()
        for class_iri in classes:
            for resource in self.graph.subjects(RDF.type, class_iri):
                if isinstance(resource, URIRef) and str(resource).startswith(ORKG_RESOURCE_PREFIX):
                    resources.add(resource)
        return resources

    def selected_foods(self) -> set[URIRef]:
        selected_foods = {
            resource
            for resource in self.graph.subjects(RDF.type, FOOD_CLASS)
            if isinstance(resource, URIRef)
            and str(resource).startswith(ORKG_RESOURCE_PREFIX)
            and (resource, RDF.type, CONTRIBUTION_CLASS) in self.graph
        }
        selected_foods.update(self.resources_typed_as({USDA_CLASS}))
        selected_foods.update(self.resources_typed_as({RAW_FOOD_CLASS}))
        selected_foods.update(self.resources_typed_as({FAO_WEST_AFRICA_CLASS}))
        return selected_foods

    def food_stats(self) -> dict[str, object]:
        selected_foods = self.selected_foods()
        beverages = self.resources_with_type(selected_foods, BEVERAGE_CLASS)
        fruits = self.resources_with_type(selected_foods, FRUIT_CLASS)
        vegetables = self.resources_with_type(selected_foods, VEGETABLE_CLASS)
        usda_foods = self.resources_with_type(selected_foods, USDA_CLASS)
        fao_foods = self.resources_with_type(selected_foods, FAO_WEST_AFRICA_CLASS)
        categorized_foods = beverages | fruits | vegetables
        ingredient_classes = self.class_descendants(FOOD_INGREDIENT_CLASS)
        ingredient_resources = self.resources_typed_as(ingredient_classes)
        unique_ingredient_labels = self.unique_resource_name_count(
            FOOD_INGREDIENT_CLASS,
            COMMON_NAME_PREDICATE,
        )
        all_rdf_resources = {
            subject
            for subject in self.graph.subjects()
            if isinstance(subject, URIRef)
        }

        return {
            "food_entities": {
                "food_resources": len(selected_foods),
                "ingredient_resources": len(ingredient_resources),
                "unique_ingredient_labels": unique_ingredient_labels,
                "all_rdf_resources": len(all_rdf_resources),
                "categories": {
                    "beverage": len(beverages),
                    "fruit": len(fruits),
                    "vegetable": len(vegetables),
                    "ingredient_resources": len(ingredient_resources),
                    "processed_and_prepared_food": len(selected_foods - categorized_foods),
                },
                "source": {
                    "fao_west_africa_food": len(fao_foods),
                    "usda_food": len(usda_foods),
                    "other_or_unspecified": len(selected_foods - fao_foods - usda_foods),
                },
            },
            "food_components": {
                "total": self.unique_resource_name_count(
                    FOOD_COMPONENT_CLASS,
                    FOOD_COMPONENT_NAME_PREDICATE,
                ),
            },
            "food_ingredients": {
                "resources": len(ingredient_resources),
                "unique_labels": unique_ingredient_labels,
            },
        }

    def resources_with_type(self, resources: set[URIRef], class_iri: URIRef) -> set[URIRef]:
        return {
            resource
            for resource in resources
            if (resource, RDF.type, class_iri) in self.graph
        }

    def unique_resource_name_count(self, root_class: URIRef, name_predicate: URIRef) -> int:
        return len(self.unique_resource_names(root_class, name_predicate))

    def unique_resource_names(
        self,
        root_class: URIRef,
        name_predicate: URIRef,
    ) -> dict[str, str]:
        names = {}
        for resource_class in self.class_descendants(root_class):
            for resource in self.graph.subjects(RDF.type, resource_class):
                for resource_name in self.graph.objects(resource, name_predicate):
                    normalized_name = self.normalized_resource_name(resource_name)
                    if normalized_name:
                        names.setdefault(
                            normalized_name,
                            self.readable_value(resource_name) or normalized_name,
                        )
        return names

    def normalized_resource_name(self, resource_name: object) -> str | None:
        value = self.readable_value(resource_name)
        if value is None:
            return None
        normalized_value = self.normalize_text(value)
        return normalized_value or None

    def label_for(self, resource: URIRef) -> str:
        labels = {
            value
            for label in self.graph.objects(resource, RDFS.label)
            if isinstance(label, Literal)
            and (value := str(label).strip())
        }
        if labels:
            return min(labels, key=self.text_sort_key)
        return local_id(str(resource))

    def class_labels_for(self, resource: URIRef) -> tuple[str, ...]:
        labels = {
            self.label_for(class_iri)
            for class_iri in self.graph.objects(resource, RDF.type)
            if isinstance(class_iri, URIRef)
            and str(class_iri).startswith(ORKG_CLASS_PREFIX)
        }
        return tuple(sorted(labels))

    def aliases_for(self, resource: URIRef) -> tuple[str, ...]:
        aliases = {self.label_for(resource)}
        for predicate, obj in self.graph.predicate_objects(resource):
            if not isinstance(predicate, URIRef):
                continue
            predicate_label = self.predicate_labels.get(predicate, "").casefold()
            if predicate == COMMON_NAME_PREDICATE or predicate_label in NAME_PREDICATE_LABELS:
                alias = self.readable_value(obj)
                if alias:
                    aliases.add(alias)
        return tuple(sorted(alias for alias in aliases if alias))

    def component_labels_for_food(self, food: URIRef) -> tuple[str, ...]:
        labels = set()
        for component in self.graph.objects(food, FOOD_COMPONENT_PREDICATE):
            if not isinstance(component, URIRef):
                continue
            for component_name in self.graph.objects(component, FOOD_COMPONENT_NAME_PREDICATE):
                label = self.readable_value(component_name)
                if label:
                    labels.add(label)
        return tuple(sorted(labels))

    def ingredient_labels_for(self, resource: URIRef) -> tuple[str, ...]:
        """Return curated ingredient names attached to a food resource.

        Args:
            resource: Food resource whose ingredients are requested.

        Returns:
            Unique common names from structured ingredient observations plus
            literal USDA ingredient descriptions, in deterministic order.
        """
        labels = {str(fact["label"]) for fact in self.ingredient_facts_for(resource)}
        return tuple(sorted(labels, key=self.text_sort_key))

    def first_literal_by_predicate_label(
        self, resource: URIRef, predicate_labels: set[str]
    ) -> str | None:
        values = []
        for predicate, obj in self.graph.predicate_objects(resource):
            if not isinstance(predicate, URIRef):
                continue
            label = self.predicate_labels.get(predicate, "").casefold()
            if label in predicate_labels and isinstance(obj, Literal):
                value = str(obj).strip()
                if value:
                    values.append(value)
        return min(values, key=self.text_sort_key) if values else None

    def readable_value(self, value: object) -> str | None:
        if isinstance(value, URIRef):
            text = self.label_for(value).strip()
            return None if self.is_missing_text(text) else text
        if isinstance(value, Literal):
            text = str(value).strip()
            return None if self.is_missing_text(text) else text
        return None

    @staticmethod
    def is_missing_text(value: str) -> bool:
        """Identify RDF string sentinels that represent an absent value.

        Args:
            value: Human-readable RDF literal or resource label.

        Returns:
            `True` for empty and conventional null-marker strings.
        """
        return not value or value.casefold() in {"none", "null", "n/a", "nan"}

    @staticmethod
    def text_sort_key(value: str) -> tuple[str, str]:
        """Return a total, case-insensitive ordering key for RDF text.

        Args:
            value: Text to order deterministically.

        Returns:
            Case-folded text followed by its original spelling as a tie-breaker.
        """
        return value.casefold(), value

    def content_hash(self, resource: URIRef, include_linked: bool = False) -> str:
        triples = []
        linked_resources = set()
        for predicate, obj in self.graph.predicate_objects(resource):
            triples.append((resource, predicate, obj))
            if include_linked and is_orkg_iri(obj):
                linked_resources.add(obj)

        for linked_resource in linked_resources:
            for predicate, obj in self.graph.predicate_objects(linked_resource):
                triples.append((linked_resource, predicate, obj))

        serialised = "\n".join(
            sorted(f"{subject.n3()} {predicate.n3()} {obj.n3()}" for subject, predicate, obj in triples)
        )
        return hashlib.sha256(serialised.encode("utf-8")).hexdigest()

    @staticmethod
    def format_list(label: str, values: Iterable[str]) -> str:
        clean_values = [value for value in values if value]
        if not clean_values:
            return ""
        return f"{label}: {', '.join(clean_values)}."

    @staticmethod
    def join_parts(parts: Iterable[str]) -> str:
        return " ".join(part.strip() for part in parts if part and part.strip())

    @staticmethod
    def normalize_text(value: str) -> str:
        return " ".join(value.split()).casefold()

    @staticmethod
    def synthetic_iri(kind: str, key: str) -> str:
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
        return f"urn:tsotsa:{kind}:{digest}"

    @staticmethod
    def name_record_hash(
        key: str,
        aliases: tuple[str, ...],
        source_resources: tuple[str, ...],
    ) -> str:
        return hashlib.sha256(
            "\n".join((key, *aliases, *source_resources)).encode("utf-8")
        ).hexdigest()
