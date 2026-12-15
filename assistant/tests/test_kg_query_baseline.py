"""Tests for the deterministic natural-language to SPARQL baseline."""

from __future__ import annotations

from pathlib import Path

from rdflib import Graph, Literal, PROV, RDF, RDFS, URIRef, XSD

from assistant.baselines.kg_query import KGQueryBaseline, KGQueryPrediction
from assistant.kg.store import KnowledgeGraphStore
from assistant.kg.vocabulary import (
    COMMON_NAME_PREDICATE,
    CONTRIBUTION_CLASS,
    FOOD_CLASS,
    FOOD_COMPONENT_NAME_PREDICATE,
    FOOD_COMPONENT_PREDICATE,
    FOOD_COMPONENT_VALUE_PREDICATE,
    GEOGRAPHICAL_AREA_PREDICATE,
    HAS_INGREDIENT_PREDICATE,
    QUANTITY_UNIT_PREDICATE,
    QUANTITY_VALUE_PREDICATE,
    SAMPLE_PREDICATE,
)
from assistant.models.schemas import QuestionCategory


def _store(tmp_path: Path) -> KnowledgeGraphStore:
    """Create a minimal food graph containing all supported relation families."""
    graph = Graph()
    food = URIRef("urn:food:eru")
    component = URIRef("urn:component:iron")
    name = URIRef("urn:name:iron")
    quantity = URIRef("urn:quantity:iron")
    unit = URIRef("urn:unit:mg")
    ingredient = URIRef("urn:ingredient:cassava")
    ingredient_name = URIRef("urn:name:cassava")
    country = URIRef("urn:country:cameroon")
    source = URIRef("urn:source:paper")
    graph.add((food, RDF.type, FOOD_CLASS))
    graph.add((food, RDF.type, CONTRIBUTION_CLASS))
    graph.add((food, RDFS.label, Literal("Eru fufu01")))
    graph.add((food, COMMON_NAME_PREDICATE, Literal("Eru fufu")))
    graph.add((food, SAMPLE_PREDICATE, Literal("100 g")))
    graph.add((food, PROV.wasDerivedFrom, source))
    graph.add((food, FOOD_COMPONENT_PREDICATE, component))
    graph.add((component, FOOD_COMPONENT_NAME_PREDICATE, name))
    graph.add((name, RDFS.label, Literal("Iron")))
    graph.add((component, FOOD_COMPONENT_VALUE_PREDICATE, quantity))
    graph.add((component, PROV.wasDerivedFrom, source))
    graph.add((quantity, QUANTITY_VALUE_PREDICATE, Literal("2.5", datatype=XSD.decimal)))
    graph.add((quantity, QUANTITY_UNIT_PREDICATE, unit))
    graph.add((unit, RDFS.label, Literal("mg")))
    graph.add((food, HAS_INGREDIENT_PREDICATE, ingredient))
    graph.add((ingredient, COMMON_NAME_PREDICATE, ingredient_name))
    graph.add((ingredient_name, RDFS.label, Literal("Cassava paste")))
    graph.add((food, GEOGRAPHICAL_AREA_PREDICATE, country))
    graph.add((country, RDFS.label, Literal("Cameroon")))
    graph_file = tmp_path / "graph.ttl"
    graph.serialize(graph_file, format="turtle")
    return KnowledgeGraphStore(graph_file)


def test_kg_query_baseline_builds_query_from_natural_question(tmp_path: Path) -> None:
    """Resolve entities and answer without receiving benchmark SPARQL or IRIs."""
    baseline = KGQueryBaseline(_store(tmp_path))

    prediction = baseline.predict(
        "How much Iron is reported in Eru fufu on a 100 g basis?"
    )

    assert prediction.abstained is False
    assert prediction.answer == "2.5"
    assert prediction.unit == "mg"
    assert prediction.resolved_food_iris == ["urn:food:eru"]
    assert "urn:food:eru" in (prediction.generated_sparql or "")
    assert prediction.evidence
    assert prediction.source_iris == ["urn:source:paper"]


def test_kg_query_baseline_handles_supported_list_questions(tmp_path: Path) -> None:
    """Answer composition, ingredient, and geographic templates from graph facts."""
    baseline = KGQueryBaseline(_store(tmp_path))

    composition = baseline.predict(
        "What nutritional components does Eru fufu contain?"
    )
    ingredients = baseline.predict("What ingredients are reported for Eru fufu?")
    geography = baseline.predict("In which country is Eru fufu consumed?")

    assert composition.answer == ["Iron"]
    assert ingredients.answer == ["Cassava paste"]
    assert geography.answer == ["Cameroon"]


def test_food_resolution_prefers_complete_name_over_generic_overlap(
    tmp_path: Path,
) -> None:
    """Keep a complete dish mention ahead of a relation-compatible short name."""
    baseline = KGQueryBaseline(_store(tmp_path))
    generic = URIRef("urn:food:rice")
    complete = URIRef("urn:food:rice-porridge")
    for food, label in (
        (generic, "Rice"),
        (complete, "Rice porridge with coconut and sugar01"),
    ):
        baseline.graph.add((food, RDF.type, FOOD_CLASS))
        baseline.graph.add((food, RDF.type, CONTRIBUTION_CLASS))
        baseline.graph.add((food, RDFS.label, Literal(label)))
        baseline.graph.add((food, FOOD_COMPONENT_PREDICATE, URIRef(f"{food}:calcium")))
    baseline.store._foods_cache = None
    baseline._food_aliases = baseline._build_food_aliases()

    foods = baseline.resolve_foods(
        "Which has more calcium: Rice porridge with coconut and sugar or Eru fufu?",
        QuestionCategory.NUTRIENT_COMPARISON,
        limit=2,
    )

    assert foods[0] == complete
    assert generic not in foods


def test_food_resolution_folds_diacritics_and_classifies_content_per(
    tmp_path: Path,
) -> None:
    """Resolve accent variants and recognize the authored nutrient template."""
    baseline = KGQueryBaseline(_store(tmp_path))
    food = URIRef("urn:food:ndole")
    baseline.graph.add((food, RDF.type, FOOD_CLASS))
    baseline.graph.add((food, RDF.type, CONTRIBUTION_CLASS))
    baseline.graph.add((food, RDFS.label, Literal("Ndolè01")))
    baseline.graph.add((food, FOOD_COMPONENT_PREDICATE, URIRef("urn:component:test")))
    baseline.store._foods_cache = None
    baseline._food_aliases = baseline._build_food_aliases()

    category = baseline.classify_question(
        "What is the calcium content per 100 g of Ndolé?"
    )
    foods = baseline.resolve_foods("What food group does Ndolé belong to?", QuestionCategory.FOOD_COMPOSITION)

    assert category == QuestionCategory.NUTRIENT_LOOKUP
    assert foods == [food]


def test_kg_query_baseline_abstains_on_unsupported_relation(tmp_path: Path) -> None:
    """Decline a request for a relation outside the supported graph templates."""
    baseline = KGQueryBaseline(_store(tmp_path))

    prediction = baseline.predict("What is the current retail price of Eru fufu?")

    assert prediction.abstained is True
    assert prediction.abstention_reason == "unsupported_question_type"
    assert prediction.generated_sparql is None


def test_kg_query_baseline_uses_semantic_candidate_for_noisy_food(
    tmp_path: Path,
) -> None:
    """Fill a failed lexical resolution with a validated Qdrant food candidate."""
    baseline = KGQueryBaseline(_store(tmp_path))

    prediction = baseline.predict_with_candidates(
        "How much Iron is reported in Er ffu on a 100 g basis?",
        ["urn:food:eru"],
    )

    assert prediction.abstained is False
    assert prediction.answer == "2.5"
    assert prediction.resolved_food_iris == ["urn:food:eru"]


def test_semantic_candidates_do_not_expand_a_complete_comparison() -> None:
    """Keep exactly two foods when lexical comparison resolution is complete."""

    class CompleteComparisonBaseline(KGQueryBaseline):
        """Expose a fully resolved comparison without constructing a graph."""

        @staticmethod
        def classify_question(question: str) -> QuestionCategory:
            """Classify the synthetic question as a nutrient comparison."""
            return QuestionCategory.NUTRIENT_COMPARISON

        def resolve_foods(
            self,
            question: str,
            category: QuestionCategory,
            limit: int = 1,
        ) -> list[URIRef]:
            """Return the two foods already identified in the question."""
            return [URIRef("urn:food:first"), URIRef("urn:food:second")]

        def _relation_score(
            self,
            food: URIRef,
            category: QuestionCategory,
            question: str,
        ) -> int:
            """Mark every synthetic candidate as relation-compatible."""
            return 1

        def _food_alias_occurs(self, food: URIRef, question: str) -> bool:
            """Mark every synthetic candidate as explicitly mentioned."""
            return True

        def _predict_resolved(
            self,
            question: str,
            category: QuestionCategory,
            foods: list[URIRef],
            required_foods: int,
        ) -> KGQueryPrediction:
            """Return the selected resources without executing graph queries."""
            return self._abstain(question, category, "test_capture", foods)

    class AllFoodsStore:
        """Treat each synthetic resource as a food."""

        @staticmethod
        def is_food(food: URIRef) -> bool:
            """Accept every candidate in this isolated regression test."""
            return True

    baseline = object.__new__(CompleteComparisonBaseline)
    baseline.store = AllFoodsStore()  # type: ignore[assignment]

    prediction = baseline.predict_with_candidates(
        "Which food contains more Iron, first or second?",
        ["urn:food:first", "urn:food:second", "urn:food:distractor"],
    )

    assert prediction.resolved_food_iris == [
        "urn:food:first",
        "urn:food:second",
    ]


def test_semantic_rank_disambiguates_resources_with_the_same_alias(
    tmp_path: Path,
) -> None:
    """Prefer the retrieved resource when exact food aliases collide."""
    baseline = KGQueryBaseline(_store(tmp_path))
    food = URIRef("urn:food:eru:source")
    component = URIRef("urn:component:iron:source")
    name = URIRef("urn:name:iron:source")
    quantity = URIRef("urn:quantity:iron:source")
    unit = URIRef("urn:unit:mg")
    graph = baseline.graph
    graph.add((food, RDF.type, FOOD_CLASS))
    graph.add((food, RDF.type, CONTRIBUTION_CLASS))
    graph.add((food, RDFS.label, Literal("Eru fufu source")))
    graph.add((food, COMMON_NAME_PREDICATE, Literal("Eru fufu")))
    graph.add((food, SAMPLE_PREDICATE, Literal("100 g")))
    graph.add((food, FOOD_COMPONENT_PREDICATE, component))
    graph.add((component, FOOD_COMPONENT_NAME_PREDICATE, name))
    graph.add((name, RDFS.label, Literal("Iron")))
    graph.add((component, FOOD_COMPONENT_VALUE_PREDICATE, quantity))
    graph.add((quantity, QUANTITY_VALUE_PREDICATE, Literal("3", datatype=XSD.decimal)))
    graph.add((quantity, QUANTITY_UNIT_PREDICATE, unit))
    baseline.store._foods_cache = None
    baseline._food_aliases["eru fufu"].append(food)

    prediction = baseline.predict_with_candidates(
        "How much Iron is reported in Eru fufu on a 100 g basis?",
        [str(food), "urn:food:eru"],
    )

    assert prediction.answer == "3"
    assert prediction.resolved_food_iris == [str(food)]


def test_component_resolution_prefers_the_earliest_question_mention(
    tmp_path: Path,
) -> None:
    """Do not confuse a requested nutrient with words inside a food name."""
    baseline = KGQueryBaseline(_store(tmp_path))
    water_component = URIRef("urn:component:water")
    water_name = URIRef("urn:name:water")
    baseline.graph.add(
        (URIRef("urn:food:eru"), FOOD_COMPONENT_PREDICATE, water_component)
    )
    baseline.graph.add((water_component, FOOD_COMPONENT_NAME_PREDICATE, water_name))
    baseline.graph.add((water_name, RDFS.label, Literal("Water")))

    resolved = baseline._resolve_component(
        URIRef("urn:food:eru"),
        "Which food contains more Iron, Eru fufu cooked in water or another food?",
    )

    assert resolved == URIRef("urn:component:iron")


def test_classifier_supports_natural_external_question_phrasings() -> None:
    """Map general external formulations to reusable graph-query families."""
    assert KGQueryBaseline.classify_question(
        "What is vitamin B1 also called?"
    ) == QuestionCategory.NUTRIENT_SYNONYM
    assert KGQueryBaseline.classify_question(
        "Which vitamins are found in cassava leaves?"
    ) == QuestionCategory.NUTRIENT_SUBSET
    assert KGQueryBaseline.classify_question(
        "What is another common name for Ugali in East Africa?"
    ) == QuestionCategory.COMMON_NAME
    assert KGQueryBaseline.classify_question(
        "What is the approximate carbohydrate content of 100 g of boiled yam?"
    ) == QuestionCategory.NUTRIENT_LOOKUP
    assert KGQueryBaseline.classify_question(
        "How does the energy content of fried yam compare with boiled yam?"
    ) == QuestionCategory.NUTRIENT_COMPARISON
    assert KGQueryBaseline.classify_question(
        "Which has a higher energy density: roasted groundnuts or boiled cowpeas?"
    ) == QuestionCategory.NUTRIENT_COMPARISON
    assert KGQueryBaseline.classify_question(
        "Where does the tagine take its name from?"
    ) is None
    assert KGQueryBaseline.classify_question(
        "How does steaming affect vitamin retention compared with boiling?"
    ) is None


def test_kg_query_resolves_vitamin_synonym_from_component_labels(
    tmp_path: Path,
) -> None:
    """Answer vitamin-name questions from graph labels without a food entity."""
    baseline = KGQueryBaseline(_store(tmp_path))
    component = URIRef("urn:component:thiamine")
    name = URIRef("urn:name:thiamine")
    baseline.graph.add((component, FOOD_COMPONENT_NAME_PREDICATE, name))
    baseline.graph.add((name, RDFS.label, Literal("Thiamine (vitamin B1)")))

    prediction = baseline.predict("What is vitamin B1 also called?")

    assert prediction.abstained is False
    assert prediction.answer == "Thiamine"
    assert prediction.resolved_food_iris == []


def test_kg_query_filters_requested_nutrient_subset(tmp_path: Path) -> None:
    """Return vitamins without including unrelated mineral components."""
    baseline = KGQueryBaseline(_store(tmp_path))
    component = URIRef("urn:component:vitamin-c")
    name = URIRef("urn:name:vitamin-c")
    baseline.graph.add((URIRef("urn:food:eru"), FOOD_COMPONENT_PREDICATE, component))
    baseline.graph.add((component, FOOD_COMPONENT_NAME_PREDICATE, name))
    baseline.graph.add((name, RDFS.label, Literal("Vitamin C")))

    prediction = baseline.predict("Which vitamins are found in Eru fufu?")

    assert prediction.abstained is False
    assert prediction.answer == ["Vitamin C"]


def test_semantic_fallback_rejects_unrelated_food_entity(tmp_path: Path) -> None:
    """Do not answer an unknown dish with a merely relation-compatible food."""
    baseline = KGQueryBaseline(_store(tmp_path))

    prediction = baseline.predict_with_candidates(
        "What is attieke made from?",
        ["urn:food:eru"],
    )

    assert prediction.abstained is True
    assert prediction.abstention_reason == "food_entity_not_resolved"


def test_semantic_fallback_accepts_reordered_food_tokens(tmp_path: Path) -> None:
    """Accept a retrieved food when two identifying tokens occur in any order."""
    baseline = KGQueryBaseline(_store(tmp_path))
    food = URIRef("urn:food:yam")
    ingredient = URIRef("urn:ingredient:yam")
    name = URIRef("urn:name:yam")
    baseline.graph.add((food, RDF.type, FOOD_CLASS))
    baseline.graph.add((food, RDF.type, CONTRIBUTION_CLASS))
    baseline.graph.add((food, RDFS.label, Literal("Yam tuber pale boiled")))
    baseline.graph.add((food, HAS_INGREDIENT_PREDICATE, ingredient))
    baseline.graph.add((ingredient, COMMON_NAME_PREDICATE, name))
    baseline.graph.add((name, RDFS.label, Literal("Yam")))
    baseline.store._foods_cache = None
    baseline._food_aliases = baseline._build_food_aliases()

    prediction = baseline.predict_with_candidates(
        "What ingredient is reported for boiled yam?",
        [str(food)],
    )

    assert prediction.abstained is False
    assert prediction.resolved_food_iris == [str(food)]


def test_comparison_requires_explicit_less_modifier_on_selected_foods(
    tmp_path: Path,
) -> None:
    """Do not infer a boneless variant from an unrelated fish candidate."""
    baseline = KGQueryBaseline(_store(tmp_path))
    second = URIRef("urn:food:fish")
    baseline.graph.add((second, RDF.type, FOOD_CLASS))
    baseline.graph.add((second, RDFS.label, Literal("Small fish with bones")))
    baseline.store._foods_cache = None
    baseline._food_aliases = baseline._build_food_aliases()

    prediction = baseline._predict_resolved(
        "How does fish with bones compare with boneless fish?",
        QuestionCategory.NUTRIENT_COMPARISON,
        [URIRef("urn:food:eru"), second],
        2,
    )

    assert prediction.abstained is True
    assert prediction.abstention_reason == "contrast_modifier_not_resolved"
