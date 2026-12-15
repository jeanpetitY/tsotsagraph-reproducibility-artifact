"""Deterministic natural-language to SPARQL baseline over TSOTSAGraph."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from typing import Any, Mapping, Sequence

from rdflib import PROV, Graph, Literal, RDFS, URIRef

from assistant.kg.store import KnowledgeGraphStore
from assistant.kg.vocabulary import (
    AFRICAN_COUNTRIES,
    COMMON_NAME_PREDICATE,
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


TECHNICAL_SUFFIX = re.compile(
    r"(?i)(?:[_ -](?:fruitveg81|food101|uecfood256|fao|usda))$"
)
CURATION_INDEX = re.compile(r"(?<=\D)0\d+$")


@dataclass(frozen=True)
class KGQueryPrediction:
    """Structured prediction produced without access to benchmark gold data."""

    question: str
    category: QuestionCategory | None
    answer: str | list[str] | None
    unit: str | None
    resolved_food_iris: list[str]
    generated_sparql: str | None
    evidence: list[str]
    source_iris: list[str]
    abstained: bool
    abstention_reason: str | None = None
    answer_entity_iris: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the prediction."""
        return {
            "question": self.question,
            "category": self.category.value if self.category else None,
            "answer": self.answer,
            "unit": self.unit,
            "resolved_food_iris": self.resolved_food_iris,
            "generated_sparql": self.generated_sparql,
            "evidence": self.evidence,
            "source_iris": self.source_iris,
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "answer_entity_iris": self.answer_entity_iris,
        }


class KGQueryBaseline:
    """Resolve a natural question and execute a category-specific SPARQL template."""

    def __init__(
        self,
        store: KnowledgeGraphStore,
        component_mapping_aliases: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        """Build the food alias index from the immutable graph release.

        Args:
            store: Parsed and verified TSOTSAGraph release.
            component_mapping_aliases: Optional external terminology keyed by
                mapped TSOTSAGraph component IRI.
        """
        self.store = store
        self.graph = store.graph
        self._food_aliases = self._build_food_aliases()
        self._component_mapping_aliases = {
            source: tuple(values)
            for source, values in (component_mapping_aliases or {}).items()
        }

    def predict(self, question: str) -> KGQueryPrediction:
        """Answer one natural-language question using generated SPARQL only.

        Args:
            question: Natural question supplied to the evaluated baseline.

        Returns:
            Answer, generated query, resolved entities, evidence, and provenance.
        """
        category = self.classify_question(question)
        if category is None:
            return self._abstain(question, None, "unsupported_question_type")
        required_foods = self._required_foods(category)
        if required_foods == 0:
            return self._predict_resolved(question, category, [], 0)
        foods = self.resolve_foods(question, category=category, limit=required_foods)
        return self._predict_resolved(question, category, foods, required_foods)

    def predict_with_candidates(
        self,
        question: str,
        candidate_food_iris: list[str],
    ) -> KGQueryPrediction:
        """Answer using lexical resolution augmented by semantic candidates.

        Qdrant rank disambiguates resources sharing an exact graph alias.
        Deterministic lexical matches then fill missing positions, followed by
        relation-compatible semantic candidates for lexically noisy questions.

        Args:
            question: Natural question supplied without benchmark metadata.
            candidate_food_iris: Ranked food IRIs retrieved from Qdrant.

        Returns:
            Structured graph answer, evidence, provenance, and generated query.
        """
        category = self.classify_question(question)
        if category is None:
            return self._abstain(question, None, "unsupported_question_type")
        required_foods = self._required_foods(category)
        if required_foods == 0:
            return self._predict_resolved(question, category, [], 0)
        lexical_foods = self.resolve_foods(
            question,
            category=category,
            limit=required_foods,
        )
        minimum_relation_score = (
            2
            if category
            in {
                QuestionCategory.NUTRIENT_LOOKUP,
                QuestionCategory.NUTRIENT_COMPARISON,
            }
            else 1
        )
        semantic_foods = [
            URIRef(candidate_iri)
            for candidate_iri in candidate_food_iris
            if self.store.is_food(URIRef(candidate_iri))
            and self._relation_score(URIRef(candidate_iri), category, question)
            >= minimum_relation_score
        ]
        foods: list[URIRef] = []
        for candidate in semantic_foods:
            if candidate in foods or not self._food_alias_occurs(candidate, question):
                continue
            foods.append(candidate)
            if len(foods) >= required_foods:
                break
        for lexical_food in lexical_foods:
            if len(foods) >= required_foods:
                break
            if lexical_food not in foods:
                foods.append(lexical_food)
        for candidate in semantic_foods:
            if len(foods) >= required_foods:
                break
            if candidate not in foods and (
                self._food_alias_token_overlap(candidate, question) >= 2
                or self._food_alias_fuzzy_similarity(candidate, question) >= 0.65
            ):
                foods.append(candidate)
        return self._predict_resolved(question, category, foods, required_foods)

    def _food_alias_token_overlap(self, food: URIRef, question: str) -> int:
        """Measure conservative token overlap for semantic fallback entities.

        Args:
            food: Retrieved graph food candidate.
            question: Natural question containing the expected food mention.

        Returns:
            Maximum number of shared normalized content tokens across aliases.
        """
        question_tokens = set(self._normalize_tokens(question))
        return max(
            (
                len(question_tokens & set(self._normalize_tokens(alias)))
                for alias, resources in self._food_aliases.items()
                if food in resources
            ),
            default=0,
        )

    def _food_alias_fuzzy_similarity(self, food: URIRef, question: str) -> float:
        """Compare aliases with similarly sized question token windows."""
        question_tokens = self._normalize_tokens(question)
        best = 0.0
        for alias, resources in self._food_aliases.items():
            if food not in resources:
                continue
            alias_tokens = self._normalize_tokens(alias)
            if not alias_tokens:
                continue
            alias_compact = "".join(alias_tokens)
            for size in range(max(1, len(alias_tokens) - 1), len(alias_tokens) + 2):
                for start in range(0, len(question_tokens) - size + 1):
                    window = "".join(question_tokens[start : start + size])
                    best = max(
                        best,
                        SequenceMatcher(None, alias_compact, window).ratio(),
                    )
        return best

    @staticmethod
    def _required_foods(category: QuestionCategory) -> int:
        """Return the number of food entities required by one query family."""
        if category == QuestionCategory.NUTRIENT_COMPARISON:
            return 2
        if category == QuestionCategory.NUTRIENT_SYNONYM:
            return 0
        return 1

    def _food_alias_occurs(self, food: URIRef, question: str) -> bool:
        """Check whether an indexed alias of a food occurs in a question.

        Args:
            food: Candidate food resource returned by semantic retrieval.
            question: Natural-language question to inspect.

        Returns:
            ``True`` when the candidate has an exact normalized alias mention.
        """
        padded_question = f" {self._normalize(question)} "
        return any(
            food in resources and f" {alias} " in padded_question
            for alias, resources in self._food_aliases.items()
        )

    def _predict_resolved(
        self,
        question: str,
        category: QuestionCategory,
        foods: list[URIRef],
        required_foods: int,
    ) -> KGQueryPrediction:
        """Execute the category template after entity resolution.

        Args:
            question: Original natural-language question.
            category: Deterministically classified question family.
            foods: Ordered graph food resources selected without gold data.
            required_foods: Number of resources required by the category.

        Returns:
            Structured prediction or evidence-aware abstention.
        """
        if len(foods) < required_foods:
            return self._abstain(question, category, "food_entity_not_resolved", foods)
        if (
            category == QuestionCategory.NUTRIENT_COMPARISON
            and self._comparison_contrast_unresolved(question, foods)
        ):
            return self._abstain(
                question,
                category,
                "contrast_modifier_not_resolved",
                foods,
            )
        try:
            if category == QuestionCategory.NUTRIENT_SYNONYM:
                return self._nutrient_synonym(question, category)
            if category == QuestionCategory.FOOD_COMPOSITION:
                return self._composition(question, category, foods[0])
            if category == QuestionCategory.NUTRIENT_SUBSET:
                return self._nutrient_subset(question, category, foods[0])
            if category == QuestionCategory.COMMON_NAME:
                return self._common_name(question, category, foods[0])
            if category == QuestionCategory.INGREDIENT_RELATION:
                return self._ingredients(question, category, foods[0])
            if category == QuestionCategory.GEOGRAPHIC_PROVENANCE:
                return self._geography(question, category, foods[0])
            if category == QuestionCategory.NUTRIENT_LOOKUP:
                return self._nutrient_lookup(question, category, foods[0])
            return self._nutrient_comparison(question, category, foods)
        except Exception as error:
            return self._abstain(
                question,
                category,
                f"query_execution_error:{type(error).__name__}",
                foods,
            )

    def _comparison_contrast_unresolved(
        self,
        question: str,
        foods: list[URIRef],
    ) -> bool:
        """Check that explicit positive/negative food modifiers were resolved.

        Args:
            question: Natural comparison question containing food mentions.
            foods: Food resources selected for the comparison.

        Returns:
            ``True`` when the question contrasts a ``-less`` modifier with its
            positive form, but the selected food labels do not express both.
        """
        question_tokens = set(self._normalize_tokens(question))
        contrasts = {
            (negative, negative[:-4])
            for negative in question_tokens
            if negative.endswith("less")
            and len(negative) > 5
            and negative[:-4] in question_tokens
        }
        if not contrasts:
            return False
        food_tokens: list[set[str]] = []
        for food in foods:
            aliases = [
                alias
                for alias, resources in self._food_aliases.items()
                if food in resources
            ]
            food_tokens.append(
                {
                    token
                    for alias in aliases
                    for token in self._normalize_tokens(alias)
                }
            )
        return any(
            not any(negative in tokens for tokens in food_tokens)
            or not any(positive in tokens for tokens in food_tokens)
            for negative, positive in contrasts
        )

    @staticmethod
    def classify_question(question: str) -> QuestionCategory | None:
        """Classify a question using deterministic, ordered lexical rules.

        Args:
            question: Natural-language benchmark question.

        Returns:
            Supported question category, or ``None`` when no rule applies.
        """
        normalized = question.casefold()
        if any(
            phrase in normalized
            for phrase in (
                "take its name from",
                "takes its name from",
                "name come from",
                "name comes from",
                "origin of the name",
            )
        ):
            return None
        if any(
            phrase in normalized
            for phrase in (
                "does cooking reduce",
                "does frying increase",
                "effect of cooking",
                "effect of processing",
                "vitamin retention",
            )
        ) or (
            " affect " in f" {normalized} "
            and any(
                token in normalized
                for token in ("boiling", "cooking", "frying", "steaming")
            )
        ):
            return None
        if (
            "which food contains more" in normalized
            or " compare with " in normalized
            or " compared with " in normalized
            or " higher " in normalized
            or " lower " in normalized
            or normalized.startswith("how does ") and " compare" in normalized
            or normalized.startswith("which ") and " more " in normalized
        ):
            return QuestionCategory.NUTRIENT_COMPARISON
        if any(
            phrase in normalized
            for phrase in ("also called", "also known as", "which b vitamin")
        ) and any(
            token in normalized
            for token in ("vitamin", "thiamine", "riboflavin", "niacin", "folate")
        ):
            return QuestionCategory.NUTRIENT_SYNONYM
        if "common name" in normalized or "another common name" in normalized:
            return QuestionCategory.COMMON_NAME
        if normalized.startswith("which vitamins") or normalized.startswith(
            "which minerals"
        ):
            return QuestionCategory.NUTRIENT_SUBSET
        if (
            normalized.startswith("how much ")
            or " content of " in normalized
            or " content per " in normalized
            or " content is " in normalized
            or "energy value" in normalized
        ):
            return QuestionCategory.NUTRIENT_LOOKUP
        if any(
            phrase in normalized
            for phrase in ("ingredient", "made from", "made with", "prepared from")
        ):
            return QuestionCategory.INGREDIENT_RELATION
        if normalized.startswith(("in which country", "in which countries", "where ")):
            return QuestionCategory.GEOGRAPHIC_PROVENANCE
        if any(
            phrase in normalized
            for phrase in (
                "nutritional components",
                "what nutrients are listed",
            )
        ):
            return QuestionCategory.FOOD_COMPOSITION
        return None

    def resolve_foods(
        self,
        question: str,
        category: QuestionCategory,
        limit: int = 1,
    ) -> list[URIRef]:
        """Resolve foods whose aliases occur in the natural question.

        Args:
            question: Natural-language question.
            category: Classified relation used to disambiguate equal aliases.
            limit: Number of distinct foods required by the category.

        Returns:
            Distinct food IRIs ranked by longest matching alias.
        """
        normalized_question = self._normalize(question)
        padded_question = f" {normalized_question} "
        candidates: list[tuple[int, int, int, int, str, URIRef]] = []
        for alias, foods in self._food_aliases.items():
            padded_alias = f" {alias} "
            position = padded_question.find(padded_alias)
            if position < 0:
                continue
            for food in foods:
                relation_score = self._relation_score(food, category, question)
                # The complete food mention is the primary signal. Relation
                # support only disambiguates resources sharing that mention;
                # it must never let a generic token such as ``rice`` replace
                # ``rice porridge with coconut and sugar``.
                candidates.append(
                    (len(alias.split()), len(alias), relation_score, -position, str(food), food)
                )
        candidates.sort(reverse=True)
        resolved: list[URIRef] = []
        selected_spans: list[tuple[int, int]] = []
        for token_count, alias_length, _, neg_position, _, food in candidates:
            if food in resolved:
                continue
            position = -neg_position
            span = (position, position + alias_length + 2)
            if any(start <= position < end or position <= start < span[1] for start, end in selected_spans):
                continue
            resolved.append(food)
            selected_spans.append(span)
            if len(resolved) == limit:
                break
        return resolved

    def _relation_score(
        self,
        food: URIRef,
        category: QuestionCategory,
        question: str,
    ) -> int:
        """Score an alias collision by support for the requested relation.

        Args:
            food: Candidate food sharing a matched alias.
            category: Relation family inferred from the question.
            question: Natural text used to resolve a requested component.

        Returns:
            Deterministic support score independent of benchmark gold metadata.
        """
        if category == QuestionCategory.INGREDIENT_RELATION:
            return int(any(self.graph.objects(food, HAS_INGREDIENT_PREDICATE)))
        if category == QuestionCategory.COMMON_NAME:
            return int(any(self.graph.objects(food, COMMON_NAME_PREDICATE))) + int(
                "(" in self.store.label(food) and ")" in self.store.label(food)
            )
        if category == QuestionCategory.GEOGRAPHIC_PROVENANCE:
            return int(any(self.graph.objects(food, GEOGRAPHICAL_AREA_PREDICATE)))
        has_components = int(any(self.graph.objects(food, FOOD_COMPONENT_PREDICATE)))
        if category in {
            QuestionCategory.NUTRIENT_LOOKUP,
            QuestionCategory.NUTRIENT_COMPARISON,
            QuestionCategory.NUTRIENT_SUBSET,
        }:
            return has_components + int(self._resolve_component(food, question) is not None)
        return has_components

    def _nutrient_synonym(
        self,
        question: str,
        category: QuestionCategory,
    ) -> KGQueryPrediction:
        """Resolve common vitamin names from component labels in the graph."""
        normalized_question = self._normalize(question)
        aliases = {
            "vitamin b1": "Vitamin B1",
            "thiamine": "Thiamine",
            "thiamin": "Thiamine",
            "vitamin b2": "Vitamin B2",
            "riboflavin": "Riboflavin",
            "vitamin b3": "Vitamin B3",
            "niacin": "Niacin",
            "vitamin b9": "Vitamin B9",
            "folate": "Folate",
            "folic acid": "Folate",
        }
        requested = {
            alias for alias in aliases if alias in normalized_question
        }
        requested_values = {aliases[alias] for alias in requested}
        candidates: list[tuple[str, URIRef, object]] = []
        for component, _, name in self.graph.triples(
            (None, FOOD_COMPONENT_NAME_PREDICATE, None)
        ):
            if not isinstance(component, URIRef):
                continue
            label = self._normalize(self.store.readable_value(name))
            label_aliases = {alias for alias in aliases if alias in label}
            if requested & label_aliases and label_aliases - requested:
                for alias in sorted(label_aliases - requested):
                    if aliases[alias] not in requested_values:
                        candidates.append((aliases[alias], component, name))
        answers = sorted({value for value, _, _ in candidates}, key=str.casefold)
        if len(answers) != 1:
            return self._abstain(question, category, "ambiguous_or_missing_synonym")
        selected = [row for row in candidates if row[0] == answers[0]]
        evidence = [
            (component, FOOD_COMPONENT_NAME_PREDICATE, name)
            for _, component, name in selected
        ]
        resources = [component for _, component, _ in selected]
        return self._result(
            question,
            category,
            answers[0],
            None,
            [],
            "# deterministic component-label synonym lookup",
            evidence,
            resources,
        )

    def _nutrient_subset(
        self,
        question: str,
        category: QuestionCategory,
        food: URIRef,
    ) -> KGQueryPrediction:
        """List only vitamins or minerals explicitly attached to one food."""
        wants_vitamins = "vitamin" in question.casefold()
        canonical = {
            "vitamin a": "Vitamin A",
            "vitamin e": "Vitamin E",
            "vitamin b1": "Vitamin B1 (thiamine)",
            "thiamine": "Vitamin B1 (thiamine)",
            "thiamin": "Vitamin B1 (thiamine)",
            "vitamin b2": "Vitamin B2 (riboflavin)",
            "riboflavin": "Vitamin B2 (riboflavin)",
            "vitamin b3": "Vitamin B3 (niacin)",
            "niacin": "Vitamin B3 (niacin)",
            "vitamin b6": "Vitamin B6",
            "vitamin b9": "Vitamin B9 (folate)",
            "folate": "Vitamin B9 (folate)",
            "vitamin c": "Vitamin C",
            "calcium": "Calcium",
            "iron": "Iron",
            "magnesium": "Magnesium",
            "phosphorus": "Phosphorus",
            "potassium": "Potassium",
            "sodium": "Sodium",
            "zinc": "Zinc",
            "copper": "Copper",
        }
        rows: list[tuple[URIRef, object, str]] = []
        for component in self.graph.objects(food, FOOD_COMPONENT_PREDICATE):
            if not isinstance(component, URIRef):
                continue
            for name in self.graph.objects(component, FOOD_COMPONENT_NAME_PREDICATE):
                label = self._normalize(self.store.readable_value(name))
                matches = [key for key in canonical if key in label]
                if wants_vitamins:
                    matches = [
                        key
                        for key in matches
                        if key.startswith("vitamin")
                        or key in {"thiamine", "thiamin", "riboflavin", "niacin", "folate"}
                    ]
                else:
                    matches = [
                        key
                        for key in matches
                        if key in {
                            "calcium",
                            "iron",
                            "magnesium",
                            "phosphorus",
                            "potassium",
                            "sodium",
                            "zinc",
                            "copper",
                        }
                    ]
                if matches:
                    rows.append((component, name, canonical[matches[0]]))
        answer = sorted({label for _, _, label in rows}, key=str.casefold)
        if not answer:
            return self._abstain(question, category, "no_graph_answer", [food])
        evidence = [(food, FOOD_COMPONENT_PREDICATE, component) for component, _, _ in rows]
        evidence.extend(
            (component, FOOD_COMPONENT_NAME_PREDICATE, name)
            for component, name, _ in rows
        )
        return self._result(
            question,
            category,
            answer,
            None,
            [food],
            "# deterministic nutrient-subset lookup",
            evidence,
            [food, *(component for component, _, _ in rows)],
        )

    def _common_name(
        self,
        question: str,
        category: QuestionCategory,
        food: URIRef,
    ) -> KGQueryPrediction:
        """Return explicit common names or a parenthetical label alias."""
        values = list(self.graph.objects(food, COMMON_NAME_PREDICATE))
        answers = {
            self.store.readable_value(value).replace("_", " ") for value in values
        }
        label = self.store.label(food)
        match = re.search(r"\(([^()]+)\)", label)
        if match:
            answers.add(match.group(1).strip())
        answers = {
            answer
            for answer in answers
            if self._normalize(answer) not in self._normalize(label)
        }
        if not answers and match:
            answers.add(match.group(1).strip())
        if not answers:
            return self._abstain(question, category, "no_graph_answer", [food])
        evidence = [(food, COMMON_NAME_PREDICATE, value) for value in values]
        label_term = self.graph.value(food, RDFS.label)
        if match and label_term is not None:
            evidence.append((food, RDFS.label, label_term))
        return self._result(
            question,
            category,
            sorted(answers, key=str.casefold),
            None,
            [food],
            "# deterministic common-name lookup",
            evidence,
            [food],
        )

    def _build_food_aliases(self) -> dict[str, list[URIRef]]:
        """Index graph labels and common names for deterministic entity linking."""
        aliases: dict[str, list[URIRef]] = {}
        for food in sorted(self.store.foods(), key=str):
            display_label = self._display_label(self.store.label(food))
            values = [self.store.label(food), display_label]
            parenthetical = re.match(r"^(.+?)\s*\(([^()]+)\)", display_label)
            if parenthetical:
                values.extend(
                    [parenthetical.group(1).strip(), parenthetical.group(2).strip()]
                )
            values.extend(
                self.store.readable_value(value)
                for value in self.graph.objects(food, COMMON_NAME_PREDICATE)
            )
            for value in values:
                alias = self._normalize(value)
                if len(alias) < 3:
                    continue
                aliases.setdefault(alias, []).append(food)
        return aliases

    def _composition(
        self,
        question: str,
        category: QuestionCategory,
        food: URIRef,
    ) -> KGQueryPrediction:
        """Execute the food-component listing template."""
        query = f"""SELECT DISTINCT ?component ?nameResource ?name WHERE {{
  <{food}> <{FOOD_COMPONENT_PREDICATE}> ?component .
  ?component <{FOOD_COMPONENT_NAME_PREDICATE}> ?nameResource .
  OPTIONAL {{ ?nameResource <{RDFS.label}> ?nameLabel . }}
  BIND(COALESCE(?nameLabel, STR(?nameResource)) AS ?name)
}}"""
        rows = list(self.graph.query(query))
        if not rows:
            return self._abstain(question, category, "no_graph_answer", [food], query)
        answer = sorted(
            {self._display_label(str(row.name).replace("_", " ")) for row in rows},
            key=str.casefold,
        )
        resources = [food, *(row.component for row in rows)]
        evidence = [(food, FOOD_COMPONENT_PREDICATE, row.component) for row in rows]
        evidence.extend(
            (row.component, FOOD_COMPONENT_NAME_PREDICATE, row.nameResource)
            for row in rows
        )
        return self._result(question, category, answer, None, [food], query, evidence, resources)

    def _ingredients(
        self,
        question: str,
        category: QuestionCategory,
        food: URIRef,
    ) -> KGQueryPrediction:
        """Execute the direct ingredient-listing template."""
        query = f"""SELECT DISTINCT ?ingredient ?nameResource ?answer WHERE {{
  <{food}> <{HAS_INGREDIENT_PREDICATE}> ?ingredient .
  ?ingredient <{COMMON_NAME_PREDICATE}> ?nameResource .
  OPTIONAL {{ ?nameResource <{RDFS.label}> ?nameLabel . }}
  BIND(COALESCE(?nameLabel, STR(?nameResource)) AS ?answer)
}}"""
        rows = list(self.graph.query(query))
        if not rows:
            return self._abstain(question, category, "no_graph_answer", [food], query)
        answer = sorted({str(row.answer).replace("_", " ") for row in rows}, key=str.casefold)
        resources = [food, *(row.ingredient for row in rows)]
        evidence = [(food, HAS_INGREDIENT_PREDICATE, row.ingredient) for row in rows]
        evidence.extend(
            (row.ingredient, COMMON_NAME_PREDICATE, row.nameResource) for row in rows
        )
        return self._result(question, category, answer, None, [food], query, evidence, resources)

    def _geography(
        self,
        question: str,
        category: QuestionCategory,
        food: URIRef,
    ) -> KGQueryPrediction:
        """Execute the explicit geographic-area template."""
        query = f"""SELECT DISTINCT ?area ?answer WHERE {{
  <{food}> <{GEOGRAPHICAL_AREA_PREDICATE}> ?area .
  OPTIONAL {{ ?area <{RDFS.label}> ?areaLabel . }}
  BIND(COALESCE(?areaLabel, STR(?area)) AS ?answer)
}}"""
        rows = list(self.graph.query(query))
        if not rows:
            return self._abstain(question, category, "no_graph_answer", [food], query)
        country_rows = [
            row for row in rows if self._normalize(str(row.answer)) in AFRICAN_COUNTRIES
        ]
        if not country_rows:
            return self._abstain(question, category, "no_country_answer", [food], query)
        answer = sorted(
            {str(row.answer).replace("_", " ") for row in country_rows},
            key=str.casefold,
        )
        evidence = [
            (food, GEOGRAPHICAL_AREA_PREDICATE, row.area) for row in country_rows
        ]
        return self._result(
            question,
            category,
            answer,
            None,
            [food],
            query,
            evidence,
            [food, *(row.area for row in country_rows)],
        )

    def _nutrient_lookup(
        self,
        question: str,
        category: QuestionCategory,
        food: URIRef,
    ) -> KGQueryPrediction:
        """Resolve the requested component and execute its numeric-value template."""
        component = self._resolve_component(food, question)
        if component is None:
            return self._abstain(question, category, "component_not_resolved", [food])
        query = f"""SELECT ?quantity ?value ?unit ?basis WHERE {{
  <{food}> <{FOOD_COMPONENT_PREDICATE}> <{component}> .
  <{component}> <{FOOD_COMPONENT_VALUE_PREDICATE}> ?quantity .
  ?quantity <{QUANTITY_VALUE_PREDICATE}> ?value ;
      <{QUANTITY_UNIT_PREDICATE}> ?unit .
  OPTIONAL {{ <{food}> <{SAMPLE_PREDICATE}> ?basis . }}
}}"""
        rows = list(self.graph.query(query))
        if len(rows) != 1:
            return self._abstain(question, category, "ambiguous_or_missing_value", [food], query)
        row = rows[0]
        evidence = [
            (food, FOOD_COMPONENT_PREDICATE, component),
            (component, FOOD_COMPONENT_VALUE_PREDICATE, row.quantity),
            (row.quantity, QUANTITY_VALUE_PREDICATE, row.value),
            (row.quantity, QUANTITY_UNIT_PREDICATE, row.unit),
        ]
        if row.basis is not None:
            evidence.append((food, SAMPLE_PREDICATE, row.basis))
        return self._result(
            question,
            category,
            str(row.value),
            self.store.readable_value(row.unit),
            [food],
            query,
            evidence,
            [food, component, row.quantity],
        )

    def _nutrient_comparison(
        self,
        question: str,
        category: QuestionCategory,
        foods: list[URIRef],
    ) -> KGQueryPrediction:
        """Execute a comparable numeric-component query for two resolved foods."""
        components = [self._resolve_component(food, question) for food in foods]
        if any(component is None for component in components):
            return self._abstain(question, category, "component_not_resolved", foods)
        branches = []
        for food, component in zip(foods, components, strict=True):
            branches.append(
                f"""{{
    <{food}> <{FOOD_COMPONENT_PREDICATE}> <{component}> .
    <{component}> <{FOOD_COMPONENT_VALUE_PREDICATE}> ?quantity .
    ?quantity <{QUANTITY_VALUE_PREDICATE}> ?value ;
        <{QUANTITY_UNIT_PREDICATE}> ?unit .
    OPTIONAL {{ <{food}> <{SAMPLE_PREDICATE}> ?basis . }}
    BIND(<{food}> AS ?food)
    BIND(<{component}> AS ?component)
  }}"""
            )
        query = (
            "SELECT ?food ?component ?quantity ?value ?unit ?basis WHERE {\n  "
            + "\n  UNION\n  ".join(branches)
            + "\n}"
        )
        rows = list(self.graph.query(query))
        if len(rows) != 2:
            return self._abstain(question, category, "ambiguous_or_missing_value", foods, query)
        comparable = {(str(row.unit), str(row.basis or "")) for row in rows}
        if len(comparable) != 1:
            return self._abstain(question, category, "incomparable_measurements", foods, query)
        numeric_rows = [(self._decimal(row.value), row) for row in rows]
        if any(value is None for value, _ in numeric_rows):
            return self._abstain(question, category, "non_numeric_value", foods, query)
        winner = max(numeric_rows, key=lambda item: item[0])[1]
        evidence: list[tuple[object, object, object]] = []
        resources: list[URIRef] = list(foods)
        for row in rows:
            evidence.extend(
                [
                    (row.food, FOOD_COMPONENT_PREDICATE, row.component),
                    (row.component, FOOD_COMPONENT_VALUE_PREDICATE, row.quantity),
                    (row.quantity, QUANTITY_VALUE_PREDICATE, row.value),
                    (row.quantity, QUANTITY_UNIT_PREDICATE, row.unit),
                ]
            )
            if row.basis is not None:
                evidence.append((row.food, SAMPLE_PREDICATE, row.basis))
            resources.extend([row.component, row.quantity])
        result = self._result(
            question,
            category,
            self._display_label(self.store.label(winner.food)),
            None,
            foods,
            query,
            evidence,
            resources,
        )
        return replace(result, answer_entity_iris=[str(winner.food)])

    def _resolve_component(self, food: URIRef, question: str) -> URIRef | None:
        """Resolve a food component by matching its readable name in the question."""
        normalized_question = self._normalize(question)
        padded_question = f" {normalized_question} "
        matches: list[tuple[int, int, str, URIRef]] = []
        for component in self.graph.objects(food, FOOD_COMPONENT_PREDICATE):
            if not isinstance(component, URIRef):
                continue
            for name in self.graph.objects(component, FOOD_COMPONENT_NAME_PREDICATE):
                label = self._normalize(self.store.readable_value(name))
                aliases = self._component_aliases(label)
                if isinstance(name, URIRef):
                    aliases.update(
                        self._normalize(value)
                        for value in self._component_mapping_aliases.get(str(name), ())
                        if self._normalize(value)
                    )
                for alias in aliases:
                    position = padded_question.find(f" {alias} ") if alias else -1
                    if position >= 0:
                        matches.append(
                            (position, -len(alias), str(component), component)
                        )
        return min(matches)[3] if matches else None

    @staticmethod
    def _component_aliases(label: str) -> set[str]:
        """Derive conservative nutrient aliases from one component label."""
        aliases = {label}
        patterns = (
            "vitamin a",
            "vitamin b1",
            "vitamin b2",
            "vitamin b3",
            "vitamin b6",
            "vitamin b9",
            "vitamin c",
            "vitamin e",
            "carbohydrate",
            "protein",
            "energy",
            "water",
            "moisture",
            "fat",
            "lipid",
            "fibre",
            "fiber",
            "folate",
            "folic acid",
            "calcium",
            "iron",
            "magnesium",
            "phosphorus",
            "potassium",
            "zinc",
            "sodium",
            "copper",
            "manganese",
            "ash",
            "carotene",
            "carotenoid",
        )
        aliases.update(pattern for pattern in patterns if pattern in label)
        synonym_groups = (
            {"water", "moisture"},
            {"fat", "lipid", "lipids"},
            {"fibre", "fiber"},
            {"folate", "folic acid"},
            {"carbohydrate", "carbohydrates", "carbohydrate df"},
        )
        for group in synonym_groups:
            if any(value in label for value in group):
                aliases.update(group)
        return aliases

    @staticmethod
    def _normalize_tokens(value: str) -> list[str]:
        """Return lightly stemmed content tokens for entity verification."""
        stopwords = {
            "a",
            "an",
            "and",
            "as",
            "at",
            "for",
            "from",
            "in",
            "of",
            "on",
            "or",
            "the",
            "to",
            "with",
            "food",
        }
        tokens = []
        for token in re.findall(r"\w+", value.casefold().replace("_", " ")):
            if (
                len(token) > 4
                and token.endswith("s")
                and not token.endswith("less")
            ):
                token = token[:-1]
            if token not in stopwords and len(token) > 1:
                tokens.append(token)
        return tokens

    def _result(
        self,
        question: str,
        category: QuestionCategory,
        answer: str | list[str],
        unit: str | None,
        foods: list[URIRef],
        query: str,
        evidence: list[tuple[object, object, object]],
        resources: list[object],
    ) -> KGQueryPrediction:
        """Build a successful prediction with graph evidence and provenance."""
        sources = sorted(
            {
                str(source)
                for resource in resources
                if isinstance(resource, URIRef)
                for source in self.graph.objects(resource, PROV.wasDerivedFrom)
                if isinstance(source, URIRef)
            }
        )
        return KGQueryPrediction(
            question=question,
            category=category,
            answer=answer,
            unit=unit,
            resolved_food_iris=[str(food) for food in foods],
            generated_sparql=query,
            evidence=sorted({self._triple_line(*triple) for triple in evidence}),
            source_iris=sources,
            abstained=False,
        )

    def _abstain(
        self,
        question: str,
        category: QuestionCategory | None,
        reason: str,
        foods: list[URIRef] | None = None,
        query: str | None = None,
    ) -> KGQueryPrediction:
        """Build an explicit abstention for unsupported or unresolved input."""
        return KGQueryPrediction(
            question=question,
            category=category,
            answer=None,
            unit=None,
            resolved_food_iris=[str(food) for food in foods or []],
            generated_sparql=query,
            evidence=[],
            source_iris=[],
            abstained=True,
            abstention_reason=reason,
        )

    @staticmethod
    def _normalize(value: str) -> str:
        """Normalize punctuation and spacing for deterministic lexical matching."""
        value = "".join(
            character
            for character in unicodedata.normalize("NFKD", value)
            if not unicodedata.combining(character)
        )
        return " ".join(
            re.sub(r"[^\w]+", " ", value.casefold().replace("_", " ")).split()
        )

    @staticmethod
    def _display_label(value: str) -> str:
        """Remove source and curation suffixes from an RDF food label."""
        cleaned = TECHNICAL_SUFFIX.sub("", value.strip())
        cleaned = CURATION_INDEX.sub("", cleaned)
        return " ".join(cleaned.replace("_", " ").split())

    @staticmethod
    def _decimal(value: object) -> Decimal | None:
        """Convert an RDF numeric value to a finite decimal."""
        try:
            parsed = Decimal(str(value))
        except InvalidOperation:
            return None
        return parsed if parsed.is_finite() else None

    @staticmethod
    def _triple_line(subject: object, predicate: object, obj: object) -> str:
        """Render one supporting assertion as canonical N-Triples text."""
        return f"{subject.n3()} {predicate.n3()} {obj.n3()} ."
