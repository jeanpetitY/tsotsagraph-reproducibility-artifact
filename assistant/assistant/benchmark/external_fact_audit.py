"""Fact-level auditing and gold drafting for externally authored QA questions."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Sequence

from rdflib import PROV, Graph, URIRef

from assistant.baselines.kg_query import KGQueryBaseline, KGQueryPrediction
from assistant.kg.store import KnowledgeGraphStore
from assistant.kg.vocabulary import (
    COMMON_NAME_PREDICATE,
    EATEN_WITH_PREDICATE,
    FOOD_COMPONENT_NAME_PREDICATE,
    FOOD_COMPONENT_PREDICATE,
    FOOD_COMPONENT_VALUE_PREDICATE,
    FOOD_GROUP_PREDICATE,
    GEOGRAPHICAL_AREA_PREDICATE,
    HAS_INGREDIENT_PREDICATE,
    LOCAL_NAME_PREDICATE,
    QUANTITY_UNIT_PREDICATE,
    QUANTITY_VALUE_PREDICATE,
    SCIENTIFIC_NAME_PREDICATE,
)


@dataclass(frozen=True)
class FoodMatch:
    """A maximal food-name occurrence resolved against the frozen graph.

    Args:
        mention: Normalized alias found in the question.
        resources: Graph food resources carrying the alias.
        start: Character offset in the normalized question.
        end: Exclusive character offset in the normalized question.
        match_type: Resolution confidence label used by the audit.
    """

    mention: str
    resources: tuple[URIRef, ...]
    start: int
    end: int
    match_type: str


RELATION_LABELS = {
    "ingredient_relation": HAS_INGREDIENT_PREDICATE,
    "food_group": FOOD_GROUP_PREDICATE,
    "scientific_name": SCIENTIFIC_NAME_PREDICATE,
    "common_name": COMMON_NAME_PREDICATE,
    "geographic_provenance": GEOGRAPHICAL_AREA_PREDICATE,
    "eaten_with": EATEN_WITH_PREDICATE,
}


def audit_external_questions(
    graph: Graph,
    questions_file: Path,
    audit_file: Path,
    annotations_file: Path,
) -> dict[str, Any]:
    """Resolve external questions, inspect exact graph facts, and draft gold.

    The routine reads only the frozen questions and graph. It never consumes
    predictions from an evaluated QA condition. Full food aliases are selected
    before shorter overlapping aliases, preventing generic names from replacing
    the food expression authored in the question.

    Args:
        graph: Parsed immutable TSOTSAGraph release.
        questions_file: Prepared external-question JSONL.
        audit_file: CSV receiving entity-resolution and fact-availability data.
        annotations_file: Gold-format CSV receiving evidence-backed draft rows.

    Returns:
        JSON-compatible counts and artifact paths.
    """
    questions = _read_questions(questions_file)
    store = KnowledgeGraphStore(graph)
    baseline = KGQueryBaseline(store)
    alias_index = _strict_alias_index(graph, baseline)
    audit_rows: list[dict[str, str]] = []
    annotation_rows: list[dict[str, str]] = []

    for question in questions:
        text = str(question["question"])
        families = _question_families(text)
        required_foods = (
            2
            if "nutrient_comparison" in families
            or "same as the one used in" in text.casefold()
            else 1
        )
        phrases = _extract_food_phrases(text, required_foods)
        matches = _resolve_food_phrases(phrases, alias_index)
        unique_matches = [match for match in matches if len(match.resources) == 1]
        resolved = _distinct_resources(unique_matches, required_foods)
        prediction = KGQueryPrediction(
            question=text,
            category=None,
            answer=None,
            unit=None,
            resolved_food_iris=[str(resource) for resource in resolved],
            generated_sparql=None,
            evidence=[],
            source_iris=[],
            abstained=True,
            abstention_reason="unsupported_question_type",
        )
        if (
            families
            and families[0] in {"nutrient_lookup", "nutrient_comparison"}
            and len(resolved) >= required_foods
        ):
            prediction = _numeric_prediction(
                graph, store, baseline, text, families[0], resolved
            )
        if families and families[0] in RELATION_LABELS and len(resolved) >= 1:
            prediction = _direct_relation_prediction(
                graph, store, text, families[0], resolved[0]
            )
        status, note = _status_for(
            question=text,
            families=families,
            matches=matches,
            resolved=resolved,
            required_foods=required_foods,
            prediction=prediction,
        )
        evidence = list(prediction.evidence) if status in {"answerable", "partially_answerable"} else []
        sources, provenance = _provenance_evidence(graph, prediction, resolved)
        if status in {"answerable", "partially_answerable"}:
            evidence.extend(provenance)
            if not sources:
                status = "unsupported"
                note = "The requested graph fact has no explicit provenance in the frozen release."
                evidence = []
        canonical = prediction.answer if status in {"answerable", "partially_answerable"} else None
        food_iris = [str(resource) for resource in resolved]
        food_mentions = [match.mention for match in unique_matches[:required_foods]]
        category = families[0] if families else "unsupported"
        audit_rows.append(
            {
                "question_id": str(question["id"]),
                "author_code": str(question["author_code"]),
                "question": text,
                "question_families": json.dumps(families, ensure_ascii=False),
                "extracted_food_phrases": json.dumps(phrases, ensure_ascii=False),
                "food_mentions": json.dumps(food_mentions, ensure_ascii=False),
                "food_iris": json.dumps(food_iris, ensure_ascii=False),
                "match_types": json.dumps([match.match_type for match in matches], ensure_ascii=False),
                "ambiguous_aliases": json.dumps(
                    [match.mention for match in matches if len(match.resources) > 1],
                    ensure_ascii=False,
                ),
                "requested_relation": str(RELATION_LABELS.get(category, "numeric_component" if category.startswith("nutrient_") else "")),
                "fact_available": str(not prediction.abstained).lower(),
                "draft_status": status,
                "audit_note": note,
            }
        )
        annotation_rows.append(
            {
                "question_id": str(question["id"]),
                "question_text": text,
                "language": str(question.get("language", "en")),
                "status": status,
                "discovered_question_family": category,
                "difficulty": _difficulty(families, required_foods),
                "canonical_answer": _json_cell(canonical),
                "answer_unit": prediction.unit or "",
                "answer_entity_iris": json.dumps(prediction.answer_entity_iris, ensure_ascii=False),
                "food_mentions": json.dumps(food_mentions, ensure_ascii=False),
                "food_iris": json.dumps(food_iris, ensure_ascii=False),
                "evidence_triples": json.dumps(sorted(set(evidence)), ensure_ascii=False),
                "source_iris": json.dumps(sources, ensure_ascii=False),
                "adjudicator_note": note,
            }
        )

    _write_csv(audit_file, audit_rows)
    _write_csv(annotations_file, annotation_rows)
    counts: dict[str, int] = {}
    for row in annotation_rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return {
        "question_count": len(questions),
        "status_counts": dict(sorted(counts.items())),
        "audit_file": audit_file.as_posix(),
        "annotations_file": annotations_file.as_posix(),
    }


def _read_questions(path: Path) -> list[dict[str, Any]]:
    """Read prepared question records from JSONL.

    Args:
        path: Prepared external-question file.

    Returns:
        Question dictionaries in their frozen order.
    """
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _strict_alias_index(
    graph: Graph,
    baseline: KGQueryBaseline,
) -> dict[str, tuple[URIRef, ...]]:
    """Copy the baseline food index into immutable deterministic tuples.

    Args:
        graph: Frozen graph used to reject generated value nodes.
        baseline: Graph baseline whose index includes labels and common names.

    Returns:
        Normalized aliases mapped to sorted unique food resources.
    """
    index: dict[str, set[URIRef]] = {}
    relation_predicates = {
        HAS_INGREDIENT_PREDICATE,
        FOOD_COMPONENT_PREDICATE,
        FOOD_GROUP_PREDICATE,
        SCIENTIFIC_NAME_PREDICATE,
        COMMON_NAME_PREDICATE,
        GEOGRAPHICAL_AREA_PREDICATE,
        EATEN_WITH_PREDICATE,
    }
    for alias, resources in baseline._food_aliases.items():
        for resource in resources:
            if not str(resource).startswith("http://orkg.org/orkg/resource/"):
                continue
            if not any(
                any(graph.objects(resource, predicate))
                for predicate in relation_predicates
            ):
                continue
            index.setdefault(alias, set()).add(resource)
            label = baseline._display_label(baseline.store.label(resource))
            without_parentheses = re.sub(r"\s*\([^()]+\)\s*", " ", label)
            variant = baseline._normalize(without_parentheses)
            if variant:
                index.setdefault(variant, set()).add(resource)
    return {
        alias: tuple(sorted(resources, key=str))
        for alias, resources in index.items()
    }


def _resolve_maximal_mentions(
    question: str,
    alias_index: dict[str, tuple[URIRef, ...]],
) -> list[FoodMatch]:
    """Resolve maximal, non-overlapping food aliases in one question.

    Args:
        question: Natural-language question.
        alias_index: Normalized graph aliases and their candidate resources.

    Returns:
        Longest non-overlapping occurrences ordered as they appear in text.
    """
    normalized = KGQueryBaseline._normalize(question)
    padded = f" {normalized} "
    candidates: list[tuple[int, int, int, str, tuple[URIRef, ...]]] = []
    for alias, resources in alias_index.items():
        start = padded.find(f" {alias} ")
        if start < 0:
            continue
        candidates.append((-len(alias.split()), -len(alias), start, alias, resources))
    selected: list[FoodMatch] = []
    occupied: list[tuple[int, int]] = []
    for _, _, start, alias, resources in sorted(candidates):
        end = start + len(alias) + 2
        if any(left < end and start < right for left, right in occupied):
            continue
        match_type = "full_exact_unique" if len(resources) == 1 else "full_exact_ambiguous"
        selected.append(FoodMatch(alias, resources, start, end, match_type))
        occupied.append((start, end))
    return sorted(selected, key=lambda match: match.start)


def _extract_food_phrases(question: str, required_foods: int) -> list[str]:
    """Extract explicit food-name spans from supported question templates.

    Args:
        question: Natural question authored without graph access.
        required_foods: Number of foods needed by its primary relation.

    Returns:
        One or two cleaned candidate food phrases in textual order.
    """
    text = question.strip().rstrip("?")
    lower = text.casefold()
    if required_foods == 2:
        same_as = re.search(
            r"(?i)ingredient in\s+(.+?),?\s+and is it the same as the one used in\s+(.+)$",
            text,
        )
        if same_as:
            return [_clean_food_phrase(same_as.group(1)), _clean_food_phrase(same_as.group(2))]
        tail = text.split(":", 1)[1] if ":" in text else text
        tail = re.sub(r"(?i)^.*?per\s+100\s*g[, :] *", "", tail)
        parts = re.split(r"(?i)\s+or\s+", tail, maxsplit=1)
        if len(parts) == 2:
            return [_clean_food_phrase(part) for part in parts]

    patterns = (
        r"(?i)per\s+100\s*g\s+of\s+(.+)$",
        r"(?i)^what is\s+(.+?)\s+commonly called",
        r"(?i)^what is another name for\s+(.+)$",
        r"(?i)^which countr(?:y|ies)\s+is\s+(.+?)\s+(?:most closely )?associated",
        r"(?i)(?:ingredients?|seeds?|grain|tuber|legume|plant|crop|nut)\s+(?:in|of)\s+(.+)$",
        r"(?i)(?:prepare|make|made from|made with)\s+(.+)$",
        r"(?i)associated with\s+(.+)$",
        r"(?i)(?:does|is)\s+(.+?)\s+(?:belong to|classified under)$",
        r"(?i)(?:includes|describes)\s+(.+)$",
        r"(?i)in\s+(.+)$",
        r"(?i)with\s+(.+)$",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            phrase = _clean_food_phrase(match.group(1))
            if phrase:
                return [phrase]
    return []


def _clean_food_phrase(value: str) -> str:
    """Remove trailing compound clauses from an extracted food phrase.

    Args:
        value: Raw text captured by a relation-specific pattern.

    Returns:
        Normalized phrase retaining preparation descriptors.
    """
    value = re.split(
        r"(?i),?\s+and\s+(?:is|which|what|where|does|how)\b",
        value,
        maxsplit=1,
    )[0]
    value = re.sub(r"\s*\([^()]+\)\s*", " ", value)
    return KGQueryBaseline._normalize(value.strip(" ,:?"))


def _resolve_food_phrases(
    phrases: Sequence[str],
    alias_index: dict[str, tuple[URIRef, ...]],
) -> list[FoodMatch]:
    """Resolve extracted food phrases by exact or spelling-tolerant aliases.

    Fuzzy matching is restricted to aliases with the same token cardinality
    and requires a high score. It is intended for orthographic variation such
    as ``Sorghum`` versus the source label ``Sorgum``, not for dropping food or
    preparation terms.

    Args:
        phrases: Explicit food phrases extracted from a question.
        alias_index: Filtered aliases of substantive ORKG food resources.

    Returns:
        One resolution record per phrase when an exact or controlled fuzzy
        match exists.
    """
    matches: list[FoodMatch] = []
    for position, phrase in enumerate(phrases):
        resources = alias_index.get(phrase)
        if resources:
            matches.append(
                FoodMatch(
                    phrase,
                    resources,
                    position,
                    position + 1,
                    "full_exact_unique" if len(resources) == 1 else "full_exact_ambiguous",
                )
            )
            continue
        phrase_tokens = phrase.split()
        candidates: list[tuple[float, str, tuple[URIRef, ...]]] = []
        for alias, alias_resources in alias_index.items():
            alias_tokens = alias.split()
            if len(alias_tokens) != len(phrase_tokens):
                continue
            score = SequenceMatcher(None, phrase, alias).ratio()
            if score >= 0.92:
                candidates.append((score, alias, alias_resources))
        if not candidates:
            continue
        candidates.sort(key=lambda item: (-item[0], item[1]))
        best_score = candidates[0][0]
        best = [item for item in candidates if best_score - item[0] < 0.01]
        combined = tuple(
            sorted(
                {resource for _, _, values in best for resource in values},
                key=str,
            )
        )
        matches.append(
            FoodMatch(
                phrase,
                combined,
                position,
                position + 1,
                "normalized_fuzzy_unique" if len(combined) == 1 else "normalized_fuzzy_ambiguous",
            )
        )
    return matches


def _distinct_resources(matches: Sequence[FoodMatch], limit: int) -> list[URIRef]:
    """Return distinct uniquely resolved resources in mention order.

    Args:
        matches: Maximal food mentions.
        limit: Maximum resources required by the question family.

    Returns:
        Distinct food resources, capped at ``limit``.
    """
    resources: list[URIRef] = []
    for match in matches:
        if len(match.resources) != 1 or match.resources[0] in resources:
            continue
        resources.append(match.resources[0])
        if len(resources) == limit:
            break
    return resources


def _question_families(question: str) -> list[str]:
    """Identify all factual relation families requested by a question.

    Args:
        question: Natural-language question.

    Returns:
        Ordered relation-family labels; multiple entries denote a compound
        question whose complete answer needs every requested relation.
    """
    value = question.casefold()
    families: list[str] = []
    comparison = any(token in value for token in ("which has more", "higher ", "lower "))
    if comparison:
        families.append("nutrient_comparison")
    elif " per 100 g" in value or " content" in value or "energy value" in value:
        families.append("nutrient_lookup")
    if "scientific name" in value:
        families.append("scientific_name")
    if any(token in value for token in ("common name", "commonly called", "another name", "also called")):
        families.append("common_name")
    if any(token in value for token in ("ingredient", "made from", "made with", "used to make", "used to prepare", "which grain", "which tuber", "which legume", "which plant", "what crop", "what seeds", "what nut")):
        families.append("ingredient_relation")
    if any(token in value for token in ("food group", "food category")):
        families.append("food_group")
    if any(token in value for token in ("which country", "which countries", "associated with")):
        families.append("geographic_provenance")
    if any(token in value for token in ("served with", "served alongside", "commonly eaten with")):
        families.append("eaten_with")
    return list(dict.fromkeys(families))


def _direct_relation_prediction(
    graph: Graph,
    store: KnowledgeGraphStore,
    question: str,
    family: str,
    food: URIRef,
) -> KGQueryPrediction:
    """Extract one direct non-numeric relation as a structured prediction.

    Args:
        graph: Frozen release graph.
        store: Readable-value helper over ``graph``.
        question: Original question text.
        family: Requested direct relation family.
        food: Uniquely resolved food resource.

    Returns:
        Evidence-backed prediction or explicit abstention.
    """
    predicate = RELATION_LABELS[family]
    values = list(graph.objects(food, predicate))
    if family == "common_name":
        values.extend(graph.objects(food, LOCAL_NAME_PREDICATE))
    if not values:
        return KGQueryPrediction(question, None, None, None, [str(food)], None, [], [], True, "no_graph_answer")
    answers = sorted({store.readable_value(value).replace("_", " ") for value in values}, key=str.casefold)
    evidence = [KGQueryBaseline._triple_line(food, predicate, value) for value in graph.objects(food, predicate)]
    if family == "common_name":
        evidence.extend(KGQueryBaseline._triple_line(food, LOCAL_NAME_PREDICATE, value) for value in graph.objects(food, LOCAL_NAME_PREDICATE))
    entities = [str(value) for value in values if isinstance(value, URIRef)]
    return KGQueryPrediction(question, None, answers, None, [str(food)], None, sorted(set(evidence)), [], False, answer_entity_iris=entities)


def _numeric_prediction(
    graph: Graph,
    store: KnowledgeGraphStore,
    baseline: KGQueryBaseline,
    question: str,
    family: str,
    foods: Sequence[URIRef],
) -> KGQueryPrediction:
    """Extract nutrient values without assuming a materialized sample node.

    The FAO table values in the frozen release are expressed on the table's
    100-g basis, but many food resources do not carry a separate ``sample``
    edge. This extractor therefore verifies component, quantity, value, and
    unit triples directly and records exactly those assertions as evidence.

    Args:
        graph: Frozen release graph.
        store: Readable-value helper over ``graph``.
        baseline: Component alias resolver shared with the evaluated baseline.
        question: Natural nutrient question.
        family: ``nutrient_lookup`` or ``nutrient_comparison``.
        foods: Uniquely resolved foods in question order.

    Returns:
        Numeric answer with RDF evidence, or an explicit abstention.
    """
    rows: list[tuple[URIRef, URIRef, object, object, object]] = []
    for food in foods:
        component = baseline._resolve_component(food, question)
        if component is None:
            return KGQueryPrediction(question, None, None, None, [str(value) for value in foods], None, [], [], True, "component_not_resolved")
        quantities = list(graph.objects(component, FOOD_COMPONENT_VALUE_PREDICATE))
        candidates = [
            (quantity, value, unit)
            for quantity in quantities
            for value in graph.objects(quantity, QUANTITY_VALUE_PREDICATE)
            for unit in graph.objects(quantity, QUANTITY_UNIT_PREDICATE)
        ]
        if len(candidates) != 1:
            return KGQueryPrediction(question, None, None, None, [str(value) for value in foods], None, [], [], True, "ambiguous_or_missing_value")
        quantity, value, unit = candidates[0]
        rows.append((food, component, quantity, value, unit))

    evidence = []
    for food, component, quantity, value, unit in rows:
        evidence.extend(
            [
                KGQueryBaseline._triple_line(food, FOOD_COMPONENT_PREDICATE, component),
                KGQueryBaseline._triple_line(component, FOOD_COMPONENT_VALUE_PREDICATE, quantity),
                KGQueryBaseline._triple_line(quantity, QUANTITY_VALUE_PREDICATE, value),
                KGQueryBaseline._triple_line(quantity, QUANTITY_UNIT_PREDICATE, unit),
            ]
        )
    if family == "nutrient_lookup":
        _, component, _, value, unit = rows[0]
        return KGQueryPrediction(
            question,
            None,
            str(value),
            store.readable_value(unit),
            [str(foods[0])],
            None,
            sorted(set(evidence)),
            [],
            False,
            answer_entity_iris=[str(component)],
        )

    units = {store.readable_value(row[4]) for row in rows}
    try:
        numeric = [(Decimal(str(row[3])), row) for row in rows]
    except InvalidOperation:
        return KGQueryPrediction(question, None, None, None, [str(value) for value in foods], None, [], [], True, "non_numeric_value")
    if len(units) != 1:
        return KGQueryPrediction(question, None, None, None, [str(value) for value in foods], None, [], [], True, "incomparable_measurements")
    winner = max(numeric, key=lambda item: item[0])[1][0]
    return KGQueryPrediction(
        question,
        None,
        baseline._display_label(store.label(winner)),
        None,
        [str(value) for value in foods],
        None,
        sorted(set(evidence)),
        [],
        False,
        answer_entity_iris=[str(winner)],
    )


def _status_for(
    question: str,
    families: Sequence[str],
    matches: Sequence[FoodMatch],
    resolved: Sequence[URIRef],
    required_foods: int,
    prediction: KGQueryPrediction,
) -> tuple[str, str]:
    """Assign a conservative draft status from resolution and fact evidence.

    Args:
        question: Original natural-language question.
        families: Requested relation families.
        matches: Maximal food mentions found in the question.
        resolved: Unique selected food resources.
        required_foods: Food count required by the primary family.
        prediction: Extracted primary-relation result.

    Returns:
        Draft status and a concise human-readable rationale.
    """
    if not families:
        return "unsupported", "The question requests a relation outside the frozen benchmark schema."
    if any(len(match.resources) > 1 for match in matches) and len(resolved) < required_foods:
        return "ambiguous", "The food mention maps to multiple resources in the frozen release."
    if len(resolved) < required_foods:
        return "unsupported", "The required food mention is not uniquely represented in the frozen release."
    if prediction.abstained:
        return "unsupported", "The food is represented, but the requested fact is absent from the frozen release."
    if (
        "main ingredient" in question.casefold()
        and isinstance(prediction.answer, list)
        and len(prediction.answer) > 1
    ):
        return "partially_answerable", "The graph lists ingredients but does not rank one as the main ingredient."
    if len(families) > 1:
        return "partially_answerable", "The primary requested fact is present; at least one additional clause requires separate verification."
    return "answerable", "The requested fact and its provenance are explicit in the frozen release."


def _provenance_evidence(
    graph: Graph,
    prediction: KGQueryPrediction,
    foods: Sequence[URIRef],
) -> tuple[list[str], list[str]]:
    """Collect provenance IRIs and their validating N-Triples statements.

    Args:
        graph: Frozen graph.
        prediction: Primary relation prediction.
        foods: Resolved food resources.

    Returns:
        Sorted source IRIs and provenance triples containing those IRIs.
    """
    resources = list(foods)
    resources.extend(URIRef(iri) for iri in prediction.answer_entity_iris)
    sources: set[str] = set()
    triples: set[str] = set()
    for resource in resources:
        for source in graph.objects(resource, PROV.wasDerivedFrom):
            if isinstance(source, URIRef):
                sources.add(str(source))
                triples.add(KGQueryBaseline._triple_line(resource, PROV.wasDerivedFrom, source))
    return sorted(sources), sorted(triples)


def _difficulty(families: Sequence[str], required_foods: int) -> str:
    """Map structural question demands to a reproducible difficulty label.

    Args:
        families: Requested relation families.
        required_foods: Number of entities needed by the primary family.

    Returns:
        ``simple``, ``moderate``, or ``complex``.
    """
    if len(families) > 1:
        return "complex"
    if required_foods > 1:
        return "moderate"
    return "simple"


def _json_cell(value: Any) -> str:
    """Serialize a canonical answer for the annotation CSV.

    Args:
        value: Scalar, list, or null answer.

    Returns:
        Empty text for null, otherwise deterministic JSON.
    """
    return "" if value is None else json.dumps(value, ensure_ascii=False)


def _write_csv(path: Path, rows: Sequence[dict[str, str]]) -> None:
    """Write homogeneous dictionaries as a UTF-8 CSV artifact.

    Args:
        path: Destination CSV path.
        rows: Ordered homogeneous row dictionaries.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
