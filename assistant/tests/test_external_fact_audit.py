"""Regression tests for external question fact auditing."""

from __future__ import annotations

from rdflib import URIRef

from assistant.benchmark.external_fact_audit import (
    _clean_food_phrase,
    _question_families,
    _resolve_food_phrases,
)


def test_phrase_resolution_does_not_replace_complete_food_with_generic_token() -> None:
    """A full porridge name must not collapse to rice or sugar."""
    complete = URIRef("urn:food:porridge")
    matches = _resolve_food_phrases(
        ["rice porridge with coconut and sugar"],
        {
            "rice": (URIRef("urn:food:rice"),),
            "sugar": (URIRef("urn:food:sugar"),),
            "rice porridge with coconut and sugar": (complete,),
        },
    )

    assert [match.resources for match in matches] == [(complete,)]


def test_phrase_resolution_allows_only_close_spelling_variation() -> None:
    """Resolve source spelling differences without dropping content words."""
    food = URIRef("urn:food:sorghum-millet-ugali")
    matches = _resolve_food_phrases(
        ["sorghum and millet ugali"],
        {"sorgum and millet ugali": (food,)},
    )

    assert matches[0].resources == (food,)
    assert matches[0].match_type == "normalized_fuzzy_unique"


def test_parenthetical_alias_is_removed_from_primary_food_phrase() -> None:
    """Treat a parenthetical common name as metadata, not required identity."""
    assert _clean_food_phrase("Rice bun (Kitumbua)") == "rice bun"


def test_scientific_name_is_primary_in_compound_ingredient_question() -> None:
    """Do not answer a scientific-name request with an ingredient list."""
    families = _question_families(
        "What is the scientific name of the main plant ingredient in Eru?"
    )

    assert families[:2] == ["scientific_name", "ingredient_relation"]
