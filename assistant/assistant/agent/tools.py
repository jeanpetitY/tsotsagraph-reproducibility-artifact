from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from assistant.agent.resolver import EntityResolver
from assistant.config import AssistantSettings
from assistant.kg.store import KnowledgeGraphStore


@dataclass(frozen=True)
class ToolResult:
    """Structured result and trace metadata for one graph operation."""
    name: str
    input: dict[str, Any]
    output: Any

    def trace_summary(self) -> dict[str, Any]:
        """Summarize output shape without duplicating retrieved evidence."""
        if isinstance(self.output, list):
            return {"count": len(self.output)}
        if isinstance(self.output, dict):
            summary = {"keys": sorted(self.output)}
            if "components" in self.output and isinstance(self.output["components"], list):
                summary["component_count"] = len(self.output["components"])
            return summary
        return {"type": type(self.output).__name__}


class GroundedTools:
    """Expose bounded deterministic retrieval operations over TSOTSAGraph."""
    def __init__(
        self,
        settings: AssistantSettings,
        kg: KnowledgeGraphStore,
        resolver: EntityResolver,
    ) -> None:
        """Initialize graph tools.

        Args:
            settings: Runtime retrieval limits.
            kg: Parsed immutable graph release.
            resolver: Deterministic entity resolver for the same release.
        """
        self.settings = settings
        self.kg = kg
        self.resolver = resolver

    def list_foods_by_country(self, country: str, limit: int | None = None) -> ToolResult:
        """List foods explicitly linked to a geographic area."""
        output = self.kg.foods_by_country(
            country=country,
            limit=limit or self.settings.default_top_k,
        )
        return ToolResult(
            name="list_foods_by_country",
            input={"country": country, "limit": limit or self.settings.default_top_k},
            output=output,
        )

    def get_food_nutrition(self, food_query: str, limit: int | None = None) -> ToolResult:
        """Retrieve structured nutritional facts for the best matching food."""
        output = self.kg.nutrition_for_food_query(
            query=food_query,
            limit=limit or self.settings.max_evidence,
        )
        return ToolResult(
            name="get_food_nutrition",
            input={"food_query": food_query, "limit": limit or self.settings.max_evidence},
            output=output,
        )

    def find_meals_by_ingredient(
        self, ingredient_query: str, limit: int | None = None
    ) -> ToolResult:
        """Find selected foods explicitly linked to a requested ingredient."""
        output = self.kg.meals_with_ingredient(
            ingredient_query=ingredient_query,
            limit=limit or self.settings.default_top_k,
        )
        return ToolResult(
            name="find_meals_by_ingredient",
            input={
                "ingredient_query": ingredient_query,
                "limit": limit or self.settings.default_top_k,
            },
            output=output,
        )

    def semantic_search_entities(
        self,
        query: str,
        kinds: set[str] | None = None,
        top_k: int | None = None,
    ) -> ToolResult:
        """Resolve graph entities by labels from the immutable release."""
        output = self.resolver.resolve(
            query=query,
            kinds=kinds,
            top_k=top_k or self.settings.default_top_k,
        )
        return ToolResult(
            name="semantic_search_entities",
            input={
                "query": query,
                "kinds": sorted(kinds) if kinds else None,
                "top_k": top_k or self.settings.default_top_k,
            },
            output=output,
        )


TOOL_DESCRIPTIONS = [
    {
        "name": "semantic_search_entities",
        "description": "Resolve candidate entities deterministically from labels in the frozen RDF release.",
    },
    {
        "name": "list_foods_by_country",
        "description": "List foods linked to a country or geographical area in the RDF graph.",
    },
    {
        "name": "get_food_nutrition",
        "description": "Return nutritional components and values for a food found in the RDF graph.",
    },
    {
        "name": "find_meals_by_ingredient",
        "description": "Find foods or meals whose direct ingredient links or ingredient text mention a requested ingredient.",
    },
]
