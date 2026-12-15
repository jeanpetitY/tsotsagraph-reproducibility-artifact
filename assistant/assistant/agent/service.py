from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from assistant.agent.tools import GroundedTools, ToolResult
from assistant.config import AssistantSettings
from assistant.memory.jsonl_store import JsonlStore
from assistant.models.schemas import EvidenceItem, ToolCallTrace


@dataclass(frozen=True)
class AgentResult:
    conversation_id: str
    message_id: str
    intent: str
    answer: str
    tool_trace: list[ToolCallTrace]
    evidence: list[EvidenceItem]


class GroundedAssistantService:
    """Coordinate deterministic retrieval, answer rendering, and trace storage."""

    def __init__(
        self,
        settings: AssistantSettings,
        tools: GroundedTools,
        conversation_store: JsonlStore,
    ) -> None:
        """Initialize the deterministic grounded baseline.

        Args:
            settings: Runtime limits and storage configuration.
            tools: Graph retrieval operations available to the service.
            conversation_store: Append-only store for complete run traces.
        """
        self.settings = settings
        self.tools = tools
        self.conversation_store = conversation_store

    def chat(
        self,
        query: str,
        conversation_id: str | None = None,
        top_k: int | None = None,
    ) -> AgentResult:
        """Answer one query using only deterministic graph operations.

        Args:
            query: Natural-language question submitted by the caller.
            conversation_id: Existing conversation identifier, when available.
            top_k: Optional retrieval limit overriding the configured default.

        Returns:
            Answer, evidence, and full tool trace for later evaluation.
        """
        conversation_id = conversation_id or str(uuid4())
        message_id = str(uuid4())
        intent = self.classify_intent(query)
        tool_results = self.act(intent=intent, query=query, top_k=top_k)
        answer = self.compose_answer(intent=intent, query=query, tool_results=tool_results)
        evidence = self.build_evidence(tool_results)
        trace = [
            ToolCallTrace(
                tool=result.name,
                input=result.input,
                output_summary=result.trace_summary(),
            )
            for result in tool_results
        ]
        self.conversation_store.append(
            {
                "conversation_id": conversation_id,
                "message_id": message_id,
                "query": query,
                "intent": intent,
                "answer": answer,
                "tool_trace": [trace_item.model_dump() for trace_item in trace],
                "evidence": [item.model_dump() for item in evidence],
            }
        )
        return AgentResult(
            conversation_id=conversation_id,
            message_id=message_id,
            intent=intent,
            answer=answer,
            tool_trace=trace,
            evidence=evidence,
        )

    def classify_intent(self, query: str) -> str:
        """Map a query to one of the supported retrieval intents.

        Args:
            query: Natural-language question to classify.

        Returns:
            Stable intent identifier used to select graph tools.
        """
        normalized = query.casefold()
        if any(term in normalized for term in ("cameroon", "cameroun")):
            return "foods_by_country"
        if any(
            term in normalized
            for term in ("apport", "nutrit", "nutrition", "nutrient", "protein", "protéine")
        ):
            return "nutrition"
        if any(term in normalized for term in ("ingredient", "ingrédient", "contient")):
            return "ingredient_search"
        return "entity_search"

    def act(self, intent: str, query: str, top_k: int | None) -> list[ToolResult]:
        """Execute graph tools associated with a classified intent.

        Args:
            intent: Intent returned by :meth:`classify_intent`.
            query: Original natural-language question.
            top_k: Optional retrieval limit.

        Returns:
            Ordered tool results used to render the answer.
        """
        limit = top_k or self.settings.default_top_k
        if intent == "foods_by_country":
            country = "Cameroon" if "cameroon" in query.casefold() else "Cameroun"
            return [self.tools.list_foods_by_country(country=country, limit=limit)]

        if intent == "nutrition":
            food_query = self.extract_food_query(query)
            return [
                self.tools.semantic_search_entities(food_query, kinds={"food"}, top_k=5),
                self.tools.get_food_nutrition(food_query=food_query, limit=self.settings.max_evidence),
            ]

        if intent == "ingredient_search":
            ingredient = self.extract_ingredient_query(query)
            return [
                self.tools.semantic_search_entities(ingredient, top_k=5),
                self.tools.find_meals_by_ingredient(ingredient_query=ingredient, limit=limit),
            ]

        return [self.tools.semantic_search_entities(query, top_k=limit)]

    def compose_answer(
        self,
        intent: str,
        query: str,
        tool_results: list[ToolResult],
    ) -> str:
        """Render a deterministic answer from structured tool outputs.

        Args:
            intent: Classified question intent.
            query: Original question, retained for traceability.
            tool_results: Results produced by the graph tools.

        Returns:
            Human-readable answer containing no unsupported model generation.
        """
        if intent == "foods_by_country":
            foods = tool_results[0].output
            if not foods:
                return "Je n'ai pas trouvé d'aliments liés au Cameroon dans le graphe RDF local."
            labels = ", ".join(food["label"] for food in foods[:10])
            return (
                f"J'ai trouvé {len(foods)} aliment(s) liés au Cameroon dans le graphe. "
                f"Exemples: {labels}."
            )

        if intent == "nutrition":
            nutrition = tool_results[-1].output
            if not nutrition:
                return "Je n'ai pas trouvé cet aliment dans le graphe RDF local."
            components = nutrition.get("components") or []
            if not components:
                return (
                    f"J'ai trouvé {nutrition['label']}, mais aucun composant nutritionnel "
                    "n'est attaché à cette ressource dans le graphe local."
                )
            compact = "; ".join(
                f"{item['name']}: {item['value'] or 'valeur non précisée'}"
                for item in components[:8]
            )
            return (
                f"Pour {nutrition['label']}, le graphe indique notamment: {compact}. "
                "Ces valeurs viennent des composants nutritionnels RDF liés à l'aliment."
            )

        if intent == "ingredient_search":
            meals = tool_results[-1].output
            ingredient = tool_results[-1].input["ingredient_query"]
            if not meals:
                return (
                    f"Je n'ai pas trouvé de repas/aliments mentionnant l'ingrédient "
                    f"'{ingredient}' dans le graphe local."
                )
            labels = ", ".join(meal["label"] for meal in meals[:10])
            return (
                f"J'ai trouvé {len(meals)} repas/aliment(s) qui mentionnent '{ingredient}' "
                f"comme ingrédient ou dans leur texte d'ingrédients. Exemples: {labels}."
            )

        matches = tool_results[0].output
        if not matches:
            return "Je n'ai pas trouvé d'entité correspondante dans l'index ou le graphe local."
        labels = ", ".join(match["label"] for match in matches[:8])
        return f"J'ai trouvé ces entités candidates dans la release RDF: {labels}."

    def build_evidence(self, tool_results: list[ToolResult]) -> list[EvidenceItem]:
        """Convert tool outputs into bounded API evidence records.

        Args:
            tool_results: Structured graph retrieval results.

        Returns:
            Evidence items capped by the configured maximum.
        """
        evidence = []
        for result in tool_results:
            output = result.output
            if isinstance(output, dict):
                if output.get("iri") and output.get("label"):
                    evidence.append(self._evidence_from_food(output))
                continue
            if not isinstance(output, list):
                continue
            for item in output[: self.settings.max_evidence]:
                if isinstance(item, dict) and item.get("iri") and item.get("label"):
                    evidence.append(self._evidence_from_food(item))
        return evidence[: self.settings.max_evidence]

    def _evidence_from_food(self, item: dict[str, Any]) -> EvidenceItem:
        """Build one evidence item from a food-shaped result dictionary.

        Args:
            item: Result containing at least an IRI and readable label.

        Returns:
            API evidence object with remaining fields represented as facts.
        """
        facts = {
            key: value
            for key, value in item.items()
            if key not in {"iri", "label"} and value not in (None, "", [], {})
        }
        return EvidenceItem(
            iri=item["iri"],
            label=item["label"],
            kind=item.get("kind") or "food",
            facts=facts,
        )

    @staticmethod
    def extract_food_query(query: str) -> str:
        """Extract a likely food name from a nutrition question.

        Args:
            query: Natural-language nutrition question.

        Returns:
            Cleaned food query used for entity resolution.
        """
        cleaned = query.strip(" ?!.")
        patterns = [
            r"(?:de|du|d'|pour)\s+(.+)$",
            r"nutrition(?:al)?\s+(?:of|for)\s+(.+)$",
        ]
        for pattern in patterns:
            match = re.search(pattern, cleaned, flags=re.IGNORECASE)
            if match:
                return match.group(1).strip(" ?!.")
        return cleaned

    @staticmethod
    def extract_ingredient_query(query: str) -> str:
        """Extract a likely ingredient name from an ingredient question.

        Args:
            query: Natural-language ingredient question.

        Returns:
            Cleaned ingredient query used for graph retrieval.
        """
        cleaned = query.strip(" ?!.")
        patterns = [
            r"(?:ingredient|ingrédient)\s+(.+)$",
            r"(?:avec|contiennent|contient|pour)\s+(?:ingredient|ingrédient)?\s*(.+)$",
            r"\b(fish|poisson|beef|chicken|palm oil|beans?)\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, cleaned, flags=re.IGNORECASE)
            if match:
                return match.group(1).strip(" ?!.")
        return cleaned
