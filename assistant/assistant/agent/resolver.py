"""Deterministic entity resolution over the pinned RDF release."""

from __future__ import annotations

from typing import Any

from assistant.kg.store import KnowledgeGraphStore


class EntityResolver:
    """Resolve entities using labels contained in the frozen graph release."""

    def __init__(self, kg: KnowledgeGraphStore) -> None:
        """Initialize the resolver.

        Args:
            kg: Parsed TSOTSAGraph store used as the source of truth.
        """
        self.kg = kg

    def resolve(
        self,
        query: str,
        kinds: set[str] | None = None,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Rank graph entities by deterministic lexical similarity.

        Args:
            query: Natural-language label or name to resolve.
            kinds: Optional entity kinds retained after ranking.
            top_k: Maximum number of candidates returned.

        Returns:
            Ranked candidates with their IRI, label, kind, score, and source.
        """
        matches = self.kg.resolve_entities(query, limit=max(top_k, 30))
        results = [
            {
                "iri": match.iri,
                "label": match.label,
                "kind": match.kind,
                "score": match.score,
                "source": "frozen-rdf-label",
            }
            for match in matches
            if not kinds or match.kind in kinds
        ]
        return results[:top_k]
