"""Qdrant adapter for the semantic-retrieval experimental condition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from assistant.config import AssistantSettings
from assistant.retrieval.embeddings import E5QueryEncoder


@dataclass(frozen=True)
class SemanticHit:
    """One scored and provenance-bearing Qdrant retrieval result."""

    point_id: str
    score: float
    payload: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        """Return a stable JSON-compatible representation of the result."""
        return {
            "point_id": self.point_id,
            "score": self.score,
            "payload": self.payload,
        }


class QdrantSemanticRetriever:
    """Retrieve frozen TSOTSAGraph food records by dense semantic similarity."""

    def __init__(
        self,
        settings: AssistantSettings,
        encoder: E5QueryEncoder | None = None,
    ) -> None:
        """Configure the Qdrant client and lazy query encoder.

        Args:
            settings: Versioned collection and embedding configuration.
            encoder: Optional encoder replacement used by focused tests.
        """
        from qdrant_client import QdrantClient

        self.settings = settings
        self.encoder = encoder or E5QueryEncoder(settings)
        self.client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            prefer_grpc=settings.qdrant_prefer_grpc,
            timeout=settings.qdrant_timeout,
        )

    def verify_collection(self) -> dict[str, Any]:
        """Verify collection existence, dimension, health, and indexed release.

        Returns:
            Collection identity and optimization counts for run manifests.

        Raises:
            ValueError: If the collection is missing or has a wrong dimension.
        """
        if not self.client.collection_exists(self.settings.qdrant_collection):
            raise ValueError(
                f"Qdrant collection not found: {self.settings.qdrant_collection}"
            )
        info = self.client.get_collection(self.settings.qdrant_collection)
        vectors = info.config.params.vectors
        dimension = getattr(vectors, "size", None)
        if dimension != self.settings.embedding_dimension:
            raise ValueError(
                f"Qdrant dimension mismatch: expected "
                f"{self.settings.embedding_dimension}, got {dimension}."
            )
        return {
            "url": self.settings.qdrant_url,
            "collection": self.settings.qdrant_collection,
            "status": str(info.status),
            "points_count": int(info.points_count or 0),
            "indexed_vectors_count": int(info.indexed_vectors_count or 0),
            "dimension": dimension,
            "release": self.settings.release_version,
        }

    def search(
        self,
        question: str,
        top_k: int,
        section_type: str | None = None,
    ) -> list[SemanticHit]:
        """Retrieve food records for a natural question without gold metadata.

        Args:
            question: Natural-language question supplied to the condition.
            top_k: Maximum number of scored points to return.
            section_type: Optional declared section filter for later ablations.

        Returns:
            Ranked food-section hits from the pinned graph release.
        """
        from qdrant_client import models

        must = [
            models.FieldCondition(
                key="kind", match=models.MatchValue(value="food")
            ),
            models.FieldCondition(
                key="release",
                match=models.MatchValue(value=self.settings.release_version),
            ),
        ]
        if section_type:
            must.append(
                models.FieldCondition(
                    key="section_type",
                    match=models.MatchValue(value=section_type),
                )
            )
        response = self.client.query_points(
            collection_name=self.settings.qdrant_collection,
            query=self.encoder.encode(question),
            query_filter=models.Filter(must=must),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        return [
            SemanticHit(
                point_id=str(point.id),
                score=float(point.score),
                payload=dict(point.payload or {}),
            )
            for point in response.points
        ]
