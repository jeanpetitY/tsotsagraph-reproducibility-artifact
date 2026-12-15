"""Qdrant vector-store adapter for reproducible TSOTSAGraph indexing."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from indexation.config import IndexationSettings


POINT_NAMESPACE = uuid.UUID("b069a8c8-14ad-52ee-a362-6f61de4a9588")


def stable_point_id(vector_id: str) -> str:
    """Map an application vector identifier to a deterministic Qdrant UUID.

    Args:
        vector_id: Stable record key such as ``food:R715068:nutrition``.

    Returns:
        UUIDv5 string accepted as a Qdrant point identifier.
    """
    return str(uuid.uuid5(POINT_NAMESPACE, vector_id))


class QdrantVectorStore:
    """Manage one versioned Qdrant collection and its RDF payloads."""

    def __init__(self, settings: IndexationSettings) -> None:
        """Initialize a lazy Qdrant client.

        Args:
            settings: Collection, connection, and vector configuration.
        """
        self.settings = settings
        self.collection_name = settings.qdrant_collection
        self._client = None

    @property
    def client(self):
        """Return the lazily constructed official Qdrant client."""
        if self._client is None:
            try:
                from qdrant_client import QdrantClient
            except ImportError as error:
                raise RuntimeError("The qdrant-client dependency is missing.") from error
            self._client = QdrantClient(
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key,
                prefer_grpc=self.settings.qdrant_prefer_grpc,
                timeout=self.settings.qdrant_timeout,
            )
        return self._client

    def ensure_collection(self) -> bool:
        """Create or reconcile the configured collection and payload indexes.

        Returns:
            ``True`` when a new collection was created.
        """
        from qdrant_client import models

        collection_exists = self.client.collection_exists(self.collection_name)
        distance_name = self.settings.qdrant_distance.upper()
        try:
            distance = models.Distance[distance_name]
        except KeyError as error:
            raise ValueError(
                f"Unsupported Qdrant distance: {self.settings.qdrant_distance}"
            ) from error
        optimizers_config = models.OptimizersConfigDiff(
            indexing_threshold=self.settings.qdrant_indexing_threshold,
        )
        existing_payload_fields: set[str] = set()
        if collection_exists:
            collection_info = self.client.get_collection(self.collection_name)
            existing_payload_fields = set(collection_info.payload_schema or {})
            self.client.update_collection(
                collection_name=self.collection_name,
                optimizers_config=optimizers_config,
            )
        else:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.settings.embedding_dimension,
                    distance=distance,
                ),
                optimizers_config=optimizers_config,
            )
        for field_name in (
            "kind",
            "iri",
            "food_iri",
            "section_type",
            "release",
            "content_hash",
        ):
            if field_name in existing_payload_fields:
                continue
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )
        return not collection_exists

    def upsert_vectors(self, vectors: Sequence[Mapping[str, Any]]) -> int:
        """Insert or replace one batch of embedded records.

        Args:
            vectors: Records containing ``id``, ``values``, and ``payload``.

        Returns:
            Number of submitted Qdrant points.
        """
        if not vectors:
            return 0
        from qdrant_client import models

        points = [
            models.PointStruct(
                id=stable_point_id(str(vector["id"])),
                vector=list(vector["values"]),
                payload=dict(vector["payload"]),
            )
            for vector in vectors
        ]
        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )
        return len(points)

    def delete_vectors(self, vector_ids: Sequence[str]) -> int:
        """Delete records by their stable application identifiers.

        Args:
            vector_ids: Record keys previously mapped to deterministic UUIDs.

        Returns:
            Number of submitted point deletions.
        """
        if not vector_ids:
            return 0
        from qdrant_client import models

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.PointIdsList(
                points=[stable_point_id(vector_id) for vector_id in vector_ids]
            ),
            wait=True,
        )
        return len(vector_ids)

    def query(
        self,
        vector: Sequence[float],
        top_k: int,
        include_values: bool = False,
    ) -> list[dict[str, Any]]:
        """Run dense similarity search in the versioned collection.

        Args:
            vector: Normalized query embedding.
            top_k: Maximum number of points returned.
            include_values: Whether raw embedding vectors are returned.

        Returns:
            Plain dictionaries containing score, payload, and optional vector.
        """
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=list(vector),
            limit=top_k,
            with_payload=True,
            with_vectors=include_values,
        )
        return [self._point_to_dict(point) for point in response.points]

    def describe_stats(self) -> dict[str, Any]:
        """Return collection metadata and point counts as plain data."""
        return self._to_plain_data(
            self.client.get_collection(collection_name=self.collection_name)
        )

    def create_snapshot(self) -> dict[str, Any]:
        """Create a collection snapshot for archival reproducibility."""
        return self._to_plain_data(
            self.client.create_snapshot(
                collection_name=self.collection_name,
                wait=True,
            )
        )

    def _point_to_dict(self, point: Any) -> dict[str, Any]:
        """Convert one scored point into a stable JSON-compatible result."""
        data = {
            "id": str(point.id),
            "score": float(point.score),
            "payload": dict(point.payload or {}),
        }
        if point.vector is not None:
            data["vector"] = point.vector
        return data

    def _to_plain_data(self, value: Any) -> Any:
        """Recursively convert Qdrant response models to JSON-compatible data."""
        if hasattr(value, "model_dump"):
            return self._to_plain_data(value.model_dump())
        if isinstance(value, Mapping):
            return {key: self._to_plain_data(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._to_plain_data(item) for item in value]
        return value
