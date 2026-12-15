from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from indexation.config import IndexationSettings


class TextEmbeddingProvider(Protocol):
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class SentenceTransformerEmbeddingProvider:
    def __init__(
        self,
        model_name: str,
        dimension: int,
        revision: str | None = None,
        device: str | None = None,
    ) -> None:
        """Configure a reproducible local sentence-transformer embedder.

        Args:
            model_name: Hugging Face model identifier or local model path.
            dimension: Expected embedding vector dimension.
            revision: Optional pinned Hugging Face model revision.
            device: Optional inference device such as ``cpu`` or ``cuda``.
        """
        self.model_name = model_name
        self.dimension = dimension
        self.revision = revision
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "The local embedding provider requires the "
                    "'sentence-transformers' dependency."
                ) from exc
            self._model = SentenceTransformer(
                self.model_name,
                revision=self.revision,
                device=self.device,
            )
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(
            [self._document_text(text) for text in texts],
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return [self._coerce_vector(vector) for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode(
            self._query_text(text),
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return self._coerce_vector(vector)

    def _coerce_vector(self, vector: object) -> list[float]:
        values = vector.tolist() if hasattr(vector, "tolist") else vector
        if not isinstance(values, list):
            values = list(values)  # type: ignore[arg-type]
        if len(values) != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch for {self.model_name}: "
                f"expected {self.dimension}, got {len(values)}."
            )
        return [float(value) for value in values]

    def _document_text(self, text: str) -> str:
        return f"passage: {text}" if self._uses_e5_prefixes() else text

    def _query_text(self, text: str) -> str:
        return f"query: {text}" if self._uses_e5_prefixes() else text

    def _uses_e5_prefixes(self) -> bool:
        return "e5" in self.model_name.casefold()


def build_embedding_provider(settings: IndexationSettings) -> TextEmbeddingProvider:
    provider = settings.embedding_provider.casefold()
    if provider in {"local", "sentence-transformers", "sentence_transformers"}:
        return SentenceTransformerEmbeddingProvider(
            model_name=settings.embedding_model,
            dimension=settings.embedding_dimension,
            revision=settings.embedding_revision,
            device=settings.embedding_device,
        )
    raise ValueError(
        f"Unsupported INDEXATION_EMBEDDING_PROVIDER '{settings.embedding_provider}'. "
        "Supported values: local, sentence-transformers."
    )
