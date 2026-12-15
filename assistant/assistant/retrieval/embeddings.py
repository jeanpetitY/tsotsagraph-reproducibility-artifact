"""Pinned query encoder used by the semantic-retrieval baseline."""

from __future__ import annotations

from assistant.config import AssistantSettings


class E5QueryEncoder:
    """Encode natural questions with the model used to build the Qdrant index."""

    def __init__(self, settings: AssistantSettings) -> None:
        """Configure a lazy sentence-transformer query encoder.

        Args:
            settings: Pinned model, revision, dimension, and device settings.
        """
        self.settings = settings
        self._model = None

    @property
    def model(self):
        """Load and return the pinned sentence-transformer model on first use."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.settings.embedding_model,
                revision=self.settings.embedding_revision,
                device=self.settings.embedding_device,
            )
        return self._model

    def encode(self, question: str) -> list[float]:
        """Encode one natural-language question as a normalized E5 query.

        Args:
            question: User or benchmark question supplied without gold metadata.

        Returns:
            Normalized dense vector matching the indexed collection dimension.
        """
        vector = self.model.encode(
            f"query: {question}",
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        values = vector.tolist()
        if len(values) != self.settings.embedding_dimension:
            raise ValueError(
                "Query embedding dimension mismatch: "
                f"expected {self.settings.embedding_dimension}, got {len(values)}."
            )
        return [float(value) for value in values]
