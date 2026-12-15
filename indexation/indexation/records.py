from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class IndexRecord:
    kind: str
    iri: str
    label: str
    text: str
    content_hash: str
    section: str | None = None
    aliases: tuple[str, ...] = ()
    classes: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        value = self.iri.rstrip("/")
        if "/" in value:
            return value.rsplit("/", 1)[-1]
        return value.rsplit(":", 1)[-1]

    @property
    def vector_id(self) -> str:
        base_id = f"{self.kind}:{self.id}"
        return f"{base_id}:{self.section}" if self.section else base_id

    def vector_metadata(self) -> dict[str, Any]:
        """Return JSON-compatible Qdrant payload metadata.

        Returns:
            Stable identity, labels, hashes, classes, aliases, and RDF-derived
            metadata suitable for filtering and result rendering.
        """
        metadata = {
            "kind": self.kind,
            "iri": self.iri,
            "id": self.id,
            "label": self.label,
            "content_hash": self.content_hash,
        }
        if self.section:
            metadata["section"] = self.section
        if self.aliases:
            metadata["aliases"] = list(self.aliases)
        if self.classes:
            metadata["classes"] = list(self.classes)
        for key, value in self.metadata.items():
            if isinstance(value, str | int | float | bool):
                metadata[key] = value
            elif isinstance(value, (list, tuple)):
                metadata[key] = [str(item) for item in value]
        return metadata

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["id"] = self.id
        data["vector_id"] = self.vector_id
        data["vector_metadata"] = self.vector_metadata()
        return data
