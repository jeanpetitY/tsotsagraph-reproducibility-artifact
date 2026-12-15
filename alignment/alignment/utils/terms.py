from dataclasses import dataclass, field


@dataclass(frozen=True)
class Term:
    """Canonical label bundle used by all alignment targets."""

    iri: str
    label: str
    source: str
    kind: str
    aliases: tuple[str, ...] = field(default_factory=tuple)

    def searchable_labels(self) -> tuple[str, ...]:
        """Return the labels that should participate in lexical matching.

        Role:
            Combine the primary label and aliases while preserving order and
            removing duplicates.

        Returns:
            Tuple containing the primary label followed by unique aliases.
        """
        return tuple(dict.fromkeys((self.label, *self.aliases)))
