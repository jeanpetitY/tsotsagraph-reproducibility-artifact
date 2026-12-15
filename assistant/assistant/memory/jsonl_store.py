from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


class JsonlStore:
    """Append-only JSONL storage for auditable interactions and feedback."""

    def __init__(self, path: Path) -> None:
        """Initialize the store.

        Args:
            path: JSONL file receiving appended records.
        """
        self.path = path

    def append(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Add identifiers and a UTC timestamp before appending a record.

        Args:
            payload: JSON-compatible record fields supplied by the caller.

        Returns:
            Complete record written to disk.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "id": str(uuid4()),
            "created_at": datetime.now(UTC).isoformat(),
            **payload,
        }
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False))
            file.write("\n")
        return record
