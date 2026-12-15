from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from indexation.records import IndexRecord


@dataclass(frozen=True)
class ManifestDiff:
    created: list[IndexRecord]
    updated: list[IndexRecord]
    unchanged: list[IndexRecord]
    deleted_vector_ids: list[str]


def load_manifest(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid manifest format: {path}")
    return {str(key): str(value) for key, value in data.items()}


def diff_records(records: list[IndexRecord], previous: dict[str, str]) -> ManifestDiff:
    current = {record.vector_id: record for record in records}
    created = []
    updated = []
    unchanged = []

    for vector_id, record in current.items():
        previous_hash = previous.get(vector_id)
        if previous_hash is None:
            created.append(record)
        elif previous_hash != record.content_hash:
            updated.append(record)
        else:
            unchanged.append(record)

    deleted_vector_ids = sorted(set(previous) - set(current))
    return ManifestDiff(
        created=created,
        updated=updated,
        unchanged=unchanged,
        deleted_vector_ids=deleted_vector_ids,
    )


def save_manifest(path: Path, records: list[IndexRecord]) -> None:
    data = {
        record.vector_id: record.content_hash
        for record in sorted(records, key=lambda item: item.vector_id)
    }
    save_manifest_data(path, data)


def save_manifest_data(path: Path, data: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
