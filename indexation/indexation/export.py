from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from indexation.config import IndexationSettings
from indexation.extractor import GraphRecordExtractor
from indexation.integrity import verify_release
from indexation.manifest import diff_records, load_manifest, save_manifest
from indexation.records import IndexRecord


def build_records(settings: IndexationSettings, kinds: set[str] | None = None) -> list[IndexRecord]:
    verify_release(settings)
    extractor = GraphRecordExtractor.from_file(
        graph_file=str(settings.graph_file),
        graph_format=settings.graph_format,
    )
    return list(extractor.iter_records(kinds=kinds))


def build_extractor(settings: IndexationSettings) -> GraphRecordExtractor:
    verify_release(settings)
    return GraphRecordExtractor.from_file(
        graph_file=str(settings.graph_file),
        graph_format=settings.graph_format,
    )


def write_jsonl(records: list[IndexRecord], output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record.as_dict(), ensure_ascii=False))
            file.write("\n")


def summarize_records(records: list[IndexRecord]) -> dict[str, object]:
    """Summarize extracted records by entity kind and retrieval section.

    Args:
        records: Canonical records extracted from the frozen RDF release.

    Returns:
        Total record count plus deterministic kind and food-section counts.
    """
    counts = Counter(record.kind for record in records)
    section_counts = Counter(
        str(record.metadata.get("section_type", record.section))
        for record in records
        if record.section is not None
    )
    return {
        "total": len(records),
        "by_kind": dict(sorted(counts.items())),
        "food_sections": dict(sorted(section_counts.items())),
    }


def build_download_style_stats(settings: IndexationSettings) -> dict[str, object]:
    return build_extractor(settings).food_stats()


def prepare_indexation(
    settings: IndexationSettings,
    output_file: Path | None = None,
    kinds: set[str] | None = None,
    write_manifest: bool = False,
) -> dict[str, object]:
    extractor = build_extractor(settings)
    records = list(extractor.iter_records(kinds=kinds))
    previous_manifest = load_manifest(settings.manifest_file)
    diff = diff_records(records, previous_manifest)

    if output_file is not None:
        write_jsonl(records, output_file)
    if write_manifest:
        save_manifest(settings.manifest_file, records)

    summary = summarize_records(records)
    summary["diff"] = {
        "created": len(diff.created),
        "updated": len(diff.updated),
        "unchanged": len(diff.unchanged),
        "deleted": len(diff.deleted_vector_ids),
    }
    summary["graph_file"] = str(settings.graph_file)
    summary["release"] = verify_release(settings)
    summary["manifest_file"] = str(settings.manifest_file)
    summary["download_style_stats"] = extractor.food_stats()
    if output_file is not None:
        summary["output_file"] = str(output_file)
    return summary
