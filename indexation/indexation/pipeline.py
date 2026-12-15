from __future__ import annotations

from collections.abc import Iterable, Iterator
from time import perf_counter
from typing import Any, Callable

from indexation.config import IndexationSettings
from indexation.embeddings import TextEmbeddingProvider, build_embedding_provider
from indexation.export import build_extractor, summarize_records, write_jsonl
from indexation.integrity import verify_release
from indexation.manifest import diff_records, load_manifest, save_manifest, save_manifest_data
from indexation.qdrant_store import QdrantVectorStore
from indexation.records import IndexRecord


def chunks[T](items: list[T], size: int) -> Iterator[list[T]]:
    if size < 1:
        raise ValueError("Batch size must be greater than 0.")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def build_vector(
    record: IndexRecord,
    values: list[float],
    settings: IndexationSettings,
    graph_sha256: str,
) -> dict[str, Any]:
    payload = record.vector_metadata()
    payload.update(
        {
            "embedding_provider": settings.embedding_provider,
            "embedding_model": settings.embedding_model,
            "embedding_revision": settings.embedding_revision or "unversioned",
            "release": settings.release_version,
            "graph_sha256": graph_sha256,
            "text": record.text,
            "vector_id": record.vector_id,
        }
    )
    return {
        "id": record.vector_id,
        "values": values,
        "payload": payload,
    }


def index_graph_records(
    settings: IndexationSettings,
    kinds: set[str] | None = None,
    dry_run: bool = False,
    create_collection: bool = True,
    delete_missing: bool = True,
    records_output_file=None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    start_time = perf_counter()
    release = verify_release(settings)
    extractor = build_extractor(settings)
    records = list(extractor.iter_records(kinds=kinds))
    previous_manifest = load_manifest(settings.manifest_file)
    previous_manifest_for_diff = filter_manifest_by_kinds(previous_manifest, kinds)
    diff = diff_records(records, previous_manifest_for_diff)
    records_to_upsert = [*diff.created, *diff.updated]
    graph_sha256 = str(release["graph_sha256"])

    if records_output_file is not None:
        write_jsonl(records, records_output_file)

    summary = summarize_records(records)
    summary["diff"] = {
        "created": len(diff.created),
        "updated": len(diff.updated),
        "unchanged": len(diff.unchanged),
        "deleted": len(diff.deleted_vector_ids),
    }
    summary["qdrant"] = {
        "url": settings.qdrant_url,
        "collection": settings.qdrant_collection,
        "created_collection": False,
        "upserted": 0,
        "deleted": 0,
    }
    summary["dry_run"] = dry_run
    summary["manifest_file"] = str(settings.manifest_file)
    summary["graph_file"] = str(settings.graph_file)
    summary["graph_sha256"] = graph_sha256
    summary["release_version"] = settings.release_version
    summary["release"] = release
    summary["embedding"] = {
        "provider": settings.embedding_provider,
        "model": settings.embedding_model,
        "revision": settings.embedding_revision or "unversioned",
        "dimension": settings.embedding_dimension,
        "device": settings.embedding_device or "auto",
        "normalized": True,
    }
    if records_output_file is not None:
        summary["output_file"] = str(records_output_file)

    if dry_run:
        summary["execution_time_seconds"] = round(perf_counter() - start_time, 2)
        return summary

    store = QdrantVectorStore(settings)
    if create_collection:
        summary["qdrant"]["created_collection"] = store.ensure_collection()

    if progress:
        progress(
            f"Embedding {len(records_to_upsert)} changed records in "
            f"batches of {settings.upsert_batch_size}"
        )
    embedder = build_embedding_provider(settings)
    upserted = upsert_changed_records(
        records=records_to_upsert,
        embedder=embedder,
        store=store,
        settings=settings,
        graph_sha256=graph_sha256,
        progress=progress,
    )
    deleted = 0
    if delete_missing:
        deleted = delete_removed_records(
            vector_ids=diff.deleted_vector_ids,
            store=store,
            batch_size=settings.upsert_batch_size,
        )

    if kinds is None:
        save_manifest(settings.manifest_file, records)
    else:
        save_manifest_data(
            settings.manifest_file,
            merge_manifest_subset(previous_manifest, records, kinds),
        )
    summary["qdrant"]["upserted"] = upserted
    summary["qdrant"]["deleted"] = deleted
    summary["execution_time_seconds"] = round(perf_counter() - start_time, 2)
    return summary


def upsert_changed_records(
    records: list[IndexRecord],
    embedder: TextEmbeddingProvider,
    store: QdrantVectorStore,
    settings: IndexationSettings,
    graph_sha256: str,
    progress: Callable[[str], None] | None = None,
) -> int:
    upserted = 0
    total_batches = max(1, (len(records) + settings.upsert_batch_size - 1) // settings.upsert_batch_size)
    for batch_number, batch in enumerate(
        chunks(records, settings.upsert_batch_size), start=1
    ):
        texts = [record.text for record in batch]
        embeddings = embedder.embed_documents(texts)
        vectors = [
            build_vector(record, values, settings, graph_sha256)
            for record, values in zip(batch, embeddings, strict=True)
        ]
        upserted += store.upsert_vectors(vectors)
        if progress:
            progress(
                f"Upserted batch {batch_number}/{total_batches} "
                f"({upserted}/{len(records)} records)"
            )
    return upserted


def delete_removed_records(
    vector_ids: Iterable[str],
    store: QdrantVectorStore,
    batch_size: int,
) -> int:
    deleted = 0
    ids = list(vector_ids)
    for batch in chunks(ids, batch_size):
        deleted += store.delete_vectors(batch)
    return deleted


def filter_manifest_by_kinds(
    manifest: dict[str, str],
    kinds: set[str] | None,
) -> dict[str, str]:
    if kinds is None:
        return manifest
    prefixes = tuple(f"{kind}:" for kind in kinds)
    return {
        vector_id: content_hash
        for vector_id, content_hash in manifest.items()
        if vector_id.startswith(prefixes)
    }


def merge_manifest_subset(
    previous_manifest: dict[str, str],
    records: list[IndexRecord],
    kinds: set[str],
) -> dict[str, str]:
    prefixes = tuple(f"{kind}:" for kind in kinds)
    merged = {
        vector_id: content_hash
        for vector_id, content_hash in previous_manifest.items()
        if not vector_id.startswith(prefixes)
    }
    merged.update(
        {
            record.vector_id: record.content_hash
            for record in sorted(records, key=lambda item: item.vector_id)
        }
    )
    return dict(sorted(merged.items()))


def search_index(
    settings: IndexationSettings,
    query: str,
    top_k: int | None = None,
    include_values: bool = False,
) -> dict[str, Any]:
    embedder = build_embedding_provider(settings)
    store = QdrantVectorStore(settings)
    vector = embedder.embed_query(query)
    return {
        "query": query,
        "top_k": top_k or settings.query_top_k,
        "collection": settings.qdrant_collection,
        "matches": store.query(
            vector=vector,
            top_k=top_k or settings.query_top_k,
            include_values=include_values,
        ),
    }


def qdrant_stats(settings: IndexationSettings) -> dict[str, Any]:
    store = QdrantVectorStore(settings)
    stats = store.describe_stats()
    return {
        "url": settings.qdrant_url,
        "collection": settings.qdrant_collection,
        "stats": stats,
    }


def create_qdrant_snapshot(settings: IndexationSettings) -> dict[str, Any]:
    """Create and describe a snapshot of the versioned Qdrant collection."""
    store = QdrantVectorStore(settings)
    return {
        "collection": settings.qdrant_collection,
        "snapshot": store.create_snapshot(),
    }
