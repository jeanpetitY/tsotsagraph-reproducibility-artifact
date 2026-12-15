"""Integrity checks for the immutable graph consumed by indexation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from indexation.config import IndexationSettings


def sha256_file(path: Path) -> str:
    """Compute a file checksum without loading the complete graph into memory.

    Args:
        path: File whose bytes are hashed.

    Returns:
        Lowercase SHA-256 hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_release(settings: IndexationSettings) -> dict[str, Any]:
    """Verify graph version, size, and checksum against its release manifest.

    Args:
        settings: Paths and expected release version for indexation.

    Returns:
        Verified release identity used in manifests and Qdrant payloads.

    Raises:
        ValueError: If the release metadata or graph bytes do not match.
    """
    manifest = json.loads(
        settings.release_manifest_file.read_text(encoding="utf-8")
    )
    if manifest.get("version") != settings.release_version:
        raise ValueError(
            "Release version mismatch: "
            f"expected {settings.release_version}, got {manifest.get('version')}"
        )
    graph_entry = next(
        (
            entry
            for entry in manifest.get("files", [])
            if Path(str(entry.get("path", ""))).name == settings.graph_file.name
        ),
        None,
    )
    if graph_entry is None:
        raise ValueError(
            f"Graph {settings.graph_file.name} is absent from the release manifest."
        )
    actual_size = settings.graph_file.stat().st_size
    if actual_size != int(graph_entry["size_bytes"]):
        raise ValueError(
            f"Graph size mismatch: expected {graph_entry['size_bytes']}, got {actual_size}"
        )
    actual_sha256 = sha256_file(settings.graph_file)
    if actual_sha256 != graph_entry["sha256"]:
        raise ValueError(
            "Graph checksum mismatch: "
            f"expected {graph_entry['sha256']}, got {actual_sha256}"
        )
    return {
        "version": settings.release_version,
        "graph_file": settings.graph_file.name,
        "graph_sha256": actual_sha256,
        "size_bytes": actual_size,
        "manifest_file": settings.release_manifest_file.name,
    }
