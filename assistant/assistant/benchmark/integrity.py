"""Integrity checks for the immutable graph used by QA experiments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ReleaseIntegrity:
    """Verified identity of the graph release used by an experiment."""

    release_version: str
    graph_file: str
    manifest_file: str
    size_bytes: int
    sha256: str
    triple_count: int | None

    def as_dict(self) -> dict[str, Any]:
        """Serialize the integrity result.

        Returns:
            A JSON-compatible dictionary.
        """
        return asdict(self)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute a file SHA-256 digest without loading it entirely in memory.

    Args:
        path: File whose bytes must be hashed.
        chunk_size: Number of bytes read per iteration.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_release_integrity(
    graph_file: Path,
    manifest_file: Path,
    expected_version: str,
) -> ReleaseIntegrity:
    """Verify that a graph is the exact release declared by its manifest.

    Args:
        graph_file: Final linked RDF graph used by the experiment.
        manifest_file: Release manifest containing file identity and statistics.
        expected_version: Release identifier required by the experiment protocol.

    Returns:
        Verified release metadata suitable for run records.

    Raises:
        FileNotFoundError: If the graph or manifest is missing.
        ValueError: If version, size, or checksum differs from the manifest.
    """
    if not graph_file.is_file():
        raise FileNotFoundError(f"Graph release not found: {graph_file}")
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Release manifest not found: {manifest_file}")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    version = str(manifest.get("version", ""))
    if version != expected_version:
        raise ValueError(
            f"Expected release {expected_version}, but manifest declares {version or 'none'}."
        )

    candidates = [
        item
        for item in manifest.get("files", [])
        if Path(str(item.get("path", ""))).name == graph_file.name
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"Manifest must declare exactly one file named {graph_file.name}; "
            f"found {len(candidates)}."
        )
    declaration = candidates[0]
    actual_size = graph_file.stat().st_size
    expected_size = int(declaration["size_bytes"])
    if actual_size != expected_size:
        raise ValueError(
            f"Graph size mismatch: expected {expected_size}, found {actual_size}."
        )

    actual_sha256 = sha256_file(graph_file)
    expected_sha256 = str(declaration["sha256"])
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Graph checksum mismatch: expected {expected_sha256}, found {actual_sha256}."
        )

    triple_count = (
        manifest.get("statistics", {}).get("layers", {}).get("final_triples")
    )
    return ReleaseIntegrity(
        release_version=version,
        graph_file=graph_file.name,
        manifest_file=manifest_file.name,
        size_bytes=actual_size,
        sha256=actual_sha256,
        triple_count=int(triple_count) if triple_count is not None else None,
    )
