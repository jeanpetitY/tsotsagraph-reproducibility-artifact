"""Build a deterministic archive of frozen QA experimental artifacts."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any


_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)


def _sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _expand_files(root: Path, patterns: list[str]) -> list[Path]:
    """Expand configured paths and globs into unique regular files.

    Args:
        root: Assistant module directory used as the archive root.
        patterns: Relative paths or glob patterns to include.

    Returns:
        Sorted unique files contained within ``root``.
    """
    files: set[Path] = set()
    resolved_root = root.resolve()
    for pattern in patterns:
        matches = list(root.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"Artifact pattern matched no files: {pattern}")
        for match in matches:
            if not match.is_file() or match.name.endswith(".partial"):
                continue
            resolved = match.resolve()
            if not resolved.is_relative_to(resolved_root):
                raise ValueError(f"Artifact escapes archive root: {match}")
            files.add(resolved)
    return sorted(files, key=lambda path: path.relative_to(resolved_root).as_posix())


def _verify_frozen_hashes(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Verify benchmark and prediction hashes recorded by frozen reports."""
    protocol_path = root / config["protocol"]
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    benchmark = protocol["benchmark"]
    benchmark_checks = {
        "development": (
            root / config["benchmark_development"],
            benchmark["development_sha256"],
        ),
        "test": (root / config["benchmark_test"], benchmark["test_sha256"]),
    }
    verified: dict[str, Any] = {
        "benchmark": {},
        "predictions": {},
        "challenges": {},
    }
    for name, (path, expected) in benchmark_checks.items():
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(f"Benchmark checksum mismatch for {path}.")
        verified["benchmark"][name] = actual

    report_path = root / config["analysis_report"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for name, condition in report["conditions"].items():
        path = root / condition["predictions"]
        actual = _sha256(path)
        expected = condition["predictions_sha256"]
        if actual != expected:
            raise ValueError(f"Prediction checksum mismatch for {path}.")
        verified["predictions"][name] = actual

    challenge_report_name = config.get("challenge_analysis_report")
    if challenge_report_name:
        challenge_report_path = root / challenge_report_name
        challenge_report = json.loads(
            challenge_report_path.read_text(encoding="utf-8")
        )
        for name, condition in challenge_report["conditions"].items():
            verified["challenges"][name] = {}
            for artifact in ("robustness", "abstention", "summary"):
                path = root / condition["files"][artifact]
                actual = _sha256(path)
                expected = condition["files"][f"{artifact}_sha256"]
                if actual != expected:
                    raise ValueError(
                        f"Challenge checksum mismatch for {path}."
                    )
                verified["challenges"][name][artifact] = actual
    return verified


def _zip_info(name: str) -> zipfile.ZipInfo:
    """Create stable ZIP metadata independent of host and creation time."""
    info = zipfile.ZipInfo(name, date_time=_ZIP_TIMESTAMP)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def build_qa_artifact(
    config_file: Path,
    output_file: Path,
    root: Path | None = None,
) -> dict[str, Any]:
    """Verify and package frozen QA inputs, predictions, and reports.

    Args:
        config_file: JSON artifact configuration relative to the current module.
        output_file: Destination deterministic ZIP archive.
        root: Optional archive root; defaults to the current working directory.

    Returns:
        Archive path, checksum, size, and internal file count.
    """
    archive_root = (root or Path.cwd()).resolve()
    config = json.loads(config_file.read_text(encoding="utf-8"))
    verified = _verify_frozen_hashes(archive_root, config)
    files = _expand_files(archive_root, list(config["include"]))
    entries = [
        {
            "path": path.relative_to(archive_root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in files
    ]
    manifest = {
        "artifact": config["artifact"],
        "schema_version": 1,
        "release": config["release"],
        "frozen_protocol": config["protocol"],
        "verification": verified,
        "file_count": len(entries),
        "files": entries,
    }
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_file.with_suffix(f"{output_file.suffix}.tmp")
    with zipfile.ZipFile(
        temporary,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        archive.writestr(_zip_info("artifact-manifest.json"), manifest_bytes)
        for path, entry in zip(files, entries, strict=True):
            archive.writestr(_zip_info(entry["path"]), path.read_bytes())
    temporary.replace(output_file)
    digest = _sha256(output_file)
    checksum_file = output_file.with_suffix(f"{output_file.suffix}.sha256")
    checksum_file.write_text(f"{digest}  {output_file.name}\n", encoding="ascii")
    return {
        "artifact": config["artifact"],
        "output_file": str(output_file),
        "checksum_file": str(checksum_file),
        "sha256": digest,
        "size_bytes": output_file.stat().st_size,
        "file_count": len(entries),
    }
