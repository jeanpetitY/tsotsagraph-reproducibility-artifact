"""Verify that frozen experiment manifests resolve inside the review artifact."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = (
    (
        "alignment",
        "data/established_matchers/ncit-components/manifest.json",
        ("inputs", "artifacts"),
    ),
    (
        "alignment",
        "data/end_to_end/ncit-components/output-audit/manifest-with-label-control.json",
        ("inputs", "artifacts.context", "artifacts.pool"),
    ),
    (
        "alignment",
        "data/end_to_end/ncit-components/output-audit/evaluation/"
        "ncit_component_extended_gold.manifest.json",
        ("inputs", "extended_gold"),
    ),
    (
        "alignment",
        "data/end_to_end/ncit-components/"
        "complete-vocabulary-equal-call-control-comparison.json",
        ("inputs",),
    ),
    (
        "assistant",
        "experiments/supported-human-qa-protocol.json",
        ("frozen_files",),
    ),
)


def _records(value: Any) -> Iterable[dict[str, Any]]:
    """Yield nested manifest records that bind a path to a SHA-256 digest."""
    if isinstance(value, dict):
        if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
            yield value
        for nested in value.values():
            yield from _records(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _records(nested)


def _sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select(value: dict[str, Any], dotted_path: str) -> Any:
    """Resolve one dot-separated mapping path from a manifest."""
    current: Any = value
    for key in dotted_path.split("."):
        current = current[key]
    return current


def verify_dependencies(
    root: Path = ROOT,
    selected_paths: set[str] | None = None,
) -> dict[str, Any]:
    """Validate frozen manifest dependencies and optional archive membership.

    Args:
        root: Repository or extracted artifact root.
        selected_paths: Optional repository-relative paths selected for a ZIP.

    Returns:
        Counts, conformance, and one record for every failed dependency check.
    """
    checked: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []

    for base_directory, relative_manifest, sections in MANIFESTS:
        manifest_root = root / base_directory
        manifest = manifest_root / relative_manifest
        if not manifest.is_file():
            failures.append(
                {
                    "path": f"{base_directory}/{relative_manifest}",
                    "error": "missing_manifest",
                }
            )
            continue
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        records = (
            record
            for section in sections
            for record in _records(_select(payload, section))
        )
        for record in records:
            dependency = (manifest_root / record["path"]).resolve()
            try:
                repository_relative = dependency.relative_to(root.resolve()).as_posix()
            except ValueError:
                failures.append({"path": str(dependency), "error": "outside_artifact_root"})
                continue
            if repository_relative in checked:
                continue

            result: dict[str, Any] = {"path": repository_relative}
            if not dependency.is_file():
                result["error"] = "missing_file"
            elif selected_paths is not None and repository_relative not in selected_paths:
                result["error"] = "not_selected_for_archive"
            elif "size_bytes" in record and dependency.stat().st_size != int(
                record["size_bytes"]
            ):
                result["error"] = "size_mismatch"
            elif _sha256(dependency) != record["sha256"]:
                result["error"] = "sha256_mismatch"
            else:
                result["valid"] = True

            checked[repository_relative] = result
            if not result.get("valid"):
                failures.append(result)

    return {
        "schema_version": 1,
        "manifest_count": len(MANIFESTS),
        "dependency_count": len(checked),
        "failure_count": len(failures),
        "conforms": not failures,
        "failures": failures,
    }


def main() -> None:
    """Verify dependencies from the current repository or extracted artifact."""
    report = verify_dependencies()
    print(json.dumps(report, indent=2, ensure_ascii=True))
    raise SystemExit(0 if report["conforms"] else 1)


if __name__ == "__main__":
    main()
