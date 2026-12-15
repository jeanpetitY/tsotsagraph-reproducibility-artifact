import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path


RESULT_GROUPS = (
    ("data/evaluation", "evaluation", True),
    ("data/agreement/evaluation", "agreement", True),
    ("data/end_to_end/evaluation", "end_to_end/evaluation", False),
)
EXPERIMENT_FILES = (
    "experiments/alignment-benchmark.json",
    "experiments/agreement-sample.json",
)
METHOD_FILES = (
    "main.py",
    "alignment/context/baselines.py",
    "alignment/context/ambiguity.py",
    "alignment/context/benchmark.py",
    "alignment/context/error_analysis.py",
    "alignment/context/evaluation.py",
    "alignment/context/profiles.py",
    "alignment/context/reranker.py",
    "alignment/context/splits.py",
    "alignment/services/end_to_end.py",
    "alignment/services/end_to_end_evaluation.py",
    "alignment/services/established_matchers.py",
    "alignment/services/rq1_coverage.py",
)


def freeze_alignment_results(
    project_dir: Path,
    version: str,
    releases_dir: Path,
) -> dict[str, object]:
    """Create one immutable, checksummed alignment-result release.

    Args:
        project_dir: Alignment module root containing ``data`` and ``experiments``.
        version: Result release identifier, with or without a leading ``v``.
        releases_dir: Parent directory in which the immutable release is created.

    Returns:
        Release metadata including its path, file count, and checksums.

    Raises:
        FileExistsError: If the requested release or temporary directory exists.
        FileNotFoundError: If a required result or experiment input is absent.
        RuntimeError: If no evaluation artifacts are available to freeze.
    """
    normalized_version = _normalize_version(version)
    release_dir = releases_dir / normalized_version
    temporary_dir = releases_dir / f".{normalized_version}.tmp"
    if release_dir.exists():
        raise FileExistsError(
            f"Result release already exists and is immutable: {release_dir}"
        )
    if temporary_dir.exists():
        raise FileExistsError(f"Temporary release directory already exists: {temporary_dir}")

    copied_files: list[Path] = []
    try:
        temporary_dir.mkdir(parents=True)
        for source_reference, destination_reference, required in RESULT_GROUPS:
            source_dir = project_dir / source_reference
            if not source_dir.is_dir():
                if required:
                    raise FileNotFoundError(f"Result directory not found: {source_dir}")
                continue
            for source_file in sorted(path for path in source_dir.rglob("*") if path.is_file()):
                if source_file.name == ".gitkeep":
                    continue
                relative = source_file.relative_to(source_dir)
                destination = temporary_dir / destination_reference / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_file, destination)
                copied_files.append(destination)

        if not copied_files:
            raise RuntimeError("No alignment result artifacts were found to freeze")

        for reference in EXPERIMENT_FILES:
            source_file = project_dir / reference
            if not source_file.is_file():
                raise FileNotFoundError(f"Experiment file not found: {source_file}")
            destination = temporary_dir / "experiments" / source_file.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_file, destination)
            copied_files.append(destination)

        manifest = {
            "schema_version": 1,
            "release": normalized_version,
            "created_at": datetime.now(UTC).isoformat(),
            "scope": "alignment results only",
            "knowledge_graph_release": "v2.1.0",
            "git": _git_state(project_dir),
            "method_files": [
                _source_entry(project_dir / reference, project_dir)
                for reference in METHOD_FILES
            ],
            "files": [
                _release_entry(path, temporary_dir)
                for path in sorted(copied_files)
            ],
        }
        manifest_file = temporary_dir / "manifest.json"
        manifest_file.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        checksum_files = [*copied_files, manifest_file]
        checksums_file = temporary_dir / "SHA256SUMS"
        checksums_file.write_text(
            "".join(
                f"{_sha256(path)}  {path.relative_to(temporary_dir)}\n"
                for path in sorted(checksum_files)
            ),
            encoding="utf-8",
        )
        temporary_dir.rename(release_dir)
    except Exception:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        raise

    return {
        "release": normalized_version,
        "release_dir": str(release_dir),
        "result_file_count": len(copied_files),
        "manifest_sha256": _sha256(release_dir / "manifest.json"),
        "checksums_file": str(release_dir / "SHA256SUMS"),
    }


def verify_alignment_result_release(release_dir: Path) -> dict[str, object]:
    """Verify every checksum in a frozen alignment-result release.

    Args:
        release_dir: Immutable release directory containing ``SHA256SUMS``.

    Returns:
        Verification summary with the number of checked files.

    Raises:
        FileNotFoundError: If the release or checksum file does not exist.
        ValueError: If an entry is malformed, missing, or has a wrong checksum.
    """
    checksum_file = release_dir / "SHA256SUMS"
    if not checksum_file.is_file():
        raise FileNotFoundError(f"Checksum file not found: {checksum_file}")
    checked = 0
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            expected, relative = line.split("  ", 1)
        except ValueError as error:
            raise ValueError(f"Malformed checksum entry: {line}") from error
        path = release_dir / relative
        if not path.is_file():
            raise ValueError(f"Frozen result file is missing: {relative}")
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(
                f"Checksum mismatch for {relative}: expected {expected}, got {actual}"
            )
        checked += 1
    return {"release_dir": str(release_dir), "verified_file_count": checked}


def _normalize_version(version: str) -> str:
    """Normalize a non-empty release identifier with a leading ``v``.

    Args:
        version: User-provided release identifier.

    Returns:
        Canonical release identifier.
    """
    value = version.strip()
    if not value:
        raise ValueError("Result release version must not be empty")
    return value if value.startswith("v") else f"v{value}"


def _git_state(project_dir: Path) -> dict[str, object]:
    """Capture the repository commit and dirty state without modifying Git.

    Args:
        project_dir: Alignment directory located inside the repository.

    Returns:
        Commit identifier and whether tracked or untracked changes are present.
    """
    repository = project_dir.parent
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        [
            "git",
            "status",
            "--porcelain",
            "--",
            "alignment",
            ":(exclude)alignment/results",
        ],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {"commit": commit, "working_tree_dirty": bool(status.strip())}


def _source_entry(path: Path, project_dir: Path) -> dict[str, object]:
    """Describe one method implementation file referenced by the release.

    Args:
        path: Method implementation file to fingerprint.
        project_dir: Alignment root used to create a portable relative path.

    Returns:
        Relative path, byte size, and SHA-256 checksum.

    Raises:
        FileNotFoundError: If the method file is unavailable.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Method file not found: {path}")
    return {
        "path": str(path.relative_to(project_dir)),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _release_entry(path: Path, release_dir: Path) -> dict[str, object]:
    """Describe one copied result artifact in the release manifest.

    Args:
        path: Copied artifact inside the temporary release directory.
        release_dir: Temporary release root used to calculate a relative path.

    Returns:
        Relative path, byte size, and SHA-256 checksum.
    """
    return {
        "path": str(path.relative_to(release_dir)),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _sha256(path: Path) -> str:
    """Compute a file SHA-256 checksum without loading it fully in memory.

    Args:
        path: File to hash.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
