import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


REQUIRED_COLUMNS = {
    "subject_iri",
    "subject_label",
    "subject_kind",
    "target_iri",
    "target_label",
    "score",
    "status",
}
BLIND_COLUMNS = (
    "item_id",
    "task",
    "subject_iri",
    "subject_label",
    "subject_kind",
    "target_iri",
    "target_label",
    "annotator_status",
    "annotator_relation",
    "annotator_note",
)


def build_agreement_sample(
    config_file: Path,
    output_dir: Path,
    seed: int = 42,
) -> dict[str, object]:
    """Build a deterministic, blinded second-annotator sample.

    Args:
        config_file: JSON manifest listing reviewed files and source quotas.
        output_dir: Directory receiving blinded CSV files and provenance.
        seed: Stable seed used to hash and order source entities.

    Returns:
        Sampling summary with task counts, input hashes, and output hashes.
    """
    config = json.loads(config_file.read_text(encoding="utf-8"))
    tasks = config.get("tasks", [])
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Agreement config must contain a non-empty tasks list")
    output_dir.mkdir(parents=True, exist_ok=True)
    blind_dir = output_dir / "blind"
    challenge_dir = output_dir / "negative_challenge"
    blind_dir.mkdir(parents=True, exist_ok=True)
    challenge_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for task in tasks:
        summaries.append(
            _sample_task(task, config_file.parent, blind_dir, challenge_dir, seed)
        )
    manifest = {
        "schema_version": 1,
        "config_file": str(config_file),
        "config_sha256": _sha256(config_file),
        "seed": seed,
        "sampling_unit": "source entity with all candidate rows",
        "blinding": [
            "lexical score",
            "suggested relation",
            "original status",
            "original final relation",
            "original reviewer note",
            "automatic method predictions",
        ],
        "tasks": summaries,
        "total_sampled_sources": sum(item["sampled_sources"] for item in summaries),
        "total_sampled_rows": sum(item["sampled_rows"] for item in summaries),
        "total_challenge_sources": sum(
            item["negative_challenge_sources"] for item in summaries
        ),
    }
    manifest_file = output_dir / "manifest.json"
    manifest_file.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "output_dir": str(output_dir),
        "manifest_file": str(manifest_file),
        "task_count": len(summaries),
        "sampled_sources": manifest["total_sampled_sources"],
        "sampled_rows": manifest["total_sampled_rows"],
        "negative_challenge_sources": manifest["total_challenge_sources"],
    }


def _sample_task(
    task: dict[str, object],
    config_dir: Path,
    blind_dir: Path,
    challenge_dir: Path,
    seed: int,
) -> dict[str, object]:
    """Select and write one task's blinded representative and challenge sets.

    Args:
        task: Task configuration containing name, slug, gold file, and quota.
        config_dir: Base directory used to resolve the reviewed CSV path.
        blind_dir: Destination directory for the representative sample.
        challenge_dir: Destination directory for remaining negative sources.
        seed: Stable sampling seed.

    Returns:
        Per-task provenance and sampling statistics.
    """
    name = str(task["name"])
    slug = str(task["slug"])
    quota = int(task["quota"])
    gold_file = (config_dir / str(task["gold_file"])).resolve()
    with gold_file.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    missing = REQUIRED_COLUMNS - set(rows[0] if rows else ())
    if missing:
        raise ValueError(f"{gold_file} is missing columns: {sorted(missing)}")
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["subject_iri"]].append(row)
    if not 1 <= quota <= len(grouped):
        raise ValueError(f"Quota for {name} must be between 1 and {len(grouped)}")
    strata: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for subject_iri, subject_rows in grouped.items():
        strata[_stratum(subject_rows)].append(subject_iri)
    selected = _select_stratified(strata, quota, seed, slug)
    negative_subjects = {
        subject for subject, subject_rows in grouped.items()
        if not any(row["status"].strip().lower() == "accepted" for row in subject_rows)
    }
    challenge = negative_subjects - selected
    blind_file = blind_dir / f"{slug}.csv"
    challenge_file = challenge_dir / f"{slug}.csv"
    sampled_rows = _write_blind_rows(
        blind_file, name, grouped, selected, seed, slug
    )
    challenge_rows = _write_blind_rows(
        challenge_file, name, grouped, challenge, seed, slug + ":challenge"
    )
    selected_strata = Counter(_stratum(grouped[subject]) for subject in selected)
    return {
        "name": name,
        "slug": slug,
        "gold_file": str(gold_file),
        "gold_sha256": _sha256(gold_file),
        "available_sources": len(grouped),
        "available_rows": len(rows),
        "quota": quota,
        "sampled_sources": len(selected),
        "sampled_rows": sampled_rows,
        "sampled_strata": {
            "|".join(key): value for key, value in sorted(selected_strata.items())
        },
        "blind_file": str(blind_file),
        "blind_sha256": _sha256(blind_file),
        "negative_challenge_sources": len(challenge),
        "negative_challenge_rows": challenge_rows,
        "negative_challenge_file": str(challenge_file),
        "negative_challenge_sha256": _sha256(challenge_file),
    }


def _select_stratified(
    strata: dict[tuple[str, str, str], list[str]],
    quota: int,
    seed: int,
    task: str,
) -> set[str]:
    """Select equal-fraction samples while retaining every non-empty stratum.

    Args:
        strata: Source IRIs grouped by outcome, score, and candidate count.
        quota: Required number of source entities.
        seed: Stable sampling seed.
        task: Task identifier included in deterministic hashes.

    Returns:
        Selected source IRIs.
    """
    ordered = {
        key: sorted(values, key=lambda iri: _stable_key(seed, task, iri))
        for key, values in strata.items()
    }
    selected_by_stratum: dict[tuple[str, str, str], list[str]] = {
        key: [] for key in ordered
    }
    for key in sorted(ordered):
        if len(selected_by_stratum) >= quota and sum(map(len, selected_by_stratum.values())) >= quota:
            break
        selected_by_stratum[key].append(ordered[key][0])
    while sum(map(len, selected_by_stratum.values())) < quota:
        available = [
            key for key, values in ordered.items()
            if len(selected_by_stratum[key]) < len(values)
        ]
        key = min(
            available,
            key=lambda item: (
                len(selected_by_stratum[item]) / len(ordered[item]),
                item,
            ),
        )
        index = len(selected_by_stratum[key])
        selected_by_stratum[key].append(ordered[key][index])
    return {subject for values in selected_by_stratum.values() for subject in values}


def _stratum(rows: list[dict[str, str]]) -> tuple[str, str, str]:
    """Classify a source choice set for stratified sampling.

    Args:
        rows: All reviewed candidate rows for one source entity.

    Returns:
        Outcome, maximum-score band, and candidate-count band.
    """
    outcome = (
        "match"
        if any(row["status"].strip().lower() == "accepted" for row in rows)
        else "no-match"
    )
    maximum = max(float(row["score"]) for row in rows)
    if maximum >= 99.999:
        score_band = "100"
    elif maximum >= 95:
        score_band = "95-99.99"
    elif maximum >= 90:
        score_band = "90-94.99"
    else:
        score_band = "below-90"
    return outcome, score_band, "multiple" if len(rows) > 1 else "single"


def _write_blind_rows(
    output_file: Path,
    task: str,
    grouped: dict[str, list[dict[str, str]]],
    subjects: set[str],
    seed: int,
    salt: str,
) -> int:
    """Write source-grouped rows without original decisions or scores.

    Args:
        output_file: Destination CSV.
        task: Human-readable task name.
        grouped: Reviewed rows grouped by source IRI.
        subjects: Source IRIs to include.
        seed: Stable ordering seed.
        salt: Task-specific hash salt.

    Returns:
        Number of candidate rows written.
    """
    count = 0
    with output_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=BLIND_COLUMNS,
            lineterminator="\n",
        )
        writer.writeheader()
        for subject in sorted(subjects, key=lambda iri: _stable_key(seed, salt, iri)):
            for row in sorted(grouped[subject], key=lambda item: item["target_iri"]):
                writer.writerow(
                    {
                        "item_id": hashlib.sha256(
                            f"{subject}\0{row['target_iri']}".encode()
                        ).hexdigest()[:16],
                        "task": task,
                        "subject_iri": subject,
                        "subject_label": row["subject_label"],
                        "subject_kind": row["subject_kind"],
                        "target_iri": row["target_iri"],
                        "target_label": row["target_label"],
                        "annotator_status": "",
                        "annotator_relation": "",
                        "annotator_note": "",
                    }
                )
                count += 1
    return count


def _stable_key(seed: int, task: str, subject_iri: str) -> str:
    """Return a stable pseudorandom ordering key.

    Args:
        seed: Sampling seed.
        task: Task-specific salt.
        subject_iri: Source entity identifier.

    Returns:
        SHA-256 hexadecimal ordering key.
    """
    return hashlib.sha256(f"{seed}\0{task}\0{subject_iri}".encode()).hexdigest()


def _sha256(path: Path) -> str:
    """Calculate a file SHA-256 digest.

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
