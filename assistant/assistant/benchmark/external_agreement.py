"""Blind independent validation of external-QA answerability labels."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path


STATUSES = ("answerable", "partially_answerable", "unsupported", "ambiguous")
BLIND_FIELDS = (
    "question_id",
    "question_text",
    "language",
    "annotator_status",
    "annotator_note",
)


def prepare_external_agreement_sample(
    annotations_file: Path,
    output_dir: Path,
    release: dict[str, object],
    questions_file: Path | None = None,
    seed: int = 42,
    unsupported_count: int = 50,
    ambiguous_count: int = 25,
) -> dict[str, object]:
    """Create a deterministic, gold-hidden answerability audit sample.

    Args:
        annotations_file: Frozen external-QA gold annotation CSV.
        output_dir: Directory receiving the blind form, guide, and manifest.
        release: Immutable graph-release metadata recorded in the manifest.
        questions_file: Optional JSONL split whose question IDs delimit the audit.
        seed: Seed used to sample negative and ambiguous questions.
        unsupported_count: Maximum number of unsupported questions to sample.
        ambiguous_count: Maximum number of ambiguous questions to sample.

    Returns:
        Manifest describing the selected strata and output checksums.
    """
    rows = _read_csv(annotations_file)
    selected_ids = _read_question_ids(questions_file) if questions_file else None
    if selected_ids is not None:
        rows = [row for row in rows if row["question_id"] in selected_ids]
        missing = selected_ids - {row["question_id"] for row in rows}
        if missing:
            raise ValueError(f"Question IDs missing from reference: {sorted(missing)[:5]}")
    by_status = {status: [] for status in STATUSES}
    for row in rows:
        status = row.get("status", "")
        if status not in by_status:
            raise ValueError(f"Unknown external-QA status: {status!r}")
        by_status[status].append(row)

    rng = random.Random(seed)
    selected = list(by_status["answerable"])
    selected.extend(by_status["partially_answerable"])
    selected.extend(_sample(by_status["ambiguous"], ambiguous_count, rng))
    selected.extend(_sample(by_status["unsupported"], unsupported_count, rng))
    selected.sort(key=lambda row: row["question_id"])

    output_dir.mkdir(parents=True, exist_ok=True)
    blind_file = output_dir / "external-qa-answerability-blind.csv"
    with blind_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=BLIND_FIELDS)
        writer.writeheader()
        for row in selected:
            writer.writerow(
                {
                    "question_id": row["question_id"],
                    "question_text": row["question_text"],
                    "language": row.get("language", "en"),
                    "annotator_status": "",
                    "annotator_note": "",
                }
            )

    guide_file = output_dir / "ANNOTATION_GUIDELINES.md"
    guide_file.write_text(_annotation_guide(), encoding="utf-8")
    selected_counts = Counter(row["status"] for row in selected)
    manifest = {
        "protocol": "external-qa-independent-answerability-audit-v1",
        "seed": seed,
        "release": release,
        "source_annotations": {
            "sha256": _sha256(annotations_file),
            "row_count": len(rows),
        },
        "question_split": (
            {"sha256": _sha256(questions_file), "row_count": len(selected_ids)}
            if questions_file and selected_ids is not None
            else None
        ),
        "selection": {
            "all_positive_labels_included": True,
            "requested_unsupported_count": unsupported_count,
            "requested_ambiguous_count": ambiguous_count,
            "sample_count": len(selected),
            "hidden_status_counts": dict(sorted(selected_counts.items())),
        },
        "outputs": {
            "blind_form": {"file": blind_file.name, "sha256": _sha256(blind_file)},
            "guidelines": {"file": guide_file.name, "sha256": _sha256(guide_file)},
        },
    }
    manifest_file = output_dir / "manifest.json"
    manifest_file.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def evaluate_external_agreement(
    reference_file: Path,
    annotations_file: Path,
    output_file: Path,
    population_file: Path | None = None,
    bootstrap_samples: int = 10_000,
    seed: int = 42,
) -> dict[str, object]:
    """Compare completed blind answerability labels with the frozen reference.

    Args:
        reference_file: Frozen external-QA gold annotation CSV.
        annotations_file: Completed blind form from the independent annotator.
        output_file: JSON report destination.
        population_file: Optional JSONL test split used for post-stratification.
        bootstrap_samples: Number of resamples used for confidence intervals.
        seed: Deterministic bootstrap seed.

    Returns:
        Multiclass and supported-versus-other agreement measurements.
    """
    reference = {row["question_id"]: row for row in _read_csv(reference_file)}
    annotations = _read_csv(annotations_file)
    pairs: list[tuple[str, str]] = []
    pending = []
    unknown = []
    for row in annotations:
        question_id = row["question_id"]
        if question_id not in reference:
            unknown.append(question_id)
            continue
        status = row.get("annotator_status", "").strip()
        if not status:
            pending.append(question_id)
            continue
        if status not in STATUSES:
            raise ValueError(f"Invalid annotator status {status!r} for {question_id}")
        pairs.append((reference[question_id]["status"], status))
    if unknown:
        raise ValueError(f"Unknown question IDs: {unknown[:5]}")
    if pending:
        raise ValueError(f"Pending annotations: {len(pending)}")
    if not pairs:
        raise ValueError("No completed annotations found")

    multiclass = _agreement(pairs, STATUSES, bootstrap_samples, seed)
    binary_pairs = [
        (_support_label(first), _support_label(second)) for first, second in pairs
    ]
    binary = _agreement(
        binary_pairs, ("supported", "other"), bootstrap_samples, seed + 1
    )
    poststratified = None
    population = None
    if population_file is not None:
        population_ids = _read_question_ids(population_file)
        missing = population_ids - set(reference)
        if missing:
            raise ValueError(
                f"Population question IDs missing from reference: {sorted(missing)[:5]}"
            )
        population_statuses = [reference[question_id]["status"] for question_id in population_ids]
        population_counts = Counter(population_statuses)
        poststratified = {
            "multiclass_exact": _poststratified_agreement(
                pairs, population_counts, STATUSES, bootstrap_samples, seed + 2
            ),
            "supported_vs_other": _poststratified_agreement(
                binary_pairs,
                Counter(_support_label(status) for status in population_statuses),
                ("supported", "other"),
                bootstrap_samples,
                seed + 3,
            ),
        }
        population = {
            "file": str(population_file),
            "sha256": _sha256(population_file),
            "count": len(population_ids),
            "status_counts": dict(sorted(population_counts.items())),
        }
    report = {
        "protocol": "external-qa-independent-answerability-audit-v1",
        "evaluated_count": len(pairs),
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed,
        "sampling_note": (
            "Sample agreement uses the deliberately stratified audit set; "
            "post-stratified agreement restores the frozen test-set status distribution."
        ),
        "multiclass": multiclass,
        "supported_vs_other": binary,
        "poststratified": poststratified,
        "confusion": _confusion(pairs),
        "files": {
            "reference_sha256": _sha256(reference_file),
            "annotations_sha256": _sha256(annotations_file),
            "population": population,
        },
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def _sample(
    rows: list[dict[str, str]], count: int, rng: random.Random
) -> list[dict[str, str]]:
    """Sample at most ``count`` rows without mutating the source list."""
    if count < 0:
        raise ValueError("Sample counts must be non-negative")
    return rng.sample(rows, min(count, len(rows)))


def _agreement(
    pairs: list[tuple[str, str]],
    labels: tuple[str, ...],
    bootstrap_samples: int,
    seed: int,
) -> dict[str, object]:
    """Compute chance-corrected agreement and source-stratified diagnostics."""
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    observed, kappa, ac1 = _agreement_values(pairs, labels)
    rng = random.Random(seed)
    boot = [[], [], []]
    for _ in range(bootstrap_samples):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        values = _agreement_values(sample, labels)
        for bucket, value in zip(boot, values, strict=True):
            if value is not None:
                bucket.append(value)
    by_status = {}
    for label in labels:
        stratum = [pair for pair in pairs if pair[0] == label]
        by_status[label] = {
            "count": len(stratum),
            "agreement_count": sum(first == second for first, second in stratum),
            "observed_agreement": (
                sum(first == second for first, second in stratum) / len(stratum)
                if stratum
                else None
            ),
        }
    return {
        "observed_agreement": observed,
        "observed_agreement_ci95": _percentile_interval(boot[0]),
        "cohen_kappa": kappa,
        "cohen_kappa_ci95": _percentile_interval(boot[1]),
        "gwet_ac1": ac1,
        "gwet_ac1_ci95": _percentile_interval(boot[2]),
        "agreement_count": sum(first == second for first, second in pairs),
        "count": len(pairs),
        "by_reference_status": by_status,
    }


def _agreement_values(
    pairs: list[tuple[str, str]], labels: tuple[str, ...]
) -> tuple[float, float | None, float | None]:
    """Return observed agreement, Cohen's kappa, and Gwet's AC1."""
    total = len(pairs)
    observed = sum(first == second for first, second in pairs) / total
    first_counts = Counter(first for first, _ in pairs)
    second_counts = Counter(second for _, second in pairs)
    expected = sum(
        (first_counts[label] / total) * (second_counts[label] / total)
        for label in labels
    )
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    pooled = {
        label: (first_counts[label] + second_counts[label]) / (2 * total)
        for label in labels
    }
    chance_ac1 = (
        sum(probability * (1 - probability) for probability in pooled.values())
        / (len(labels) - 1)
        if len(labels) > 1
        else 0.0
    )
    ac1 = (observed - chance_ac1) / (1 - chance_ac1) if chance_ac1 < 1 else 1.0
    return (
        observed,
        kappa if math.isfinite(kappa) else None,
        ac1 if math.isfinite(ac1) else None,
    )


def _poststratified_agreement(
    pairs: list[tuple[str, str]],
    population_counts: Counter[str],
    labels: tuple[str, ...],
    bootstrap_samples: int,
    seed: int,
) -> dict[str, object]:
    """Estimate exact agreement under the frozen population label distribution."""
    strata = {label: [pair for pair in pairs if pair[0] == label] for label in labels}
    missing = [label for label, count in population_counts.items() if count and not strata[label]]
    if missing:
        raise ValueError(f"Audit sample has no rows for population strata: {missing}")
    total = sum(population_counts.values())

    def weighted_accuracy(sampled: dict[str, list[tuple[str, str]]]) -> float:
        return sum(
            (population_counts[label] / total)
            * (sum(first == second for first, second in sampled[label]) / len(sampled[label]))
            for label in labels
            if population_counts[label]
        )

    value = weighted_accuracy(strata)
    rng = random.Random(seed)
    bootstrap = []
    for _ in range(bootstrap_samples):
        sampled = {
            label: [strata[label][rng.randrange(len(strata[label]))] for _ in strata[label]]
            if strata[label]
            else []
            for label in labels
        }
        bootstrap.append(weighted_accuracy(sampled))
    return {
        "observed_agreement": value,
        "observed_agreement_ci95": _percentile_interval(bootstrap),
        "population_count": total,
        "population_status_counts": dict(sorted(population_counts.items())),
    }


def _percentile_interval(values: list[float]) -> list[float] | None:
    """Return a deterministic percentile interval for non-empty values."""
    if not values:
        return None
    ordered = sorted(values)
    lower = ordered[max(0, math.floor(0.025 * (len(ordered) - 1)))]
    upper = ordered[min(len(ordered) - 1, math.ceil(0.975 * (len(ordered) - 1)))]
    return [lower, upper]


def _support_label(status: str) -> str:
    """Collapse detailed labels into supported versus other."""
    return "supported" if status in {"answerable", "partially_answerable"} else "other"


def _confusion(pairs: list[tuple[str, str]]) -> dict[str, int]:
    """Count reference-to-annotator status combinations."""
    counts = Counter(f"{first}->{second}" for first, second in pairs)
    return dict(sorted(counts.items()))


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Read one UTF-8 CSV file into dictionaries."""
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _read_question_ids(path: Path) -> set[str]:
    """Read benchmark question IDs from a JSONL split file."""
    identifiers = set()
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                identifiers.add(str(row["id"]))
    return identifiers


def _sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _annotation_guide() -> str:
    """Return concise instructions for the independent annotator."""
    return """# Independent External-QA Answerability Audit

Judge each question only against the frozen TSOTSAGraph v2.1.0 release. Do not
inspect model predictions or the existing gold annotation.

Use the archived v2.1.0 graph from <[persistent record withheld during review]>. Load
the Turtle file into an RDF store such as Apache Jena Fuseki, search the food
labels appearing in each question, and inspect only explicit graph assertions.

Use exactly one status:

- `answerable`: the graph explicitly contains every fact needed for a complete answer;
- `partially_answerable`: the graph contains a useful but incomplete answer;
- `unsupported`: the required entity or fact is absent, or the requested relation is outside the graph;
- `ambiguous`: multiple graph interpretations remain plausible and the question cannot be resolved uniquely.

Enter the status in `annotator_status`. Add a short factual note only when the
decision may be unclear. Do not infer ingredients, geography, health effects, or
nutrient values from world knowledge. A food label alone does not establish the
requested fact. Leave no row blank.
"""
