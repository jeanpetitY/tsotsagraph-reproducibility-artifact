import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

from alignment.context.agreement import _stratum


IMMUTABLE_COLUMNS = (
    "item_id",
    "task",
    "subject_iri",
    "subject_label",
    "subject_kind",
    "target_iri",
    "target_label",
)
FINAL_STATUSES = {"accepted", "rejected"}
SUPPORTED_RELATIONS = {
    "rdf:type",
    "skos:exactMatch",
    "skos:closeMatch",
    "skos:relatedMatch",
    "rdfs:seeAlso",
}
NO_MATCH = "__NO_MATCH__"
CONSENSUS_NOTE_PREFIX = "consensus post-parser correction"
ADJUDICATION_IDENTITY_COLUMNS = (
    "task",
    "subject_iri",
    "subject_label",
    "stratum",
    "first_target",
    "second_target",
    "first_relation",
    "second_relation",
    "disagreement_type",
)
ADJUDICATION_DECISION_COLUMNS = (
    "adjudicated_target",
    "adjudicated_relation",
    "adjudication_note",
)


def evaluate_agreement(
    config_file: Path,
    sample_dir: Path,
    annotations_dir: Path,
    output_dir: Path,
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> dict[str, object]:
    """Evaluate independent annotations against the first-review reference.

    Args:
        config_file: Agreement task manifest containing gold files and slugs.
        sample_dir: Immutable directory containing the blinded sample CSV files.
        annotations_dir: Directory containing completed second-annotator copies.
        output_dir: Directory receiving JSON, CSV, Markdown, and disagreements.
        bootstrap_samples: Number of stratified source-level bootstrap replicates.
        seed: Deterministic bootstrap seed.

    Returns:
        Summary containing output paths and evaluated source counts.

    Raises:
        ValueError: If inputs are incomplete, altered, or internally inconsistent.
    """
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be at least 1")
    if sample_dir.resolve() == annotations_dir.resolve():
        raise ValueError(
            "annotations_dir must be a separate copy of the immutable sample_dir"
        )
    config = json.loads(config_file.read_text(encoding="utf-8"))
    tasks = config.get("tasks", [])
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Agreement config must contain a non-empty tasks list")
    manifest_file = sample_dir.parent / "manifest.json"
    if not manifest_file.is_file():
        raise ValueError(f"Agreement sample manifest does not exist: {manifest_file}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("config_sha256") != _sha256(config_file):
        raise ValueError("Agreement config hash differs from the sample manifest")
    manifest_tasks = {
        str(item["slug"]): item for item in manifest.get("tasks", [])
    }

    records: list[dict[str, object]] = []
    provenance = []
    for task in tasks:
        task_records, task_provenance = _load_task_records(
            task,
            config_file.parent,
            sample_dir,
            annotations_dir,
            manifest_tasks.get(str(task["slug"])),
        )
        records.extend(task_records)
        provenance.append(task_provenance)

    reports = []
    for task_name in [str(task["name"]) for task in tasks]:
        task_records = [row for row in records if row["task"] == task_name]
        report = _report_group(
            task_records,
            bootstrap_samples,
            seed,
            scope=task_name,
        )
        reports.append(report)
    overall = _report_group(
        records,
        bootstrap_samples,
        seed,
        scope="Overall (post-stratified)",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    disagreements_file = output_dir / "disagreements.csv"
    _write_disagreements(disagreements_file, records)
    result = {
        "schema_version": 2,
        "config_file": str(config_file),
        "config_sha256": _sha256(config_file),
        "sample_dir": str(sample_dir),
        "sample_manifest": str(manifest_file),
        "sample_manifest_sha256": _sha256(manifest_file),
        "annotations_dir": str(annotations_dir),
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
        "weighting": "inverse stratum sampling fraction within each task",
        "tasks": reports,
        "overall": overall,
        "provenance": provenance,
        "excluded_consensus_sources": sum(
            int(item["excluded_consensus_sources"]) for item in provenance
        ),
        "disagreements_file": str(disagreements_file),
        "disagreements_sha256": _sha256(disagreements_file),
    }
    json_file = output_dir / "agreement.json"
    csv_file = output_dir / "results.csv"
    markdown_file = output_dir / "results.md"
    json_file.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_results_csv(csv_file, reports, overall)
    _write_results_markdown(markdown_file, reports, overall)
    return {
        "output_dir": str(output_dir),
        "evaluated_sources": len(records),
        "excluded_consensus_sources": sum(
            int(item["excluded_consensus_sources"]) for item in provenance
        ),
        "task_count": len(reports),
        "disagreement_count": sum(
            first["target"] != second["target"]
            for first, second in (
                (row["first"], row["second"]) for row in records
            )
        ),
        "artifacts": [
            str(json_file),
            str(csv_file),
            str(markdown_file),
            str(disagreements_file),
        ],
    }


def build_adjudicated_gold(
    config_file: Path,
    adjudication_file: Path,
    output_dir: Path,
    approval_file: Path | None = None,
) -> dict[str, object]:
    """Build final task gold files from first reviews and adjudications.

    Args:
        config_file: Agreement task manifest identifying the first-review files.
        adjudication_file: Completed disagreement CSV with final targets and relations.
        output_dir: Directory receiving task gold CSV files and their manifest.
        approval_file: Optional expert approval record bound to the adjudication hash.

    Returns:
        Summary containing row counts, changed sources, and output artifacts.

    Raises:
        ValueError: If an adjudication is incomplete, duplicated, or inconsistent
            with its configured first-review candidate set.
    """
    config = json.loads(config_file.read_text(encoding="utf-8"))
    tasks = config.get("tasks", [])
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Agreement config must contain a non-empty tasks list")
    adjudication_rows = _read_csv(adjudication_file)
    adjudications: dict[tuple[str, str], dict[str, str]] = {}
    for row in adjudication_rows:
        key = (row.get("task", ""), row.get("subject_iri", ""))
        if not all(key) or key in adjudications:
            raise ValueError(f"Duplicate or incomplete adjudication key: {key}")
        target = row.get("adjudicated_target", "").strip()
        relation = row.get("adjudicated_relation", "").strip()
        if not target:
            raise ValueError(f"Missing adjudicated target for {key}")
        if target == NO_MATCH and relation:
            raise ValueError(f"No-match adjudication must not have a relation: {key}")
        if target != NO_MATCH and relation not in SUPPORTED_RELATIONS:
            raise ValueError(f"Invalid adjudicated relation '{relation}' for {key}")
        adjudications[key] = row

    output_dir.mkdir(parents=True, exist_ok=True)
    configured_names = {str(task["name"]) for task in tasks}
    unknown_tasks = sorted({key[0] for key in adjudications} - configured_names)
    if unknown_tasks:
        raise ValueError(f"Adjudications reference unknown tasks: {unknown_tasks}")

    task_manifests = []
    consumed: set[tuple[str, str]] = set()
    for task in tasks:
        name = str(task["name"])
        source_file = (config_file.parent / str(task["gold_file"])).resolve()
        rows = _read_csv(source_file)
        grouped = _group_by_source(rows)
        changed_sources = 0
        adjudicated_sources = 0
        for subject_iri, subject_rows in grouped.items():
            key = (name, subject_iri)
            decision = adjudications.get(key)
            if decision is None:
                continue
            consumed.add(key)
            adjudicated_sources += 1
            target = decision["adjudicated_target"].strip()
            relation = decision["adjudicated_relation"].strip()
            original = [
                (row["target_iri"], row.get("final_relation", "").strip())
                for row in subject_rows
                if row.get("status", "").strip().casefold() == "accepted"
            ]
            final = [] if target == NO_MATCH else [(target, relation)]
            if original != final:
                changed_sources += 1
            target_found = target == NO_MATCH
            for row in subject_rows:
                accepted = target != NO_MATCH and row["target_iri"] == target
                row["status"] = "accepted" if accepted else "rejected"
                row["final_relation"] = relation if accepted else ""
                target_found = target_found or accepted
            if not target_found:
                raise ValueError(
                    f"{adjudication_file}: target {target} is absent from {name} "
                    f"candidates for {subject_iri}"
                )

        output_file = output_dir / source_file.parent.name / source_file.name
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=rows[0].keys(), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        statuses = Counter(row.get("status", "").strip().casefold() for row in rows)
        task_manifests.append(
            {
                "name": name,
                "source_review_file": str(source_file),
                "source_review_sha256": _sha256(source_file),
                "gold_file": str(output_file),
                "gold_sha256": _sha256(output_file),
                "rows": len(rows),
                "adjudicated_sources": adjudicated_sources,
                "changed_sources": changed_sources,
                "accepted_rows": statuses["accepted"],
                "rejected_rows": statuses["rejected"],
                "pending_rows": len(rows) - statuses["accepted"] - statuses["rejected"],
            }
        )

    unused = sorted(set(adjudications) - consumed)
    if unused:
        raise ValueError(f"Adjudicated subjects absent from configured reviews: {unused}")
    totals = {
        key: sum(int(task[key]) for task in task_manifests)
        for key in (
            "rows",
            "adjudicated_sources",
            "changed_sources",
            "accepted_rows",
            "rejected_rows",
            "pending_rows",
        )
    }
    approval = None
    if approval_file is not None:
        approval = json.loads(approval_file.read_text(encoding="utf-8"))
        expected_hash = str(approval.get("adjudication_sha256", ""))
        observed_hash = _sha256(adjudication_file)
        if expected_hash != observed_hash:
            raise ValueError(
                f"Approval hash {expected_hash!r} does not match adjudication "
                f"hash {observed_hash!r}"
            )

    manifest = {
        "schema_version": 1,
        "description": (
            "Adjudicated alignment gold standard built from expert review and an "
            "independent second-annotator sample."
        ),
        "adjudication_status": (
            "expert-approved" if approval is not None else "pending expert sign-off"
        ),
        "config_file": str(config_file),
        "config_sha256": _sha256(config_file),
        "adjudication_file": str(adjudication_file),
        "adjudication_sha256": _sha256(adjudication_file),
        "approval_file": str(approval_file) if approval_file is not None else None,
        "approval_sha256": _sha256(approval_file) if approval_file is not None else None,
        "approval": approval,
        "tasks": task_manifests,
        "totals": totals,
    }
    manifest_file = output_dir / "manifest.json"
    manifest_file.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "output_dir": str(output_dir),
        **totals,
        "manifest": str(manifest_file),
        "manifest_sha256": _sha256(manifest_file),
    }


def carry_forward_adjudications(
    disagreements_file: Path,
    previous_adjudication_file: Path,
    output_file: Path,
    manifest_file: Path,
) -> dict[str, object]:
    """Transfer prior decisions only across strictly identical disagreements.

    Args:
        disagreements_file: Newly generated disagreement CSV to complete.
        previous_adjudication_file: Earlier completed adjudication CSV.
        output_file: Destination for the migrated adjudication sheet.
        manifest_file: Destination for the checksummed migration report.

    Returns:
        Counts and checksums for matched, carried, and pending decisions.

    Raises:
        ValueError: If either file contains duplicate disagreement identities or
            a carried decision violates the supported relation policy.
    """
    current_rows = _read_csv(disagreements_file)
    previous_rows = _read_csv(previous_adjudication_file)
    previous_by_identity = _index_adjudications(
        previous_rows,
        previous_adjudication_file,
    )
    current_identities: set[tuple[str, ...]] = set()
    matched = 0
    carried = 0
    for row in current_rows:
        identity = _adjudication_identity(row)
        if identity in current_identities:
            raise ValueError(
                f"Duplicate disagreement identity in {disagreements_file}: {identity}"
            )
        current_identities.add(identity)
        previous = previous_by_identity.get(identity)
        if previous is None:
            continue
        matched += 1
        target = previous.get("adjudicated_target", "").strip()
        relation = previous.get("adjudicated_relation", "").strip()
        if not target:
            continue
        if target == NO_MATCH and relation:
            raise ValueError(
                f"No-match adjudication must not have a relation: {identity}"
            )
        if target != NO_MATCH and relation not in SUPPORTED_RELATIONS:
            raise ValueError(
                f"Invalid carried relation '{relation}' for {identity}"
            )
        for column in ADJUDICATION_DECISION_COLUMNS:
            row[column] = previous.get(column, "")
        carried += 1

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=current_rows[0].keys(),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(current_rows)

    manifest = {
        "schema_version": 1,
        "method": "strict disagreement-identity carry-forward",
        "identity_columns": list(ADJUDICATION_IDENTITY_COLUMNS),
        "disagreements_file": str(disagreements_file),
        "disagreements_sha256": _sha256(disagreements_file),
        "previous_adjudication_file": str(previous_adjudication_file),
        "previous_adjudication_sha256": _sha256(previous_adjudication_file),
        "output_file": str(output_file),
        "output_sha256": _sha256(output_file),
        "current_disagreements": len(current_rows),
        "strict_identity_matches": matched,
        "carried_decisions": carried,
        "pending_decisions": len(current_rows) - carried,
    }
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _index_adjudications(
    rows: list[dict[str, str]],
    source_file: Path,
) -> dict[tuple[str, ...], dict[str, str]]:
    """Index adjudication rows by their complete immutable identity.

    Args:
        rows: Previous adjudication rows.
        source_file: Source path used in duplicate diagnostics.

    Returns:
        Rows keyed by all disagreement-defining columns.

    Raises:
        ValueError: If a disagreement identity occurs more than once.
    """
    indexed = {}
    for row in rows:
        identity = _adjudication_identity(row)
        if identity in indexed:
            raise ValueError(
                f"Duplicate disagreement identity in {source_file}: {identity}"
            )
        indexed[identity] = row
    return indexed


def _adjudication_identity(row: dict[str, str]) -> tuple[str, ...]:
    """Return the immutable identity of one disagreement row.

    Args:
        row: Disagreement or adjudication CSV row.

    Returns:
        Ordered values that must match before a decision can be reused.
    """
    return tuple(
        row.get(column, "").strip() for column in ADJUDICATION_IDENTITY_COLUMNS
    )


def _load_task_records(
    task: dict[str, object],
    config_dir: Path,
    sample_dir: Path,
    annotations_dir: Path,
    manifest_task: dict[str, object] | None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Load and validate one task's gold, blind, and completed annotations.

    Args:
        task: Task configuration with name, slug, and gold-file path.
        config_dir: Directory used to resolve the configured gold file.
        sample_dir: Directory containing immutable blind CSV files.
        annotations_dir: Directory containing completed annotation CSV files.
        manifest_task: Sampling-manifest entry containing the immutable hash.

    Returns:
        Source-level agreement records and input provenance.
    """
    name = str(task["name"])
    slug = str(task["slug"])
    gold_file = (config_dir / str(task["gold_file"])).resolve()
    sample_file = sample_dir / f"{slug}.csv"
    annotation_file = annotations_dir / f"{slug}.csv"
    for path in (gold_file, sample_file, annotation_file):
        if not path.is_file():
            raise ValueError(f"Required agreement input does not exist: {path}")
    if manifest_task is None:
        raise ValueError(f"Sample manifest has no entry for task: {slug}")
    expected_sample_hash = str(manifest_task.get("blind_sha256", ""))
    if _sha256(sample_file) != expected_sample_hash:
        raise ValueError(f"Immutable sample hash mismatch: {sample_file}")

    gold_rows = _read_csv(gold_file)
    sample_rows = _read_csv(sample_file)
    annotation_rows = _read_csv(annotation_file)
    _validate_completed_copy(sample_file, sample_rows, annotation_file, annotation_rows)

    gold_grouped = _group_by_source(gold_rows)
    sample_grouped = _group_by_source(sample_rows)
    annotation_grouped = _group_by_source(annotation_rows)
    available_strata = Counter(_stratum(rows) for rows in gold_grouped.values())
    provisional_records = []
    excluded_consensus = []
    for subject_iri in sample_grouped:
        if subject_iri not in gold_grouped:
            raise ValueError(f"{sample_file}: source is absent from gold: {subject_iri}")
        stratum = _stratum(gold_grouped[subject_iri])
        second = _second_decision(
            annotation_grouped[subject_iri], annotation_file
        )
        if _is_consensus_annotation(annotation_grouped[subject_iri], annotation_file):
            excluded_consensus.append(subject_iri)
            continue
        provisional_records.append(
            {
                "task": name,
                "slug": slug,
                "subject_iri": subject_iri,
                "subject_label": sample_grouped[subject_iri][0]["subject_label"],
                "stratum": "|".join(stratum),
                "weight": 0.0,
                "first": _first_decision(gold_grouped[subject_iri], gold_file),
                "second": second,
            }
        )
    sampled_strata = Counter(
        tuple(str(row["stratum"]).split("|")) for row in provisional_records
    )
    for row in provisional_records:
        stratum = tuple(str(row["stratum"]).split("|"))
        row["weight"] = available_strata[stratum] / sampled_strata[stratum]
    records = provisional_records
    return records, {
        "task": name,
        "gold_file": str(gold_file),
        "gold_sha256": _sha256(gold_file),
        "sample_file": str(sample_file),
        "sample_sha256": _sha256(sample_file),
        "annotations_file": str(annotation_file),
        "annotations_sha256": _sha256(annotation_file),
        "sampled_sources": len(records),
        "excluded_consensus_sources": len(excluded_consensus),
        "excluded_consensus_subjects": excluded_consensus,
        "population_sources": len(gold_grouped),
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Read a non-empty UTF-8 CSV file.

    Args:
        path: CSV file to read.

    Returns:
        Rows represented as string dictionaries.
    """
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Agreement input is empty: {path}")
    return rows


def _group_by_source(
    rows: list[dict[str, str]],
) -> dict[str, list[dict[str, str]]]:
    """Group candidate rows by source IRI while preserving file order.

    Args:
        rows: Candidate or annotation rows.

    Returns:
        Rows grouped by source entity identifier.
    """
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["subject_iri"]].append(row)
    return dict(grouped)


def _validate_completed_copy(
    sample_file: Path,
    sample_rows: list[dict[str, str]],
    annotation_file: Path,
    annotation_rows: list[dict[str, str]],
) -> None:
    """Ensure the annotator changed only the three annotation columns.

    Args:
        sample_file: Immutable blinded sample path.
        sample_rows: Original blinded rows.
        annotation_file: Completed second-annotator path.
        annotation_rows: Completed rows to validate.

    Returns:
        None. Invalid files raise ``ValueError``.
    """
    sample_by_id = {row["item_id"]: row for row in sample_rows}
    annotation_by_id = {row.get("item_id", ""): row for row in annotation_rows}
    if len(sample_by_id) != len(sample_rows):
        raise ValueError(f"Duplicate item_id in immutable sample: {sample_file}")
    if len(annotation_by_id) != len(annotation_rows):
        raise ValueError(f"Duplicate item_id in annotations: {annotation_file}")
    if set(sample_by_id) != set(annotation_by_id):
        raise ValueError(
            f"{annotation_file}: item_id set differs from immutable sample {sample_file}"
        )
    for item_id, expected in sample_by_id.items():
        observed = annotation_by_id[item_id]
        for column in IMMUTABLE_COLUMNS:
            if observed.get(column, "") != expected.get(column, ""):
                raise ValueError(
                    f"{annotation_file}: immutable column '{column}' changed "
                    f"for item {item_id}"
                )


def _first_decision(
    rows: list[dict[str, str]],
    gold_file: Path,
) -> dict[str, str]:
    """Extract one source-level decision from the first-review gold file.

    Args:
        rows: Every gold candidate row for one source.
        gold_file: Gold path used in validation messages.

    Returns:
        Target IRI or no-match marker and the accepted relation.
    """
    accepted = [row for row in rows if row["status"].strip().lower() == "accepted"]
    if len(accepted) > 1:
        raise ValueError(
            f"{gold_file}: source {rows[0]['subject_iri']} has multiple accepted targets"
        )
    if not accepted:
        return {"target": NO_MATCH, "relation": ""}
    row = accepted[0]
    relation = row.get("final_relation", "").strip()
    if relation not in SUPPORTED_RELATIONS:
        raise ValueError(
            f"{gold_file}: invalid accepted relation '{relation}' for "
            f"{row['subject_iri']}"
        )
    return {"target": row["target_iri"], "relation": relation}


def _second_decision(
    rows: list[dict[str, str]],
    annotation_file: Path,
) -> dict[str, str]:
    """Validate and extract one completed second-annotator decision.

    Args:
        rows: Every annotated candidate row for one source.
        annotation_file: Annotation path used in validation messages.

    Returns:
        Target IRI or no-match marker and the accepted relation.
    """
    subject = rows[0]["subject_iri"]
    for row in rows:
        status = row.get("annotator_status", "").strip().lower()
        if status not in FINAL_STATUSES:
            raise ValueError(
                f"{annotation_file}: {subject} has incomplete or invalid status "
                f"'{row.get('annotator_status', '')}'"
            )
        relation = row.get("annotator_relation", "").strip()
        if status == "accepted" and relation not in SUPPORTED_RELATIONS:
            raise ValueError(
                f"{annotation_file}: accepted item {row['item_id']} requires a "
                "supported annotator_relation"
            )
        if status == "rejected" and relation:
            raise ValueError(
                f"{annotation_file}: rejected item {row['item_id']} must not "
                "contain annotator_relation"
            )
    accepted = [
        row for row in rows
        if row["annotator_status"].strip().lower() == "accepted"
    ]
    if len(accepted) > 1:
        raise ValueError(
            f"{annotation_file}: source {subject} has multiple accepted targets"
        )
    if not accepted:
        return {"target": NO_MATCH, "relation": ""}
    return {
        "target": accepted[0]["target_iri"],
        "relation": accepted[0]["annotator_relation"].strip(),
    }


def _is_consensus_annotation(
    rows: list[dict[str, str]],
    annotation_file: Path,
) -> bool:
    """Identify a source-level consensus correction that is not independent.

    Args:
        rows: Every completed annotation row for one source entity.
        annotation_file: Annotation path used in validation messages.

    Returns:
        ``True`` when every row is marked as a post-parser consensus decision.

    Raises:
        ValueError: If only part of a source candidate group carries the marker.
    """
    marked = [
        row.get("annotator_note", "").strip().casefold().startswith(
            CONSENSUS_NOTE_PREFIX
        )
        for row in rows
    ]
    if any(marked) and not all(marked):
        raise ValueError(
            f"{annotation_file}: consensus marker must cover every candidate for "
            f"source {rows[0]['subject_iri']}"
        )
    return all(marked)


def _report_group(
    records: list[dict[str, object]],
    bootstrap_samples: int,
    seed: int,
    scope: str,
) -> dict[str, object]:
    """Compute weighted agreement metrics and stratified confidence intervals.

    Args:
        records: Source-level paired decisions with post-stratification weights.
        bootstrap_samples: Number of bootstrap replicates.
        seed: Deterministic random seed.
        scope: Task or overall label included in the report.

    Returns:
        Metrics, confidence intervals, and descriptive counts.
    """
    metrics = _agreement_metrics(records)
    intervals = _bootstrap_intervals(records, bootstrap_samples, seed, scope)
    return {
        "scope": scope,
        "sampled_sources": len(records),
        "represented_population_sources": round(
            sum(float(row["weight"]) for row in records), 6
        ),
        "first_match_sources": sum(
            row["first"]["target"] != NO_MATCH for row in records
        ),
        "second_match_sources": sum(
            row["second"]["target"] != NO_MATCH for row in records
        ),
        "target_disagreements": sum(
            row["first"]["target"] != row["second"]["target"] for row in records
        ),
        "metrics": metrics,
        "confidence_intervals_95": intervals,
    }


def _agreement_metrics(
    records: list[dict[str, object]],
) -> dict[str, float | None]:
    """Calculate weighted target, binary, and relation agreement statistics.

    Args:
        records: Paired source decisions and non-negative weights.

    Returns:
        Agreement rates, Cohen's kappa, and Gwet's AC1.
    """
    total = sum(float(row["weight"]) for row in records)
    if total <= 0:
        raise ValueError("Agreement metrics require positive total weight")
    target_agreement = _weighted_rate(
        records,
        lambda row: row["first"]["target"] == row["second"]["target"],
    )
    binary_agreement = _weighted_rate(
        records,
        lambda row: (row["first"]["target"] != NO_MATCH)
        == (row["second"]["target"] != NO_MATCH),
    )
    first_match = sum(
        float(row["weight"])
        for row in records
        if row["first"]["target"] != NO_MATCH
    ) / total
    second_match = sum(
        float(row["weight"])
        for row in records
        if row["second"]["target"] != NO_MATCH
    ) / total
    binary_chance = first_match * second_match + (1 - first_match) * (1 - second_match)
    binary_kappa = _chance_corrected(binary_agreement, binary_chance)
    mean_match = (first_match + second_match) / 2
    ac1_chance = 2 * mean_match * (1 - mean_match)
    binary_ac1 = _chance_corrected(binary_agreement, ac1_chance)

    same_target_matches = [
        row for row in records
        if row["first"]["target"] == row["second"]["target"] != NO_MATCH
    ]
    relation_agreement = None
    relation_kappa = None
    if same_target_matches:
        relation_agreement = _weighted_rate(
            same_target_matches,
            lambda row: row["first"]["relation"] == row["second"]["relation"],
        )
        relation_kappa = _categorical_kappa(
            same_target_matches,
            first_key="first",
            second_key="second",
            value_key="relation",
        )
    return {
        "exact_target_agreement": target_agreement,
        "binary_match_agreement": binary_agreement,
        "binary_cohen_kappa": binary_kappa,
        "binary_gwet_ac1": binary_ac1,
        "relation_agreement_on_same_target": relation_agreement,
        "relation_cohen_kappa_on_same_target": relation_kappa,
        "first_match_prevalence": first_match,
        "second_match_prevalence": second_match,
    }


def _weighted_rate(
    records: list[dict[str, object]],
    predicate: Callable[[dict[str, object]], bool],
) -> float:
    """Calculate a weighted Boolean rate.

    Args:
        records: Records containing numeric ``weight`` values.
        predicate: Callable returning whether each record satisfies the event.

    Returns:
        Weighted event proportion.
    """
    total = sum(float(row["weight"]) for row in records)
    matched = sum(float(row["weight"]) for row in records if predicate(row))
    return matched / total


def _chance_corrected(observed: float, expected: float) -> float | None:
    """Calculate a chance-corrected agreement coefficient.

    Args:
        observed: Observed agreement probability.
        expected: Expected chance agreement probability.

    Returns:
        Corrected coefficient, or ``None`` when the denominator is zero.
    """
    denominator = 1 - expected
    if math.isclose(denominator, 0.0, abs_tol=1e-12):
        return None
    return (observed - expected) / denominator


def _categorical_kappa(
    records: list[dict[str, object]],
    first_key: str,
    second_key: str,
    value_key: str,
) -> float | None:
    """Calculate weighted Cohen's kappa for nominal categories.

    Args:
        records: Paired decisions with numeric weights.
        first_key: Mapping key for first-annotator decisions.
        second_key: Mapping key for second-annotator decisions.
        value_key: Category key inside each annotator decision.

    Returns:
        Cohen's kappa, or ``None`` when chance agreement is one.
    """
    total = sum(float(row["weight"]) for row in records)
    first = Counter()
    second = Counter()
    for row in records:
        weight = float(row["weight"])
        first[str(row[first_key][value_key])] += weight
        second[str(row[second_key][value_key])] += weight
    categories = set(first) | set(second)
    expected = sum((first[item] / total) * (second[item] / total) for item in categories)
    observed = _weighted_rate(
        records,
        lambda row: row[first_key][value_key] == row[second_key][value_key],
    )
    return _chance_corrected(observed, expected)


def _bootstrap_intervals(
    records: list[dict[str, object]],
    samples: int,
    seed: int,
    scope: str,
) -> dict[str, list[float] | None]:
    """Estimate stratified source-level percentile confidence intervals.

    Args:
        records: Source-level records grouped by task and sampling stratum.
        samples: Number of bootstrap replicates.
        seed: Base deterministic seed.
        scope: Scope label used to derive an independent random stream.

    Returns:
        Two-sided 95 percent intervals for primary agreement metrics.
    """
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in records:
        grouped[(str(row["task"]), str(row["stratum"]))].append(row)
    stable_seed = int(hashlib.sha256(scope.encode()).hexdigest()[:16], 16)
    rng = random.Random(seed ^ stable_seed)
    values: dict[str, list[float]] = defaultdict(list)
    metric_names = (
        "exact_target_agreement",
        "binary_match_agreement",
        "binary_cohen_kappa",
        "binary_gwet_ac1",
        "relation_agreement_on_same_target",
        "relation_cohen_kappa_on_same_target",
    )
    for _ in range(samples):
        replicate = []
        for group in grouped.values():
            replicate.extend(rng.choice(group) for _ in range(len(group)))
        metrics = _agreement_metrics(replicate)
        for name in metric_names:
            value = metrics[name]
            if value is not None and math.isfinite(value):
                values[name].append(value)
    return {
        name: _percentile_interval(values.get(name, [])) for name in metric_names
    }


def _percentile_interval(values: list[float]) -> list[float] | None:
    """Return a linearly interpolated 2.5--97.5 percentile interval.

    Args:
        values: Bootstrap metric values.

    Returns:
        Lower and upper interval limits, or ``None`` for no valid values.
    """
    if not values:
        return None
    ordered = sorted(values)
    return [_quantile(ordered, 0.025), _quantile(ordered, 0.975)]


def _quantile(ordered: list[float], probability: float) -> float:
    """Calculate a linearly interpolated quantile from sorted values.

    Args:
        ordered: Non-empty ascending values.
        probability: Quantile probability between zero and one.

    Returns:
        Interpolated quantile value.
    """
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _write_disagreements(
    output_file: Path,
    records: list[dict[str, object]],
) -> None:
    """Write target or relation disagreements for expert adjudication.

    Args:
        output_file: Destination CSV path.
        records: Source-level paired decisions.

    Returns:
        None. The destination file is replaced by this run.
    """
    fieldnames = (
        "task",
        "subject_iri",
        "subject_label",
        "stratum",
        "first_target",
        "second_target",
        "first_relation",
        "second_relation",
        "disagreement_type",
        "adjudicated_target",
        "adjudicated_relation",
        "adjudication_note",
    )
    with output_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in records:
            first = row["first"]
            second = row["second"]
            target_differs = first["target"] != second["target"]
            relation_differs = (
                not target_differs
                and first["target"] != NO_MATCH
                and first["relation"] != second["relation"]
            )
            if not target_differs and not relation_differs:
                continue
            writer.writerow(
                {
                    "task": row["task"],
                    "subject_iri": row["subject_iri"],
                    "subject_label": row["subject_label"],
                    "stratum": row["stratum"],
                    "first_target": first["target"],
                    "second_target": second["target"],
                    "first_relation": first["relation"],
                    "second_relation": second["relation"],
                    "disagreement_type": "target" if target_differs else "relation",
                    "adjudicated_target": "",
                    "adjudicated_relation": "",
                    "adjudication_note": "",
                }
            )


def _write_results_csv(
    output_file: Path,
    reports: list[dict[str, object]],
    overall: dict[str, object],
) -> None:
    """Write compact paper-oriented agreement results as CSV.

    Args:
        output_file: Destination CSV path.
        reports: Per-task agreement reports.
        overall: Post-stratified overall report.

    Returns:
        None. The destination is replaced by this run.
    """
    fieldnames = (
        "scope",
        "sampled_sources",
        "population_sources",
        "exact_target_agreement",
        "binary_match_agreement",
        "binary_cohen_kappa",
        "binary_gwet_ac1",
        "relation_agreement",
        "relation_cohen_kappa",
    )
    with output_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for report in [*reports, overall]:
            metrics = report["metrics"]
            writer.writerow(
                {
                    "scope": report["scope"],
                    "sampled_sources": report["sampled_sources"],
                    "population_sources": report["represented_population_sources"],
                    "exact_target_agreement": _format_metric(metrics["exact_target_agreement"]),
                    "binary_match_agreement": _format_metric(metrics["binary_match_agreement"]),
                    "binary_cohen_kappa": _format_metric(metrics["binary_cohen_kappa"]),
                    "binary_gwet_ac1": _format_metric(metrics["binary_gwet_ac1"]),
                    "relation_agreement": _format_metric(metrics["relation_agreement_on_same_target"]),
                    "relation_cohen_kappa": _format_metric(metrics["relation_cohen_kappa_on_same_target"]),
                }
            )


def _write_results_markdown(
    output_file: Path,
    reports: list[dict[str, object]],
    overall: dict[str, object],
) -> None:
    """Write a readable Markdown table with confidence intervals.

    Args:
        output_file: Destination Markdown path.
        reports: Per-task agreement reports.
        overall: Post-stratified overall report.

    Returns:
        None. The destination is replaced by this run.
    """
    lines = [
        "# Independent Annotation Agreement",
        "",
        "Metrics are post-stratified by task, reviewed outcome, lexical-score band, and candidate count. Parentheses show stratified source-level bootstrap 95% confidence intervals.",
        "",
        "| Scope | N | Exact target | Match/no-match | Cohen's kappa | Gwet's AC1 | Relation agreement |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for report in [*reports, overall]:
        metrics = report["metrics"]
        intervals = report["confidence_intervals_95"]
        lines.append(
            "| {scope} | {n} | {target} | {binary} | {kappa} | {ac1} | {relation} |".format(
                scope=report["scope"],
                n=report["sampled_sources"],
                target=_format_with_interval(
                    metrics["exact_target_agreement"],
                    intervals["exact_target_agreement"],
                ),
                binary=_format_with_interval(
                    metrics["binary_match_agreement"],
                    intervals["binary_match_agreement"],
                ),
                kappa=_format_with_interval(
                    metrics["binary_cohen_kappa"],
                    intervals["binary_cohen_kappa"],
                ),
                ac1=_format_with_interval(
                    metrics["binary_gwet_ac1"],
                    intervals["binary_gwet_ac1"],
                ),
                relation=_format_with_interval(
                    metrics["relation_agreement_on_same_target"],
                    intervals["relation_agreement_on_same_target"],
                ),
            )
        )
    lines.extend(
        [
            "",
            "Cohen's kappa may be undefined when both annotators use only one category. Exact-target agreement is the primary alignment-decision measure; relation agreement is calculated only where both annotators selected the same non-empty target.",
            "",
        ]
    )
    output_file.write_text("\n".join(lines), encoding="utf-8")


def _format_metric(value: float | None) -> str:
    """Format an optional metric for tabular output.

    Args:
        value: Numeric metric or undefined value.

    Returns:
        Four-decimal value or ``NA``.
    """
    return "NA" if value is None else f"{value:.4f}"


def _format_with_interval(
    value: float | None,
    interval: list[float] | None,
) -> str:
    """Format a metric and optional confidence interval.

    Args:
        value: Point estimate.
        interval: Lower and upper 95 percent limits.

    Returns:
        Markdown-safe metric representation.
    """
    if value is None:
        return "NA"
    if interval is None:
        return f"{value:.4f}"
    return f"{value:.4f} ({interval[0]:.4f}-{interval[1]:.4f})"


def _sha256(path: Path) -> str:
    """Calculate a file SHA-256 digest.

    Args:
        path: File to hash.

    Returns:
        Lowercase hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
