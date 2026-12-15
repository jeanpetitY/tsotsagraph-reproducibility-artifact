"""Method-blind incremental audit of matcher output pairs."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from alignment.context.evaluation import load_gold
from alignment.kg.chebi import load_terms_snapshot
from alignment.kg.obo_context import load_context_snapshot


IMMUTABLE_REVIEW_FIELDS = (
    "item_id",
    "task",
    "subject_iri",
    "subject_label",
    "subject_kind",
    "target_iri",
    "target_label",
)
REVIEW_FIELDS = IMMUTABLE_REVIEW_FIELDS + (
    "annotator_status",
    "annotator_relation",
    "annotator_note",
)
FINAL_STATUSES = {"accepted", "rejected"}


def prepare_matcher_output_audit(
    source_file: Path,
    target_terms_file: Path,
    gold_file: Path,
    prediction_files: dict[str, Path],
    output_dir: Path,
    target_context_file: Path | None = None,
    depth: int = 1,
    seed: int = 42,
) -> dict[str, object]:
    """Create two blind review sheets for previously unjudged outputs.

    Role:
        Pool the top predictions of every compared system, reuse all existing
        pair-level gold decisions, and expose only genuinely novel pairs for
        independent annotation. System names, scores, ranks, and decisions are
        retained in the machine-readable pool but hidden from annotators.

    Args:
        source_file: Frozen JSONL records for the common source population.
        target_terms_file: Complete pinned target term snapshot.
        gold_file: Existing pair-level human review CSV.
        prediction_files: System names mapped to ranked prediction JSONL files.
        output_dir: Directory receiving the pool, context, reviews, and manifest.
        target_context_file: Optional structural context snapshot for targets.
        depth: Maximum output rank pooled from each system and source.
        seed: Deterministic seed used to randomize review-row order.

    Returns:
        Manifest describing reused judgments, novel pairs, and all checksums.

    Raises:
        ValueError: If inputs are empty, identities are unresolved, or one
            prediction source is outside the frozen evaluation population.
    """
    if depth < 1:
        raise ValueError("depth must be positive")
    if not prediction_files:
        raise ValueError("At least one prediction file is required")
    sources = {
        str(row["subject_iri"]): row for row in _read_jsonl(source_file)
    }
    if not sources:
        raise ValueError("The source population is empty")
    target_terms = {
        term.iri: term for term in load_terms_snapshot(target_terms_file)
    }
    gold = load_gold(gold_file)
    contexts = (
        load_context_snapshot(target_context_file)
        if target_context_file is not None
        else {}
    )
    pooled: dict[tuple[str, str], dict[str, object]] = {}
    known_pair_count = 0
    system_pair_counts: dict[str, int] = {}
    for system, path in sorted(prediction_files.items()):
        system_pairs = set()
        for row in _read_jsonl(path):
            source = str(row.get("subject_iri") or row.get("source_iri") or "")
            if source not in sources:
                raise ValueError(
                    f"Prediction source {source!r} from {system} is outside the sample"
                )
            rank = int(row.get("context_rank") or row.get("rank") or 0)
            if rank < 1 or rank > depth:
                continue
            target = str(row.get("target_iri") or "")
            if target not in target_terms:
                raise ValueError(
                    f"Prediction target {target!r} from {system} is absent from terms"
                )
            pair = (source, target)
            if pair in system_pairs:
                continue
            system_pairs.add(pair)
            if target in gold.get(source, {}):
                known_pair_count += 1
                continue
            pooled_row = pooled.setdefault(
                pair,
                {
                    "item_id": _item_id(source, target),
                    "task": "NCIT complete-vocabulary output audit",
                    "subject_iri": source,
                    "subject_label": str(sources[source]["subject_label"]),
                    "subject_kind": str(sources[source].get("subject_kind", "component")),
                    "target_iri": target,
                    "target_label": target_terms[target].label,
                    "target_aliases": list(target_terms[target].aliases),
                    "target_context": contexts.get(target, {}),
                    "systems": {},
                },
            )
            pooled_row["systems"][system] = {
                "rank": rank,
                "score": row.get("score"),
                "decision": row.get("context_decision") or row.get("decision"),
                "file": str(path),
            }
        system_pair_counts[system] = len(system_pairs)

    ordered_pool = sorted(
        pooled.values(),
        key=lambda row: (str(row["subject_iri"]), str(row["target_iri"])),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    pool_file = output_dir / "novel-output-pool.jsonl"
    context_file = output_dir / "novel-output-context.jsonl"
    _write_jsonl(ordered_pool, pool_file)
    _write_jsonl(
        [
            {
                "item_id": row["item_id"],
                "subject_iri": row["subject_iri"],
                "subject_label": row["subject_label"],
                "target_iri": row["target_iri"],
                "target_label": row["target_label"],
                "target_aliases": row["target_aliases"],
                "target_context": row["target_context"],
            }
            for row in ordered_pool
        ],
        context_file,
    )
    shuffled = list(ordered_pool)
    random.Random(seed).shuffle(shuffled)
    review_files = []
    for annotator in ("a", "b"):
        review_file = output_dir / f"novel-output-review-annotator-{annotator}.csv"
        _write_review(shuffled, review_file)
        review_files.append(review_file)
    manifest = {
        "schema_version": 1,
        "study": "method-blind incremental matcher-output audit",
        "depth": depth,
        "seed": seed,
        "source_count": len(sources),
        "system_count": len(prediction_files),
        "system_pair_counts": system_pair_counts,
        "known_system_pair_count": known_pair_count,
        "novel_pair_count": len(ordered_pool),
        "novel_source_count": len(
            {str(row["subject_iri"]) for row in ordered_pool}
        ),
        "inputs": {
            "source": _file_record(source_file),
            "target_terms": _file_record(target_terms_file),
            "gold": _file_record(gold_file),
            "target_context": (
                _file_record(target_context_file)
                if target_context_file is not None
                else None
            ),
            "predictions": {
                name: _file_record(path)
                for name, path in sorted(prediction_files.items())
            },
        },
        "artifacts": {
            "pool": _file_record(pool_file),
            "context": _file_record(context_file),
            "reviews": [_file_record(path) for path in review_files],
        },
    }
    manifest_file = output_dir / "manifest.json"
    manifest_file.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {**manifest, "manifest": str(manifest_file)}


def freeze_matcher_output_review(
    manifest_file: Path,
    review_file: Path,
    annotator: str,
    output_file: Path,
) -> dict[str, object]:
    """Validate and freeze one independently completed audit review.

    Args:
        manifest_file: Preparation manifest that identifies the immutable pool.
        review_file: Completed blind annotation CSV to validate and freeze.
        annotator: Stable annotator identifier recorded in the freeze report.
        output_file: JSON file receiving checksums and decision counts.

    Returns:
        Freeze report containing provenance, row counts, and decision counts.

    Raises:
        ValueError: If the review is incomplete or its immutable fields changed.
    """
    manifest, pool_file, pool_rows = _load_audit_inputs(manifest_file)
    rows = _validate_completed_review(review_file, pool_rows)
    counts = Counter(row["annotator_status"] for row in rows)
    report = {
        "schema_version": 1,
        "study": manifest.get("study"),
        "annotator": annotator,
        "pair_count": len(rows),
        "source_count": len({row["subject_iri"] for row in rows}),
        "decision_counts": dict(sorted(counts.items())),
        "manifest": _file_record(manifest_file),
        "pool": _file_record(pool_file),
        "review": _file_record(review_file),
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {**report, "freeze_record": str(output_file)}


def evaluate_matcher_output_audit(
    manifest_file: Path,
    annotator_a_file: Path,
    annotator_b_file: Path,
    output_dir: Path,
    bootstrap_samples: int = 10_000,
    seed: int = 42,
) -> dict[str, object]:
    """Evaluate two frozen pair-level matcher-output annotations.

    Args:
        manifest_file: Preparation manifest that identifies the immutable pool.
        annotator_a_file: Completed blind review from annotator A.
        annotator_b_file: Completed blind review from annotator B.
        output_dir: Directory receiving agreement and disagreement artifacts.
        bootstrap_samples: Number of source-cluster bootstrap replicates.
        seed: Deterministic random seed for bootstrap confidence intervals.

    Returns:
        Summary of agreement statistics and generated artifact paths.

    Raises:
        ValueError: If either review is incomplete, altered, or duplicated.
    """
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be at least 1")
    manifest, pool_file, pool_rows = _load_audit_inputs(manifest_file)
    first = _validate_completed_review(annotator_a_file, pool_rows)
    second = _validate_completed_review(annotator_b_file, pool_rows)
    first_by_id = {row["item_id"]: row for row in first}
    second_by_id = {row["item_id"]: row for row in second}
    records = [
        {
            "pair": pool_row,
            "first": first_by_id[item_id],
            "second": second_by_id[item_id],
        }
        for item_id, pool_row in sorted(pool_rows.items())
    ]
    metrics = _binary_agreement_metrics(records)
    metrics["confidence_intervals_95"] = _bootstrap_pair_agreement(
        records,
        bootstrap_samples,
        seed,
    )
    disagreements = [
        row
        for row in records
        if row["first"]["annotator_status"]
        != row["second"]["annotator_status"]
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    disagreements_file = output_dir / "disagreements.csv"
    _write_audit_disagreements(disagreements_file, disagreements)
    report = {
        "schema_version": 1,
        "study": manifest.get("study"),
        "unit": "source-target pair",
        "bootstrap_unit": "source resource",
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
        "pair_count": len(records),
        "source_count": len(
            {row["pair"]["subject_iri"] for row in records}
        ),
        "agreement": metrics,
        "disagreement_count": len(disagreements),
        "provenance": {
            "manifest": _file_record(manifest_file),
            "pool": _file_record(pool_file),
            "annotator_a": _file_record(annotator_a_file),
            "annotator_b": _file_record(annotator_b_file),
        },
        "disagreements": _file_record(disagreements_file),
    }
    report_file = output_dir / "agreement.json"
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "pair_count": len(records),
        "source_count": report["source_count"],
        "agreement": metrics,
        "disagreement_count": len(disagreements),
        "artifacts": [str(report_file), str(disagreements_file)],
    }


def build_matcher_audit_gold(
    manifest_file: Path,
    historical_gold_file: Path,
    annotator_a_file: Path,
    annotator_b_file: Path,
    adjudication_file: Path,
    output_file: Path,
) -> dict[str, object]:
    """Merge adjudicated novel pairs into the historical pair-level gold.

    Args:
        manifest_file: Preparation manifest identifying the immutable audit pool.
        historical_gold_file: Existing reviewed pair-level gold CSV.
        annotator_a_file: Frozen completed review from annotator A.
        annotator_b_file: Frozen completed review from annotator B.
        adjudication_file: Completed disagreement CSV produced by evaluation.
        output_file: Destination CSV for the extended pair-level gold.

    Returns:
        Summary containing decision counts, checksums, and output paths.

    Raises:
        ValueError: If adjudications are missing, altered, or inconsistent.
    """
    manifest, pool_file, pool_rows = _load_audit_inputs(manifest_file)
    first = _validate_completed_review(annotator_a_file, pool_rows)
    second = _validate_completed_review(annotator_b_file, pool_rows)
    first_by_id = {row["item_id"]: row for row in first}
    second_by_id = {row["item_id"]: row for row in second}
    disagreement_ids = {
        item_id
        for item_id in pool_rows
        if first_by_id[item_id]["annotator_status"]
        != second_by_id[item_id]["annotator_status"]
    }
    adjudications = _load_audit_adjudications(
        adjudication_file,
        pool_rows,
        disagreement_ids,
        first_by_id,
        second_by_id,
    )
    final_rows = []
    for item_id, pair in sorted(pool_rows.items()):
        first_row = first_by_id[item_id]
        second_row = second_by_id[item_id]
        if item_id in disagreement_ids:
            decision = adjudications[item_id]
            status = decision["adjudicated_status"]
            relation = decision["adjudicated_relation"]
            note = decision["adjudication_note"]
            decision_source = "expert adjudication"
        else:
            status = first_row["annotator_status"]
            relation = first_row["annotator_relation"]
            notes = [
                note
                for note in (
                    first_row["annotator_note"],
                    second_row["annotator_note"],
                )
                if note
            ]
            note = " | ".join(dict.fromkeys(notes))
            decision_source = "independent annotator consensus"
        final_rows.append(
            {
                "subject_iri": pair["subject_iri"],
                "subject_label": pair["subject_label"],
                "subject_kind": pair["subject_kind"],
                "target_iri": pair["target_iri"],
                "target_label": pair["target_label"],
                "score": "",
                "suggested_relation": "rdf:type",
                "status": status,
                "final_relation": relation,
                "match_method": "method-blind-complete-vocabulary-output-audit",
                "reviewer_note": f"{decision_source}: {note}".rstrip(": "),
            }
        )
    historical_fields, historical_rows = _read_csv_with_fields(historical_gold_file)
    expected_gold_fields = tuple(final_rows[0])
    if historical_fields != expected_gold_fields:
        raise ValueError("Historical gold columns do not match the extended-gold schema")
    historical_pairs = {
        (row["subject_iri"], row["target_iri"]) for row in historical_rows
    }
    overlap = sorted(
        (row["subject_iri"], row["target_iri"])
        for row in final_rows
        if (row["subject_iri"], row["target_iri"]) in historical_pairs
    )
    if overlap:
        raise ValueError(f"Audit pairs already occur in historical gold: {overlap}")
    combined = historical_rows + final_rows
    output_file.parent.mkdir(parents=True, exist_ok=True)
    _write_csv_rows(output_file, expected_gold_fields, combined)
    counts = Counter(row["status"] for row in final_rows)
    provenance = {
        "schema_version": 1,
        "study": manifest.get("study"),
        "historical_pair_count": len(historical_rows),
        "audited_pair_count": len(final_rows),
        "extended_pair_count": len(combined),
        "audit_decision_counts": dict(sorted(counts.items())),
        "consensus_pair_count": len(final_rows) - len(disagreement_ids),
        "adjudicated_pair_count": len(disagreement_ids),
        "inputs": {
            "manifest": _file_record(manifest_file),
            "pool": _file_record(pool_file),
            "historical_gold": _file_record(historical_gold_file),
            "annotator_a": _file_record(annotator_a_file),
            "annotator_b": _file_record(annotator_b_file),
            "adjudication": _file_record(adjudication_file),
        },
        "extended_gold": _file_record(output_file),
    }
    provenance_file = output_file.with_suffix(".manifest.json")
    provenance_file.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        **{key: provenance[key] for key in (
            "historical_pair_count",
            "audited_pair_count",
            "extended_pair_count",
            "audit_decision_counts",
            "consensus_pair_count",
            "adjudicated_pair_count",
        )},
        "artifacts": [str(output_file), str(provenance_file)],
    }


def rescore_matcher_output_audit(
    manifest_file: Path,
    extended_gold_file: Path,
    output_dir: Path,
    proposed_system: str = "proposed-context",
) -> dict[str, object]:
    """Re-evaluate every pooled system against the adjudicated extended gold.

    Args:
        manifest_file: Audit manifest containing all frozen prediction files.
        extended_gold_file: Historical and adjudicated pair-level gold CSV.
        output_dir: Directory receiving JSON, CSV, and Markdown results.
        proposed_system: System key used as the reference in paired tests.

    Returns:
        Summary containing system counts and result artifact paths.

    Raises:
        ValueError: If predictions are missing from the judged pair universe.
    """
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    predictions = manifest.get("inputs", {}).get("predictions", {})
    if proposed_system not in predictions:
        raise ValueError(f"Unknown proposed system: {proposed_system}")
    source_record = manifest.get("inputs", {}).get("source", {})
    source_file = _resolve_recorded_path(
        manifest_file,
        str(source_record.get("path", "")),
    )
    if source_record.get("sha256") != _sha256(source_file):
        raise ValueError("Source-population checksum differs from the audit manifest")
    sources = {
        str(row["subject_iri"]) for row in _read_jsonl(source_file)
    }
    gold_rows = _read_csv_with_fields(extended_gold_file)[1]
    decisions = {
        (row["subject_iri"], row["target_iri"]): row["status"].lower()
        for row in gold_rows
        if row["subject_iri"] in sources
    }
    accepted = defaultdict(set)
    for (source, target), status in decisions.items():
        if status == "accepted":
            accepted[source].add(target)
    positive_sources = set(accepted)
    system_predictions = {}
    result_rows = []
    for system, record in sorted(predictions.items()):
        path = _resolve_recorded_path(manifest_file, str(record.get("path", "")))
        if record.get("sha256") != _sha256(path):
            raise ValueError(f"Prediction checksum differs for {system}")
        ranked = _read_system_top_one(path, sources)
        unknown = sorted(
            (source, target)
            for source, target in ranked.items()
            if (source, target) not in decisions
        )
        if unknown:
            raise ValueError(
                f"System {system} has top-one outputs outside the extended gold: {unknown}"
            )
        system_predictions[system] = ranked
        result_rows.append(
            _system_metrics(system, ranked, sources, positive_sources, accepted)
        )
    reference = system_predictions[proposed_system]
    paired = [
        _paired_system_test(system, ranked, reference, accepted)
        for system, ranked in sorted(system_predictions.items())
        if system != proposed_system
    ]
    report = {
        "schema_version": 1,
        "study": manifest.get("study"),
        "evaluation_scope": "complete pinned NCIT vocabulary",
        "source_count": len(sources),
        "gold_positive_source_count": len(positive_sources),
        "proposed_system": proposed_system,
        "systems": result_rows,
        "paired_against_proposed_on_gold_positive_sources": paired,
        "provenance": {
            "manifest": _file_record(manifest_file),
            "extended_gold": _file_record(extended_gold_file),
            "predictions": {
                system: _file_record(
                    _resolve_recorded_path(manifest_file, str(record.get("path", "")))
                )
                for system, record in sorted(predictions.items())
            },
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_file = output_dir / "results.json"
    csv_file = output_dir / "results.csv"
    markdown_file = output_dir / "results.md"
    json_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_csv_rows(csv_file, tuple(result_rows[0]), result_rows)
    markdown_file.write_text(_audit_results_markdown(report), encoding="utf-8")
    return {
        "source_count": len(sources),
        "gold_positive_source_count": len(positive_sources),
        "system_count": len(result_rows),
        "artifacts": [str(json_file), str(csv_file), str(markdown_file)],
    }


def _write_review(rows: list[dict[str, object]], path: Path) -> None:
    """Write the established ten-column blind annotation structure.

    Args:
        rows: Pooled source-target pairs to expose without system provenance.
        path: Destination CSV for one independent annotator.
    """
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **{
                        field: row.get(field, "")
                        for field in IMMUTABLE_REVIEW_FIELDS
                    },
                    "annotator_status": "",
                    "annotator_relation": "",
                    "annotator_note": "",
                }
            )


def _load_audit_inputs(
    manifest_file: Path,
) -> tuple[dict[str, object], Path, dict[str, dict[str, str]]]:
    """Load and verify the immutable audit manifest and pair pool.

    Args:
        manifest_file: Preparation manifest produced by the audit command.

    Returns:
        Parsed manifest, resolved pool path, and pool rows keyed by item ID.

    Raises:
        ValueError: If provenance, counts, or pair identities are inconsistent.
    """
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    pool_record = manifest.get("artifacts", {}).get("pool", {})
    pool_file = _resolve_recorded_path(manifest_file, str(pool_record.get("path", "")))
    if not pool_file.is_file():
        raise ValueError(f"Audit pool does not exist: {pool_file}")
    if pool_record.get("sha256") != _sha256(pool_file):
        raise ValueError("Audit pool checksum differs from the preparation manifest")
    pool_list = _read_jsonl(pool_file)
    pool_rows = {
        str(row["item_id"]): {
            field: str(row.get(field, "")) for field in IMMUTABLE_REVIEW_FIELDS
        }
        for row in pool_list
    }
    if len(pool_rows) != len(pool_list):
        raise ValueError("Audit pool contains duplicate item identifiers")
    if len(pool_rows) != int(manifest.get("novel_pair_count", -1)):
        raise ValueError("Audit pool count differs from the preparation manifest")
    return manifest, pool_file, pool_rows


def _load_audit_adjudications(
    adjudication_file: Path,
    pool_rows: dict[str, dict[str, str]],
    disagreement_ids: set[str],
    first_by_id: dict[str, dict[str, str]],
    second_by_id: dict[str, dict[str, str]],
) -> dict[str, dict[str, str]]:
    """Validate completed expert decisions for every disputed audit pair.

    Args:
        adjudication_file: Edited copy of the generated disagreements CSV.
        pool_rows: Immutable audit pairs keyed by item identifier.
        disagreement_ids: Pair identifiers disputed by the two annotators.
        first_by_id: Frozen annotator-A rows keyed by item identifier.
        second_by_id: Frozen annotator-B rows keyed by item identifier.

    Returns:
        Completed adjudication rows keyed by item identifier.

    Raises:
        ValueError: If pair identities, prior decisions, or final fields differ.
    """
    fields, rows = _read_csv_with_fields(adjudication_file)
    required = IMMUTABLE_REVIEW_FIELDS + (
        "annotator_a_status",
        "annotator_a_relation",
        "annotator_a_note",
        "annotator_b_status",
        "annotator_b_relation",
        "annotator_b_note",
        "adjudicated_status",
        "adjudicated_relation",
        "adjudication_note",
    )
    if fields != required:
        raise ValueError("Unexpected adjudication columns")
    by_id = {row["item_id"]: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != disagreement_ids:
        raise ValueError("Adjudication pair set differs from the disagreements")
    for item_id, row in by_id.items():
        pair = pool_rows[item_id]
        if any(row[field] != pair[field] for field in IMMUTABLE_REVIEW_FIELDS):
            raise ValueError(f"Immutable adjudication fields changed for {item_id}")
        expected = (
            first_by_id[item_id]["annotator_status"],
            first_by_id[item_id]["annotator_relation"],
            first_by_id[item_id]["annotator_note"],
            second_by_id[item_id]["annotator_status"],
            second_by_id[item_id]["annotator_relation"],
            second_by_id[item_id]["annotator_note"],
        )
        observed = tuple(
            row[field]
            for field in (
                "annotator_a_status",
                "annotator_a_relation",
                "annotator_a_note",
                "annotator_b_status",
                "annotator_b_relation",
                "annotator_b_note",
            )
        )
        if observed != expected:
            raise ValueError(f"Frozen annotator decisions changed for {item_id}")
        status = row["adjudicated_status"].lower()
        relation = row["adjudicated_relation"]
        if status not in FINAL_STATUSES:
            raise ValueError(f"Pending adjudication for {item_id}")
        if status == "accepted" and relation != "rdf:type":
            raise ValueError(f"Accepted adjudication must use rdf:type for {item_id}")
        if status == "rejected" and relation:
            raise ValueError(f"Rejected adjudication must not use a relation for {item_id}")
        if not row["adjudication_note"]:
            raise ValueError(f"Missing adjudication note for {item_id}")
        row["adjudicated_status"] = status
    return by_id


def _validate_completed_review(
    review_file: Path,
    pool_rows: dict[str, dict[str, str]],
) -> list[dict[str, str]]:
    """Validate a completed blind review against the immutable pair pool.

    Args:
        review_file: Completed annotation CSV.
        pool_rows: Immutable pool rows keyed by stable item identifier.

    Returns:
        Normalized annotation rows in their submitted order.

    Raises:
        ValueError: If rows are missing, duplicated, altered, or incomplete.
    """
    with review_file.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != REVIEW_FIELDS:
            raise ValueError(f"Unexpected review columns in {review_file}")
        rows = [{key: (value or "").strip() for key, value in row.items()} for row in reader]
    by_id = {row["item_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate item identifier in {review_file}")
    if set(by_id) != set(pool_rows):
        missing = sorted(set(pool_rows) - set(by_id))
        extra = sorted(set(by_id) - set(pool_rows))
        raise ValueError(
            f"Review pair set differs from the pool; missing={missing}, extra={extra}"
        )
    for item_id, row in by_id.items():
        expected = pool_rows[item_id]
        if any(row[field] != expected[field] for field in IMMUTABLE_REVIEW_FIELDS):
            raise ValueError(f"Immutable review fields changed for {item_id}")
        status = row["annotator_status"].lower()
        relation = row["annotator_relation"]
        if status not in FINAL_STATUSES:
            raise ValueError(f"Pending or invalid status for {item_id}: {status!r}")
        if status == "accepted" and relation != "rdf:type":
            raise ValueError(f"Accepted pair must use rdf:type for {item_id}")
        if status == "rejected" and relation:
            raise ValueError(f"Rejected pair must not use a relation for {item_id}")
        row["annotator_status"] = status
    return rows


def _binary_agreement_metrics(
    records: list[dict[str, dict[str, str]]],
) -> dict[str, object]:
    """Compute pair-level binary agreement and Cohen's kappa.

    Args:
        records: Paired annotation records for the same immutable items.

    Returns:
        Counts, observed agreement, and chance-corrected agreement.
    """
    size = len(records)
    if not size:
        raise ValueError("Cannot evaluate an empty audit")
    first_accepted = sum(
        row["first"]["annotator_status"] == "accepted" for row in records
    )
    second_accepted = sum(
        row["second"]["annotator_status"] == "accepted" for row in records
    )
    agreements = sum(
        row["first"]["annotator_status"]
        == row["second"]["annotator_status"]
        for row in records
    )
    observed = agreements / size
    first_rate = first_accepted / size
    second_rate = second_accepted / size
    expected = first_rate * second_rate + (1 - first_rate) * (1 - second_rate)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    return {
        "observed_agreement": observed,
        "cohen_kappa": kappa,
        "annotator_a_accepted": first_accepted,
        "annotator_b_accepted": second_accepted,
        "agreed_pairs": agreements,
    }


def _bootstrap_pair_agreement(
    records: list[dict[str, dict[str, str]]],
    samples: int,
    seed: int,
) -> dict[str, list[float]]:
    """Estimate source-cluster bootstrap intervals for agreement metrics.

    Args:
        records: Paired annotation records to resample by source resource.
        samples: Number of bootstrap replicates.
        seed: Deterministic random seed.

    Returns:
        Percentile 95% intervals for observed agreement and Cohen's kappa.
    """
    grouped: dict[str, list[dict[str, dict[str, str]]]] = defaultdict(list)
    for row in records:
        grouped[row["pair"]["subject_iri"]].append(row)
    sources = sorted(grouped)
    rng = random.Random(seed)
    values = {"observed_agreement": [], "cohen_kappa": []}
    for _ in range(samples):
        replicate = [
            row
            for _source in range(len(sources))
            for row in grouped[rng.choice(sources)]
        ]
        metrics = _binary_agreement_metrics(replicate)
        for key in values:
            value = float(metrics[key])
            if math.isfinite(value):
                values[key].append(value)
    return {
        key: [_percentile(series, 0.025), _percentile(series, 0.975)]
        for key, series in values.items()
    }


def _percentile(values: list[float], probability: float) -> float:
    """Return a linearly interpolated percentile from numeric values.

    Args:
        values: Numeric observations.
        probability: Quantile probability between zero and one.

    Returns:
        Interpolated percentile value.
    """
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _write_audit_disagreements(
    path: Path,
    records: list[dict[str, dict[str, str]]],
) -> None:
    """Write disagreements with blank expert-adjudication columns.

    Args:
        path: CSV destination.
        records: Pair-level records on which annotator decisions differ.
    """
    fields = IMMUTABLE_REVIEW_FIELDS + (
        "annotator_a_status",
        "annotator_a_relation",
        "annotator_a_note",
        "annotator_b_status",
        "annotator_b_relation",
        "annotator_b_note",
        "adjudicated_status",
        "adjudicated_relation",
        "adjudication_note",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    **record["pair"],
                    "annotator_a_status": record["first"]["annotator_status"],
                    "annotator_a_relation": record["first"]["annotator_relation"],
                    "annotator_a_note": record["first"]["annotator_note"],
                    "annotator_b_status": record["second"]["annotator_status"],
                    "annotator_b_relation": record["second"]["annotator_relation"],
                    "annotator_b_note": record["second"]["annotator_note"],
                    "adjudicated_status": "",
                    "adjudicated_relation": "",
                    "adjudication_note": "",
                }
            )


def _resolve_recorded_path(manifest_file: Path, recorded_path: str) -> Path:
    """Resolve a manifest path from the current project or manifest directory.

    Args:
        manifest_file: Manifest containing the recorded path.
        recorded_path: Relative or absolute path stored in the manifest.

    Returns:
        Existing path when found, otherwise the manifest-relative candidate.
    """
    path = Path(recorded_path)
    if path.is_file():
        return path
    candidate = manifest_file.parent / path.name
    return candidate


def _read_csv_with_fields(path: Path) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    """Read a CSV while preserving and returning its declared schema.

    Args:
        path: CSV file to parse.

    Returns:
        Header tuple and normalized rows in file order.
    """
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = tuple(reader.fieldnames or ())
        rows = [
            {key: (value or "").strip() for key, value in row.items()}
            for row in reader
        ]
    return fields, rows


def _write_csv_rows(
    path: Path,
    fields: tuple[str, ...],
    rows: list[dict[str, object]],
) -> None:
    """Write dictionaries to a CSV using one explicit column order.

    Args:
        path: Destination CSV file.
        fields: Ordered output column names.
        rows: Dictionaries containing output values.
    """
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_system_top_one(
    path: Path,
    sources: set[str],
) -> dict[str, str]:
    """Load accepted top-one predictions from one heterogeneous result file.

    Args:
        path: JSONL prediction file from an established or proposed system.
        sources: Frozen source IRIs included in the evaluation.

    Returns:
        Accepted target IRI keyed by source IRI; omitted sources are abstentions.

    Raises:
        ValueError: If a system emits multiple accepted top-one rows per source.
    """
    predictions = {}
    for row in _read_jsonl(path):
        source = str(row.get("source_iri") or row.get("subject_iri") or "")
        if source not in sources:
            continue
        rank = int(row.get("context_rank") or row.get("rank") or 0)
        if rank != 1:
            continue
        decision = str(
            row.get("context_decision") or row.get("decision") or "accepted"
        ).lower()
        if decision not in {"accepted", "match"}:
            continue
        if source in predictions:
            raise ValueError(f"Multiple accepted top-one predictions for {source}")
        predictions[source] = str(row["target_iri"])
    return predictions


def _system_metrics(
    system: str,
    predictions: dict[str, str],
    sources: set[str],
    positive_sources: set[str],
    accepted: dict[str, set[str]],
) -> dict[str, object]:
    """Compute common top-one alignment metrics for one system.

    Args:
        system: Stable system identifier from the audit manifest.
        predictions: Accepted top-one target per source.
        sources: Complete frozen evaluation population.
        positive_sources: Sources having at least one accepted target in gold.
        accepted: Accepted target sets keyed by source IRI.

    Returns:
        Counts, precision, recall, F1, coverage, and top-one accuracy.
    """
    correct = sum(
        target in accepted.get(source, set())
        for source, target in predictions.items()
    )
    precision = correct / len(predictions) if predictions else 0.0
    recall = correct / len(positive_sources) if positive_sources else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "system": system,
        "prediction_count": len(predictions),
        "correct_prediction_count": correct,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "coverage": len(predictions) / len(sources) if sources else 0.0,
        "top1_accuracy": recall,
    }


def _paired_system_test(
    baseline_name: str,
    baseline: dict[str, str],
    proposed: dict[str, str],
    accepted: dict[str, set[str]],
) -> dict[str, object]:
    """Compare source-level correctness with an exact McNemar test.

    Args:
        baseline_name: Stable identifier of the comparison system.
        baseline: Baseline top-one predictions keyed by source.
        proposed: Proposed-method top-one predictions keyed by source.
        accepted: Accepted target sets for gold-positive sources.

    Returns:
        Paired correctness counts, effect size, and exact two-sided p-value.
    """
    baseline_correct = 0
    proposed_correct = 0
    corrections = 0
    regressions = 0
    for source, targets in accepted.items():
        baseline_ok = baseline.get(source) in targets
        proposed_ok = proposed.get(source) in targets
        baseline_correct += int(baseline_ok)
        proposed_correct += int(proposed_ok)
        corrections += int(proposed_ok and not baseline_ok)
        regressions += int(baseline_ok and not proposed_ok)
    count = len(accepted)
    return {
        "baseline": baseline_name,
        "n": count,
        "baseline_correct": baseline_correct,
        "proposed_correct": proposed_correct,
        "accuracy_delta": (
            (proposed_correct - baseline_correct) / count if count else 0.0
        ),
        "proposed_corrections": corrections,
        "proposed_regressions": regressions,
        "mcnemar_exact_two_sided_p": _exact_binomial_two_sided(
            corrections,
            regressions,
        ),
    }


def _exact_binomial_two_sided(left: int, right: int) -> float:
    """Return the exact two-sided McNemar p-value.

    Args:
        left: Discordant pairs correct only for the proposed method.
        right: Discordant pairs correct only for the baseline.

    Returns:
        Exact two-sided binomial probability under equal discordance rates.
    """
    discordant = left + right
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, index) * (0.5**discordant)
        for index in range(min(left, right) + 1)
    )
    return min(1.0, 2 * tail)


def _audit_results_markdown(report: dict[str, object]) -> str:
    """Render adjudicated complete-vocabulary results as Markdown.

    Args:
        report: Machine-readable rescoring report.

    Returns:
        Markdown table and paired-test summary.
    """
    lines = [
        "# Adjudicated Complete-Vocabulary Matcher Comparison",
        "",
        (
            f"Evaluation covers {report['source_count']} sources and "
            f"{report['gold_positive_source_count']} gold-positive sources."
        ),
        "",
        "| System | Predictions | Correct | Precision | Recall | F1 | Coverage |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["systems"]:
        lines.append(
            f"| {row['system']} | {row['prediction_count']} | "
            f"{row['correct_prediction_count']} | {row['precision']:.3f} | "
            f"{row['recall']:.3f} | {row['f1']:.3f} | {row['coverage']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"## Paired comparison against {report['proposed_system']}",
            "",
            "| Baseline | Baseline correct | Proposed correct | Delta | Corrected | Regressed | p |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["paired_against_proposed_on_gold_positive_sources"]:
        lines.append(
            f"| {row['baseline']} | {row['baseline_correct']} | "
            f"{row['proposed_correct']} | {row['accuracy_delta']:+.3f} | "
            f"{row['proposed_corrections']} | {row['proposed_regressions']} | "
            f"{row['mcnemar_exact_two_sided_p']:.6g} |"
        )
    return "\n".join(lines) + "\n"


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read non-empty JSON Lines records.

    Args:
        path: JSONL source file.

    Returns:
        Parsed objects in file order.
    """
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_jsonl(rows: list[dict[str, object]], path: Path) -> None:
    """Write deterministic JSON Lines records.

    Args:
        rows: Objects to serialize in their supplied order.
        path: JSONL destination file.
    """
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _item_id(source: str, target: str) -> str:
    """Return the stable pair identifier used by review sheets.

    Args:
        source: Source entity IRI.
        target: Target entity IRI.

    Returns:
        First 16 hexadecimal characters of the pair's SHA-256 digest.
    """
    return hashlib.sha256(f"{source}\0{target}".encode()).hexdigest()[:16]


def _sha256(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest of one file.

    Args:
        path: File whose bytes are hashed.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path) -> dict[str, object]:
    """Describe one immutable input or output file.

    Args:
        path: File to record in experiment provenance.

    Returns:
        Path, byte size, and SHA-256 checksum.
    """
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
