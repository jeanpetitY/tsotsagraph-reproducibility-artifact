"""Evaluation of independent end-to-end food-linking annotations."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from alignment.context.agreement_evaluation import (
    NO_MATCH,
    SUPPORTED_RELATIONS,
    _agreement_metrics,
)


IDENTITY_COLUMNS = (
    "item_id",
    "task",
    "subject_iri",
    "subject_label",
    "subject_kind",
    "target_iri",
    "target_label",
)


def evaluate_end_to_end_annotations(
    candidate_union_file: Path,
    annotator_a_file: Path,
    annotator_b_file: Path,
    output_dir: Path,
    target_name: str,
    adjudication_file: Path | None = None,
    bootstrap_samples: int = 10_000,
    seed: int = 42,
) -> dict[str, object]:
    """Validate two blind reviews and evaluate agreement and retrieval.

    Args:
        candidate_union_file: Frozen method-aware candidate union JSONL.
        annotator_a_file: Completed pair-level review from annotator A.
        annotator_b_file: Completed pair-level review from annotator B.
        output_dir: Directory receiving reports and adjudication artifacts.
        target_name: Evaluated resource, either ``foodon`` or ``foodkg``.
        adjudication_file: Optional completed disagreement CSV. When supplied,
            final candidate-generation metrics are also computed.
        bootstrap_samples: Number of source-level bootstrap replicates used for
            95% confidence intervals.
        seed: Deterministic random seed for bootstrap resampling.

    Returns:
        Evaluation summary with agreement, output paths, and final metrics when
        adjudication is complete.

    Raises:
        ValueError: If annotations are incomplete, altered, duplicated, or use
            invalid relations or adjudications.
    """
    if target_name not in {"foodon", "foodkg"}:
        raise ValueError(f"Unsupported end-to-end target: {target_name}")
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be at least 1")
    union_rows = _read_jsonl(candidate_union_file)
    union = {
        (str(row["subject_iri"]), str(row["target_iri"])): row
        for row in union_rows
    }
    if len(union) != len(union_rows):
        raise ValueError(f"Duplicate source-target pair in {candidate_union_file}")
    source_iris = {key[0] for key in union}
    first = _load_annotation(annotator_a_file, union, source_iris, target_name)
    second = _load_annotation(annotator_b_file, union, source_iris, target_name)
    if set(first) != set(second) or set(first) != source_iris:
        raise ValueError("Annotator files do not cover the same frozen source set")

    records = [
        {
            "task": f"{target_name} foods end-to-end",
            "subject_iri": source,
            "subject_label": _source_label(union, source),
            "weight": 1.0,
            "first": first[source],
            "second": second[source],
        }
        for source in sorted(source_iris)
    ]
    metrics = _agreement_metrics(records)
    outcome_agreement = sum(
        row["first"]["outcome"] == row["second"]["outcome"] for row in records
    ) / len(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    disagreements_file = output_dir / "disagreements.csv"
    disagreement_count = _write_disagreements(disagreements_file, records)

    report: dict[str, object] = {
        "schema_version": 1,
        "target": target_name,
        "source_count": len(records),
        "candidate_pair_count": len(union),
        "agreement": {
            **metrics,
            "outcome_agreement": outcome_agreement,
            "confidence_intervals_95": _bootstrap_agreement_intervals(
                records,
                bootstrap_samples,
                seed,
            ),
        },
        "annotator_a_outcomes": _outcome_counts(first),
        "annotator_b_outcomes": _outcome_counts(second),
        "disagreement_count": disagreement_count,
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
        "provenance": {
            "candidate_union": _file_record(candidate_union_file),
            "annotator_a": _file_record(annotator_a_file),
            "annotator_b": _file_record(annotator_b_file),
        },
    }
    if adjudication_file is not None:
        final = _resolve_final_decisions(records, adjudication_file, target_name)
        report["final"] = _final_metrics(
            final,
            union,
            target_name,
            bootstrap_samples,
            seed,
        )
        report["provenance"]["adjudication"] = _file_record(adjudication_file)

    report_file = output_dir / "evaluation.json"
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "output_dir": str(output_dir),
        "source_count": len(records),
        "disagreement_count": disagreement_count,
        "adjudication_status": "complete" if adjudication_file else "pending",
        "artifacts": [str(report_file), str(disagreements_file)],
    }


def _load_annotation(
    path: Path,
    union: dict[tuple[str, str], dict[str, object]],
    source_iris: set[str],
    target_name: str,
) -> dict[str, dict[str, str]]:
    """Validate one annotation sheet and derive one decision per source.

    Args:
        path: Completed pair-level annotation CSV.
        union: Frozen candidate rows keyed by source and target.
        source_iris: Complete source population in the candidate union.
        target_name: Target resource controlling valid relation semantics.

    Returns:
        Source-level target, relation, and outcome decisions.
    """
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen_pairs = set()
    source_labels = {
        source: _source_label(union, source) for source in source_iris
    }
    expected_task = f"{'FoodOn' if target_name == 'foodon' else 'FoodKG'} foods end-to-end"
    for row in rows:
        source = row.get("subject_iri", "").strip()
        target = row.get("target_iri", "").strip()
        key = (source, target)
        if not source or not target or key in seen_pairs:
            raise ValueError(f"Duplicate or incomplete pair in {path}: {key}")
        seen_pairs.add(key)
        if source not in source_iris:
            raise ValueError(f"Unknown source in {path}: {source}")
        for column, value in {
            "task": expected_task,
            "subject_label": source_labels[source],
            "subject_kind": "food",
        }.items():
            if row.get(column, "").strip() != value:
                raise ValueError(f"Immutable {column} changed in {path}: {key}")
        frozen = union.get(key)
        if frozen is not None:
            expected = {
                "item_id": str(frozen["candidate_id"]),
                "subject_iri": source,
                "subject_label": str(frozen["subject_label"]),
                "subject_kind": "food",
                "target_iri": target,
                "target_label": str(frozen["target_label"]),
            }
            for column, value in expected.items():
                if row.get(column, "").strip() != value:
                    raise ValueError(f"Immutable {column} changed in {path}: {key}")
        status = row.get("annotator_status", "").strip().lower()
        relation = row.get("annotator_relation", "").strip()
        if status not in {"accepted", "rejected"}:
            raise ValueError(f"Incomplete annotation in {path}: {key}")
        if status == "rejected" and relation:
            raise ValueError(f"Rejected pair has a relation in {path}: {key}")
        if status == "accepted":
            _validate_relation(target_name, relation, path, key)
        grouped[source].append(row)

    missing_pairs = set(union) - seen_pairs
    if missing_pairs:
        raise ValueError(f"Annotation omits {len(missing_pairs)} frozen pairs: {path}")
    decisions = {}
    for source in sorted(source_iris):
        accepted = [
            row for row in grouped[source]
            if row["annotator_status"].strip().lower() == "accepted"
        ]
        if len(accepted) > 1:
            raise ValueError(f"Multiple accepted targets in {path}: {source}")
        if not accepted:
            decisions[source] = {
                "target": NO_MATCH,
                "relation": "",
                "outcome": "no_suitable_target",
            }
            continue
        row = accepted[0]
        target = row["target_iri"].strip()
        decisions[source] = {
            "target": target,
            "relation": row["annotator_relation"].strip(),
            "outcome": (
                "accepted_candidate"
                if (source, target) in union
                else "missing_candidate"
            ),
        }
    return decisions


def _validate_relation(
    target_name: str,
    relation: str,
    path: Path,
    key: tuple[str, str],
) -> None:
    """Validate an accepted relation against target-specific semantics."""
    allowed = {"rdf:type"} if target_name == "foodon" else {
        "skos:exactMatch",
        "skos:closeMatch",
        "skos:relatedMatch",
        "rdfs:seeAlso",
    }
    if relation not in allowed or relation not in SUPPORTED_RELATIONS:
        raise ValueError(f"Invalid relation '{relation}' in {path}: {key}")


def _write_disagreements(
    path: Path,
    records: list[dict[str, object]],
) -> int:
    """Write source-level disagreements and blank adjudication columns."""
    fields = (
        "task", "subject_iri", "subject_label", "annotator_a_outcome",
        "annotator_a_target", "annotator_a_relation", "annotator_b_outcome",
        "annotator_b_target", "annotator_b_relation", "adjudicated_target",
        "adjudicated_relation", "adjudication_note",
    )
    written = 0
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in records:
            first, second = row["first"], row["second"]
            if (
                first["target"] == second["target"]
                and first["relation"] == second["relation"]
            ):
                continue
            writer.writerow({
                "task": row["task"],
                "subject_iri": row["subject_iri"],
                "subject_label": row["subject_label"],
                "annotator_a_outcome": first["outcome"],
                "annotator_a_target": first["target"],
                "annotator_a_relation": first["relation"],
                "annotator_b_outcome": second["outcome"],
                "annotator_b_target": second["target"],
                "annotator_b_relation": second["relation"],
                "adjudicated_target": "",
                "adjudicated_relation": "",
                "adjudication_note": "",
            })
            written += 1
    return written


def _resolve_final_decisions(
    records: list[dict[str, object]],
    adjudication_file: Path,
    target_name: str,
) -> dict[str, dict[str, str]]:
    """Combine consensus decisions with completed expert adjudications.

    Args:
        records: Paired source-level annotator decisions.
        adjudication_file: Completed source-level adjudication CSV.
        target_name: Target resource controlling relation semantics.

    Returns:
        Final decision for every evaluated source.
    """
    with adjudication_file.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    adjudications = {}
    for row in rows:
        source = row.get("subject_iri", "").strip()
        if not source or source in adjudications:
            raise ValueError(f"Duplicate or incomplete adjudication: {source}")
        target = row.get("adjudicated_target", "").strip()
        relation = row.get("adjudicated_relation", "").strip()
        if not target:
            raise ValueError(f"Pending end-to-end adjudication: {source}")
        if target == NO_MATCH and relation:
            raise ValueError(f"No-match adjudication has a relation: {source}")
        if target != NO_MATCH:
            _validate_relation(
                target_name,
                relation,
                adjudication_file,
                (source, target),
            )
        adjudications[source] = {"target": target, "relation": relation}

    final = {}
    consumed = set()
    for row in records:
        source = str(row["subject_iri"])
        first, second = row["first"], row["second"]
        if first["target"] == second["target"] and first["relation"] == second["relation"]:
            final[source] = dict(first)
            continue
        if source not in adjudications:
            raise ValueError(f"Missing end-to-end adjudication: {source}")
        consumed.add(source)
        decision = adjudications[source]
        decision["outcome"] = "no_suitable_target" if decision["target"] == NO_MATCH else "accepted"
        final[source] = decision
    if set(adjudications) != consumed:
        raise ValueError("Adjudication contains sources without a disagreement")
    return final


def _final_metrics(
    final: dict[str, dict[str, str]],
    union: dict[tuple[str, str], dict[str, object]],
    target_name: str,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, object]:
    """Compute final linkage yield and generator-specific retrieval metrics.

    Args:
        final: Adjudicated source-level target and relation decisions.
        union: Frozen candidate union keyed by source-target identity.
        target_name: Resource controlling which relations count as primary
            alignment links.
        bootstrap_samples: Number of source-level bootstrap replicates.
        seed: Random seed used for confidence intervals.

    Returns:
        Link yield, relation distribution, candidate coverage, retrieval
        metrics, overlap diagnostics, and 95% confidence intervals.
    """
    accepted = {s: d for s, d in final.items() if d["target"] != NO_MATCH}
    matched = {
        source: decision
        for source, decision in accepted.items()
        if _is_primary_relation(target_name, decision["relation"])
    }
    associative = set(accepted) - set(matched)
    in_union = {s for s, d in matched.items() if (s, d["target"]) in union}
    missing = set(matched) - in_union
    methods = sorted({
        method for row in union.values() for method in row.get("retrieval", {})
    })
    method_reports = {}
    hit_sets = {}
    for method in methods:
        ranks = []
        for source, decision in matched.items():
            row = union.get((source, decision["target"]))
            retrieval = row.get("retrieval", {}) if row else {}
            details = retrieval.get(method)
            ranks.append(int(details["rank"]) if details else None)
        hit_sets[method] = {
            source for source, decision in matched.items()
            if method in union.get((source, decision["target"]), {}).get("retrieval", {})
        }
        method_reports[method] = {
            "recall_at_1": _rank_recall(ranks, 1),
            "recall_at_5": _rank_recall(ranks, 5),
            "recall_at_10": _rank_recall(ranks, 10),
            "mrr": sum(0 if rank is None else 1 / rank for rank in ranks) / len(ranks) if ranks else None,
            "retrieved_final_targets": sum(rank is not None for rank in ranks),
        }
    overlap = {}
    if set(methods) == {"lexical", "dense"}:
        lexical, dense = hit_sets["lexical"], hit_sets["dense"]
        overlap = {
            "both": len(lexical & dense),
            "lexical_only": len(lexical - dense),
            "dense_only": len(dense - lexical),
            "neither": len(set(matched) - lexical - dense),
        }
    report = {
        "source_count": len(final),
        "accepted_link_count": len(accepted),
        "primary_alignment_link_count": len(matched),
        "associative_link_count": len(associative),
        "accepted_link_yield": len(accepted) / len(final),
        "primary_alignment_yield": len(matched) / len(final),
        "relation_counts": dict(
            sorted(
                Counter(decision["relation"] for decision in accepted.values()).items()
            )
        ),
        "accepted_candidate_count": len(in_union),
        "missing_candidate_count": len(missing),
        "no_suitable_target_count": len(final) - len(accepted),
        "candidate_union_coverage": len(in_union) / len(matched) if matched else None,
        "candidate_pair_yield": len(in_union) / len(union) if union else None,
        "methods": method_reports,
        "method_overlap": overlap,
    }
    report["confidence_intervals_95"] = _bootstrap_final_intervals(
        final,
        union,
        target_name,
        bootstrap_samples,
        seed,
    )
    return report


def _is_primary_relation(target_name: str, relation: str) -> bool:
    """Return whether a relation counts as a primary alignment link.

    Args:
        target_name: Evaluated target resource.
        relation: Adjudicated RDF or SKOS relation.

    Returns:
        ``True`` for FoodOn classification or FoodKG exact/close mappings;
        associative FoodKG links are retained but excluded from primary yield.
    """
    if target_name == "foodon":
        return relation == "rdf:type"
    return relation in {"skos:exactMatch", "skos:closeMatch"}


def _bootstrap_agreement_intervals(
    records: list[dict[str, object]],
    samples: int,
    seed: int,
) -> dict[str, list[float] | None]:
    """Estimate source-level confidence intervals for agreement statistics.

    Args:
        records: Paired independent source-level decisions.
        samples: Number of bootstrap replicates.
        seed: Deterministic bootstrap seed.

    Returns:
        Percentile 95% intervals for observable and chance-corrected agreement.
    """
    rng = random.Random(seed)
    values: dict[str, list[float]] = defaultdict(list)
    for _ in range(samples):
        replicate = [records[rng.randrange(len(records))] for _ in records]
        metrics = _agreement_metrics(replicate)
        metrics["outcome_agreement"] = sum(
            row["first"]["outcome"] == row["second"]["outcome"]
            for row in replicate
        ) / len(replicate)
        for name, value in metrics.items():
            if value is not None and math.isfinite(value):
                values[name].append(float(value))
    return {
        name: _percentile_interval(values.get(name, []))
        for name in (
            "exact_target_agreement",
            "binary_match_agreement",
            "binary_cohen_kappa",
            "binary_gwet_ac1",
            "relation_agreement_on_same_target",
            "relation_cohen_kappa_on_same_target",
            "outcome_agreement",
        )
    }


def _bootstrap_final_intervals(
    final: dict[str, dict[str, str]],
    union: dict[tuple[str, str], dict[str, object]],
    target_name: str,
    samples: int,
    seed: int,
) -> dict[str, list[float] | None]:
    """Estimate source-level intervals for final linkage and retrieval metrics.

    Args:
        final: Adjudicated source decisions.
        union: Frozen method-aware candidate union.
        target_name: Resource controlling primary relation semantics.
        samples: Number of bootstrap replicates.
        seed: Deterministic bootstrap seed.

    Returns:
        Percentile 95% intervals for yield, candidate coverage, Recall@k, and
        reciprocal rank.
    """
    rng = random.Random(seed ^ 0xE2E)
    sources = sorted(final)
    methods = sorted(
        {method for row in union.values() for method in row.get("retrieval", {})}
    )
    values: dict[str, list[float]] = defaultdict(list)
    for _ in range(samples):
        sampled = [sources[rng.randrange(len(sources))] for _ in sources]
        primary = [
            source
            for source in sampled
            if final[source]["target"] != NO_MATCH
            and _is_primary_relation(target_name, final[source]["relation"])
        ]
        accepted = [
            source for source in sampled if final[source]["target"] != NO_MATCH
        ]
        values["accepted_link_yield"].append(len(accepted) / len(sampled))
        values["primary_alignment_yield"].append(len(primary) / len(sampled))
        if not primary:
            continue
        in_union = [
            source
            for source in primary
            if (source, final[source]["target"]) in union
        ]
        values["candidate_union_coverage"].append(len(in_union) / len(primary))
        for method in methods:
            ranks = [
                _method_rank(source, final[source]["target"], method, union)
                for source in primary
            ]
            for cutoff in (1, 5, 10):
                values[f"{method}_recall_at_{cutoff}"].append(
                    sum(rank is not None and rank <= cutoff for rank in ranks)
                    / len(ranks)
                )
            values[f"{method}_mrr"].append(
                sum(0.0 if rank is None else 1.0 / rank for rank in ranks)
                / len(ranks)
            )
    names = [
        "accepted_link_yield",
        "primary_alignment_yield",
        "candidate_union_coverage",
    ]
    for method in methods:
        names.extend(
            [
                f"{method}_recall_at_1",
                f"{method}_recall_at_5",
                f"{method}_recall_at_10",
                f"{method}_mrr",
            ]
        )
    return {name: _percentile_interval(values.get(name, [])) for name in names}


def _method_rank(
    source: str,
    target: str,
    method: str,
    union: dict[tuple[str, str], dict[str, object]],
) -> int | None:
    """Return one generator rank for an adjudicated source-target pair.

    Args:
        source: Source entity IRI.
        target: Adjudicated target entity IRI.
        method: Retrieval generator name.
        union: Frozen candidate union.

    Returns:
        One-based rank, or ``None`` when the method missed the target.
    """
    row = union.get((source, target))
    details = row.get("retrieval", {}).get(method) if row else None
    return int(details["rank"]) if details else None


def _percentile_interval(values: list[float]) -> list[float] | None:
    """Return a linearly interpolated two-sided 95% percentile interval.

    Args:
        values: Bootstrap estimates for one metric.

    Returns:
        Rounded lower and upper bounds, or ``None`` when no estimate exists.
    """
    if not values:
        return None
    ordered = sorted(values)

    def quantile(probability: float) -> float:
        position = (len(ordered) - 1) * probability
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return ordered[lower]
        fraction = position - lower
        return ordered[lower] * (1 - fraction) + ordered[upper] * fraction

    return [round(quantile(0.025), 6), round(quantile(0.975), 6)]


def _rank_recall(ranks: list[int | None], cutoff: int) -> float | None:
    """Calculate retrieval recall at one cutoff over accepted final targets."""
    if not ranks:
        return None
    return sum(rank is not None and rank <= cutoff for rank in ranks) / len(ranks)


def _source_label(
    union: dict[tuple[str, str], dict[str, object]],
    source: str,
) -> str:
    """Return the frozen source label for one source IRI."""
    return str(next(row["subject_label"] for key, row in union.items() if key[0] == source))


def _outcome_counts(decisions: dict[str, dict[str, str]]) -> dict[str, int]:
    """Count source decisions by derived end-to-end outcome."""
    return dict(sorted(Counter(row["outcome"] for row in decisions.values()).items()))


def _file_record(path: Path) -> dict[str, object]:
    """Create a checksummed provenance record for one input file."""
    return {"path": str(path), "sha256": _sha256(path)}


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read non-empty JSON objects from a JSON Lines file."""
    with path.open("r", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError(f"End-to-end candidate union is empty: {path}")
    return rows


def _sha256(path: Path) -> str:
    """Calculate a lowercase SHA-256 digest for one file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
