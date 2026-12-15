import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, OWL, PROV, RDF, RDFS, SKOS, XSD

from alignment.utils.text import normalize_label


TSOTSA_ALIGNMENT = Namespace("https://tsotsa.org/alignment/")
TSOTSA_VOCAB = Namespace("https://tsotsa.org/vocab/")

REVIEW_FIELDS = [
    "subject_iri",
    "subject_label",
    "subject_kind",
    "target_iri",
    "target_label",
    "score",
    "suggested_relation",
    "status",
    "final_relation",
    "match_method",
    "reviewer_note",
]
LABEL_REVIEW_FIELDS = [
    "subject_label",
    "subject_kind",
    "target_iri",
    "target_label",
    "score",
    "occurrence_count",
    "suggested_relation",
    "status",
    "final_relation",
    "match_method",
    "reviewer_note",
]

ACCEPTED_STATUSES = {"accepted", "accept"}
KNOWN_STATUSES = {"pending", "accepted", "accept", "rejected", "needs_review", "needs-review"}
SUPPORTED_RELATIONS = {
    "rdf:type": RDF.type,
    "skos:exactMatch": SKOS.exactMatch,
    "skos:closeMatch": SKOS.closeMatch,
    "skos:relatedMatch": SKOS.relatedMatch,
    "rdfs:seeAlso": URIRef("http://www.w3.org/2000/01/rdf-schema#seeAlso"),
}
OBJECT_MAPPING_PROPERTIES = {
    SKOS.exactMatch,
    SKOS.closeMatch,
    SKOS.relatedMatch,
}
ANNOTATION_MAPPING_PROPERTIES = {
    URIRef("http://www.w3.org/2000/01/rdf-schema#seeAlso"),
}
EXACT_MATCH_MIN_SCORE = 98.0
REJECTED_EQUIVALENCE_MIN_SCORE = 90.0
LABEL_TOKEN_REPLACEMENTS = {
    "chilli": "chili",
    "tomatoe": "tomato",
}


@dataclass(frozen=True)
class ReviewRow:
    """Editable review row for a proposed alignment candidate."""

    subject_iri: str
    subject_label: str
    subject_kind: str
    target_iri: str
    target_label: str
    score: str
    suggested_relation: str
    status: str = "pending"
    final_relation: str = ""
    match_method: str = ""
    reviewer_note: str = ""


def candidate_to_review_row(candidate: dict) -> ReviewRow:
    """Convert one candidate JSON object into a review row.

    Role:
        Initialize the human-review CSV representation from an automatic
        candidate while preserving the suggested relation as the default final
        relation.

    Args:
        candidate: Candidate mapping dictionary read from JSONL.

    Returns:
        ``ReviewRow`` ready to be written to CSV.
    """
    return ReviewRow(
        subject_iri=candidate["subject_iri"],
        subject_label=candidate["subject_label"],
        subject_kind=candidate["subject_kind"],
        target_iri=candidate["target_iri"],
        target_label=candidate["target_label"],
        score=str(candidate["score"]),
        suggested_relation=candidate["match_relation"],
        final_relation=candidate["match_relation"],
        match_method=candidate["match_method"],
    )


def read_candidates(input_file: Path) -> list[dict]:
    """Read candidate mappings from JSON Lines.

    Role:
        Load automatic candidate records before creating an editable review CSV.

    Args:
        input_file: JSONL file produced by the candidate generator.

    Returns:
        List of candidate dictionaries.
    """
    candidates = []
    with input_file.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                candidates.append(json.loads(line))
    return candidates


def paired_reviewed_path(not_reviewed_file: Path) -> Path:
    """Derive the editable review path from an archival review path.

    Role:
        Preserve the relative target subdirectory and filename while replacing
        the ``not_reviewed`` directory component with ``reviewed``.

    Args:
        not_reviewed_file: Generated review path containing a
            ``not_reviewed`` directory component.

    Returns:
        Corresponding path below the ``reviewed`` directory.

    Raises:
        ValueError: If the input path does not contain ``not_reviewed``.
    """
    parts = list(not_reviewed_file.parts)
    try:
        index = parts.index("not_reviewed")
    except ValueError as error:
        raise ValueError(
            "The archival review path must contain a 'not_reviewed' directory."
        ) from error
    parts[index] = "reviewed"
    return Path(*parts)


def write_review_csv(
    input_file: Path,
    output_file: Path,
    reviewed_output_file: Path | None = None,
) -> dict[str, bool | int | str]:
    """Create archival and editable detailed review CSV files.

    Role:
        Transform automatic JSONL candidates into row-level review records,
        retain an untouched copy for traceability, and initialize a separate
        editable copy for human decisions.

    Args:
        input_file: Candidate JSONL file.
        output_file: Destination archival CSV, normally below
            ``data/not_reviewed``.
        reviewed_output_file: Optional editable counterpart below
            ``data/reviewed``. No editable copy is created when omitted.

    Returns:
        Summary dictionary with input path, both output paths, row count, and
        whether the editable copy was newly created.
    """
    rows = [candidate_to_review_row(candidate) for candidate in read_candidates(input_file)]
    generated_rows = [asdict(row) for row in rows]
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(generated_rows)

    summary: dict[str, bool | int | str] = {
        "input_file": str(input_file),
        "output_file": str(output_file),
        "review_row_count": len(rows),
    }
    if reviewed_output_file is not None:
        summary["reviewed_output_file"] = str(reviewed_output_file)
        summary.update(
            _write_merged_detailed_review(
                generated_rows=generated_rows,
                reviewed_file=reviewed_output_file,
            )
        )
    return summary


def _write_merged_detailed_review(
    generated_rows: list[dict[str, str]],
    reviewed_file: Path,
) -> dict[str, bool | int]:
    """Write a detailed review while preserving previous human decisions.

    Role:
        Merge newly generated resource-level candidates with an editable
        review. Existing decisions are preserved by subject-target pair, new
        candidates remain pending, and previous rows outside the new retrieval
        set are retained for traceability.

    Args:
        generated_rows: Fresh detailed rows built from current candidates.
        reviewed_file: Editable detailed review CSV to create or update.

    Returns:
        Counts describing creation, preserved decisions, new pending rows, and
        retained previous rows.
    """
    if not reviewed_file.exists():
        _write_detailed_rows(reviewed_file, generated_rows)
        return {
            "reviewed_file_created": True,
            "preserved_decision_count": 0,
            "new_pending_count": len(generated_rows),
            "retained_previous_row_count": 0,
        }

    previous_rows = read_review_csv(reviewed_file)
    previous_by_key = {
        (row["subject_iri"], row["target_iri"]): row
        for row in previous_rows
    }
    generated_keys: set[tuple[str, str]] = set()
    merged_rows: list[dict[str, str]] = []
    preserved_decisions = 0
    new_pending = 0

    for generated_row in generated_rows:
        key = (generated_row["subject_iri"], generated_row["target_iri"])
        generated_keys.add(key)
        previous = previous_by_key.get(key)
        if previous is None:
            merged_rows.append(generated_row)
            new_pending += 1
            continue

        merged_row = dict(generated_row)
        for field in ("status", "final_relation", "reviewer_note"):
            merged_row[field] = previous.get(field, generated_row.get(field, ""))
        merged_rows.append(merged_row)
        if previous.get("status", "").strip().casefold() != "pending":
            preserved_decisions += 1

    retained_previous = 0
    for key, previous in previous_by_key.items():
        if key in generated_keys:
            continue
        if previous.get("status", "").strip().casefold() == "pending":
            continue
        merged_rows.append(previous)
        retained_previous += 1

    _write_detailed_rows(reviewed_file, merged_rows)
    return {
        "reviewed_file_created": False,
        "preserved_decision_count": preserved_decisions,
        "new_pending_count": new_pending,
        "retained_previous_row_count": retained_previous,
    }


def _write_detailed_rows(output_file: Path, rows: list[dict[str, str]]) -> None:
    """Serialize detailed review rows to CSV.

    Role:
        Centralize deterministic detailed-review writing for newly created and
        merged editable files.

    Args:
        output_file: Destination detailed review CSV.
        rows: Resource-level review rows to serialize in candidate order.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_label_review_csv(
    input_file: Path,
    output_file: Path,
    reviewed_output_file: Path | None = None,
) -> dict[str, bool | int | str]:
    """Create archival and editable compact label-level review CSV files.

    Role:
        Group repeated detailed rows by normalized source label and target IRI,
        retain the generated sheet for traceability, and initialize a separate
        editable copy for human review.

    Args:
        input_file: Detailed review CSV file.
        output_file: Destination archival compact CSV, normally below
            ``data/not_reviewed``.
        reviewed_output_file: Optional editable counterpart below
            ``data/reviewed``. No editable copy is created when omitted.

    Returns:
        Summary dictionary with both output paths, source row count, compact
        row count, and counts describing creation or decision preservation in
        the editable file.
    """
    rows = read_review_csv(input_file)
    grouped: dict[tuple[str, str], dict[str, object]] = {}

    for row in rows:
        key = (_canonical_label_key(row["subject_label"]), row["target_iri"])
        group = grouped.setdefault(
            key,
            {
                "rows": [],
                "subject_labels": {},
                "target_labels": {},
                "match_methods": {},
            },
        )
        group["rows"].append(row)
        _increment_counter(group["subject_labels"], row["subject_label"])
        _increment_counter(group["target_labels"], row["target_label"])
        _increment_counter(group["match_methods"], row.get("match_method", ""))

    label_rows = []
    for group in grouped.values():
        source_rows = group["rows"]
        best_row = max(source_rows, key=lambda item: _score(item) or 0.0)
        subject_label = _most_common_value(group["subject_labels"])
        target_label = _most_common_value(group["target_labels"])
        match_method = _most_common_value(group["match_methods"])
        label_rows.append(
            {
                "subject_label": subject_label,
                "subject_kind": best_row["subject_kind"],
                "target_iri": best_row["target_iri"],
                "target_label": target_label,
                "score": best_row["score"],
                "occurrence_count": str(len(source_rows)),
                "suggested_relation": best_row["suggested_relation"],
                "status": "pending",
                "final_relation": best_row["final_relation"],
                "match_method": match_method,
                "reviewer_note": "",
            }
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=LABEL_REVIEW_FIELDS)
        writer.writeheader()
        for row in sorted(
            label_rows,
            key=lambda item: (
                -int(item["occurrence_count"]),
                item["subject_label"].casefold(),
                item["target_label"].casefold(),
            ),
        ):
            writer.writerow(row)

    summary: dict[str, bool | int | str] = {
        "input_file": str(input_file),
        "output_file": str(output_file),
        "source_row_count": len(rows),
        "label_review_row_count": len(label_rows),
    }
    if reviewed_output_file is not None:
        summary["reviewed_output_file"] = str(reviewed_output_file)
        merge_summary = _write_merged_label_review(
            generated_rows=label_rows,
            reviewed_file=reviewed_output_file,
        )
        summary.update(merge_summary)
    return summary


def _write_merged_label_review(
    generated_rows: list[dict[str, str]],
    reviewed_file: Path,
) -> dict[str, bool | int]:
    """Write a label review while preserving previous human decisions.

    Role:
        Merge a newly generated candidate sheet with an existing editable
        review. Matching decisions retain their status, final relation, and
        note; new candidates remain pending; previously reviewed candidates
        missing from the new retrieval are retained to prevent data loss.

    Args:
        generated_rows: Fresh label-level rows built from current candidates.
        reviewed_file: Editable label review CSV to create or update.

    Returns:
        Counts describing whether the file was created, how many decisions
        were preserved, how many candidates are new, and how many previous
        rows were retained outside the new candidate set.
    """
    if not reviewed_file.exists():
        reviewed_file.parent.mkdir(parents=True, exist_ok=True)
        _write_label_rows(reviewed_file, generated_rows)
        return {
            "reviewed_file_created": True,
            "preserved_decision_count": 0,
            "new_pending_count": len(generated_rows),
            "retained_previous_row_count": 0,
        }

    previous_rows = read_review_csv(reviewed_file)
    previous_by_key = {
        (_canonical_label_key(row["subject_label"]), row["target_iri"]): row
        for row in previous_rows
    }
    generated_keys: set[tuple[str, str]] = set()
    merged_rows: list[dict[str, str]] = []
    preserved_decisions = 0
    new_pending = 0

    for generated_row in generated_rows:
        key = (
            _canonical_label_key(generated_row["subject_label"]),
            generated_row["target_iri"],
        )
        generated_keys.add(key)
        previous = previous_by_key.get(key)
        if previous is None:
            merged_rows.append(generated_row)
            new_pending += 1
            continue

        merged_row = dict(generated_row)
        for field in ("status", "final_relation", "reviewer_note"):
            merged_row[field] = previous.get(field, generated_row.get(field, ""))
        merged_rows.append(merged_row)
        if previous.get("status", "").strip().casefold() != "pending":
            preserved_decisions += 1

    retained_previous = 0
    for key, previous in previous_by_key.items():
        if key in generated_keys:
            continue
        if previous.get("status", "").strip().casefold() == "pending":
            continue
        merged_rows.append(previous)
        retained_previous += 1

    _write_label_rows(reviewed_file, merged_rows)
    return {
        "reviewed_file_created": False,
        "preserved_decision_count": preserved_decisions,
        "new_pending_count": new_pending,
        "retained_previous_row_count": retained_previous,
    }


def _write_label_rows(output_file: Path, rows: list[dict[str, str]]) -> None:
    """Write label-level review rows in a deterministic order.

    Role:
        Centralize CSV serialization for newly created and merged editable
        label reviews.

    Args:
        output_file: Destination label review CSV.
        rows: Label-level rows to sort and serialize.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=LABEL_REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(
            sorted(
                rows,
                key=lambda item: (
                    -int(item["occurrence_count"]),
                    item["subject_label"].casefold(),
                    item["target_label"].casefold(),
                    item["target_iri"],
                ),
            )
        )


def apply_label_review_csv(
    input_file: Path,
    label_review_file: Path,
    output_file: Path,
) -> dict[str, int | str]:
    """Apply label-level decisions to a detailed review CSV.

    Role:
        Propagate accepted/rejected decisions from a compact review file back to
        every detailed resource-level row that shares the same normalized source
        label and target IRI.

    Args:
        input_file: Detailed review CSV to update.
        label_review_file: Compact label-level review CSV containing decisions.
        output_file: Destination detailed CSV with propagated decisions.

    Returns:
        Summary dictionary with decision, applied, and untouched row counts.
    """
    rows = read_review_csv(input_file)
    decisions = _label_review_decisions(read_review_csv(label_review_file))
    applied_rows = 0

    for row in rows:
        key = (_canonical_label_key(row["subject_label"]), row["target_iri"])
        decision = decisions.get(key)
        if not decision:
            continue
        row["status"] = decision["status"]
        row["final_relation"] = decision["final_relation"]
        row["reviewer_note"] = decision["reviewer_note"]
        applied_rows += 1

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "input_file": str(input_file),
        "label_review_file": str(label_review_file),
        "output_file": str(output_file),
        "source_row_count": len(rows),
        "decision_count": len(decisions),
        "applied_row_count": applied_rows,
        "untouched_row_count": len(rows) - applied_rows,
    }


def read_review_csv(input_file: Path) -> list[dict[str, str]]:
    """Read mapping review rows from CSV.

    Role:
        Load either detailed or label-level review files as dictionaries.

    Args:
        input_file: Review CSV file.

    Returns:
        List of review row dictionaries.
    """
    with input_file.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _canonical_label_key(value: str) -> str:
    """Return the key used for label-level decision propagation.

    Role:
        Normalize labels so variants differing only by case, accents,
        punctuation, or spacing receive the same review decision.

    Args:
        value: Raw source label.

    Returns:
        Normalized label key.
    """
    return normalize_label(value)


def _increment_counter(counter: dict[str, int], value: str) -> None:
    """Increment a dictionary-backed counter.

    Role:
        Count repeated labels and methods without importing a heavier structure
        into the compact review writer.

    Args:
        counter: Mutable dictionary mapping values to counts.
        value: Value whose count should be incremented.
    """
    counter[value] = counter.get(value, 0) + 1


def _most_common_value(counter: dict[str, int]) -> str:
    """Return the most common counted value.

    Role:
        Select a representative label or method when multiple detailed rows are
        grouped into one compact review row.

    Args:
        counter: Dictionary mapping values to occurrence counts.

    Returns:
        Most frequent value with deterministic alphabetical tie-breaking.
    """
    if not counter:
        return ""
    return sorted(counter.items(), key=lambda item: (-item[1], item[0].casefold()))[0][0]


def _label_review_decisions(
    label_rows: list[dict[str, str]],
) -> dict[tuple[str, str], dict[str, str]]:
    """Return usable decisions from a label-level review file.

    Role:
        Validate compact review decisions and key them by normalized source
        label plus target IRI for propagation.

    Args:
        label_rows: Rows read from a compact label-level review CSV.

    Returns:
        Mapping from ``(normalized_label, target_iri)`` to decision metadata.
    """
    decisions: dict[tuple[str, str], dict[str, str]] = {}
    for row in label_rows:
        status = row.get("status", "").strip()
        if not status or status.casefold() == "pending":
            continue
        if status.casefold() not in KNOWN_STATUSES:
            raise ValueError(
                "Unsupported label review status "
                f"'{status}' for {row.get('subject_label')} -> {row.get('target_iri')}"
            )
        final_relation = row.get("final_relation", "")
        if status.casefold() in ACCEPTED_STATUSES and final_relation not in SUPPORTED_RELATIONS:
            raise ValueError(
                "Accepted label review row has unsupported final relation "
                f"'{final_relation}' for "
                f"{row.get('subject_label')} -> {row.get('target_iri')}"
            )
        key = (_canonical_label_key(row["subject_label"]), row["target_iri"])
        decisions[key] = {
            "status": status,
            "final_relation": final_relation,
            "reviewer_note": row.get("reviewer_note", ""),
        }
    return decisions


def _mapping_iri(row: dict[str, str]) -> URIRef:
    """Build a stable IRI for a mapping assertion.

    Role:
        Mint a deterministic provenance resource for one reviewed
        subject-target mapping.

    Args:
        row: Accepted review row.

    Returns:
        Mapping assertion IRI.
    """
    subject_id = row["subject_iri"].rstrip("/").split("/")[-1]
    target_id = row["target_iri"].rstrip("/").split("/")[-1]
    return URIRef(f"{TSOTSA_ALIGNMENT}{subject_id}-{target_id}")


def _relation_iri(row: dict[str, str]) -> URIRef:
    """Resolve a review relation name to an RDF predicate.

    Role:
        Convert supported compact relation names such as ``skos:exactMatch``
        into RDFLib URI references before export.

    Args:
        row: Review row containing ``final_relation`` or ``suggested_relation``.

    Returns:
        RDF predicate IRI for the mapping relation.
    """
    relation_name = row.get("final_relation") or row.get("suggested_relation")
    relation = SUPPORTED_RELATIONS.get(relation_name)
    if relation is None:
        supported = ", ".join(sorted(SUPPORTED_RELATIONS))
        raise ValueError(
            f"Unsupported relation '{relation_name}'. Use one of: {supported}"
        )
    return relation


def _row_number(index: int) -> int:
    """Return the CSV line number for a data row index.

    Role:
        Translate zero-based Python row indices into human-readable CSV line
        numbers that include the header row.

    Args:
        index: Zero-based data row index.

    Returns:
        One-based CSV line number.
    """
    return index + 2


def _score(row: dict[str, str]) -> float | None:
    """Parse a review score value.

    Role:
        Convert the CSV score cell into a float for validation rules.

    Args:
        row: Review row containing a ``score`` cell.

    Returns:
        Parsed score, or ``None`` when missing or invalid.
    """
    raw_score = row.get("score", "").strip()
    if not raw_score:
        return None
    try:
        return float(raw_score)
    except ValueError:
        return None


def _review_subject_key(row: dict[str, str]) -> str:
    """Return a stable subject key for detailed or label-level review rows.

    Role:
        Let validation apply the same duplicate and conflict checks to detailed
        reviews keyed by subject IRI and compact reviews keyed by normalized
        source label.

    Args:
        row: Detailed or label-level review row.

    Returns:
        Subject IRI when present, otherwise a namespaced normalized label key.
    """
    subject_iri = row.get("subject_iri", "").strip()
    if subject_iri:
        return subject_iri
    return f"label:{_canonical_label_key(row.get('subject_label', ''))}"


def _singularize_token(token: str) -> str:
    """Return a conservative singular form for a token.

    Role:
        Support review warnings for rejected rows that only differ by simple
        pluralization.

    Args:
        token: Normalized label token.

    Returns:
        Conservative singular token.
    """
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 4 and token.endswith("oes"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _canonical_review_label(value: str) -> str:
    """Canonicalize a label for review audit warnings.

    Role:
        Apply normalization, spelling replacements, and conservative
        singularization only for warning heuristics, not for changing mappings.

    Args:
        value: Raw subject or target label.

    Returns:
        Canonical label used by validation warnings.
    """
    tokens = []
    for token in normalize_label(value).split():
        token = LABEL_TOKEN_REPLACEMENTS.get(token, token)
        token = _singularize_token(token)
        token = LABEL_TOKEN_REPLACEMENTS.get(token, token)
        tokens.append(token)
    return " ".join(tokens)


def _is_suspicious_rejected_equivalent(row: dict[str, str], score: float | None) -> bool:
    """Detect rejected rows that still look equivalent.

    Role:
        Flag high-scoring rejected mappings that become identical after
        conservative review normalization and do not have a reviewer note.

    Args:
        row: Review row marked as rejected.
        score: Parsed lexical score for the row.

    Returns:
        ``True`` when the row should receive a validation warning.
    """
    if score is None or score < REJECTED_EQUIVALENCE_MIN_SCORE:
        return False
    if row.get("reviewer_note", "").strip():
        return False
    subject_label = _canonical_review_label(row.get("subject_label", ""))
    target_label = _canonical_review_label(row.get("target_label", ""))
    return bool(subject_label and subject_label == target_label)


def validate_review_csv(input_file: Path) -> dict:
    """Validate reviewed mappings before RDF export.

    Role:
        Check detailed or label-level review statuses, mapping relations, score
        consistency, duplicate accepted pairs, and multiple accepted targets
        per source IRI or normalized source label.

    Args:
        input_file: Detailed reviewed CSV file.

    Returns:
        Validation summary containing issue counts and issue details.
    """
    rows = read_review_csv(input_file)
    issues = []
    exact_matches_by_subject: dict[str, list[dict[str, str | int]]] = {}
    accepted_mappings_by_subject: dict[str, list[dict[str, str | int]]] = {}
    accepted_pairs: dict[tuple[str, str], list[int]] = {}

    for index, row in enumerate(rows):
        line = _row_number(index)
        status = row.get("status", "").strip().casefold()
        final_relation = row.get("final_relation") or row.get("suggested_relation")
        score = _score(row)

        if status and status not in KNOWN_STATUSES:
            issues.append(
                {
                    "severity": "warning",
                    "line": line,
                    "code": "unknown_status",
                    "message": f"Unknown review status '{row.get('status')}'.",
                }
            )

        if score is None:
            issues.append(
                {
                    "severity": "error",
                    "line": line,
                    "code": "invalid_score",
                    "message": f"Invalid score '{row.get('score')}'.",
                }
            )

        if status == "rejected" and _is_suspicious_rejected_equivalent(row, score):
            issues.append(
                {
                    "severity": "warning",
                    "line": line,
                    "code": "suspicious_rejected_equivalent",
                    "message": (
                        "Rejected mapping looks lexically equivalent after review "
                        f"normalization: '{row.get('subject_label')}' -> "
                        f"'{row.get('target_label')}'."
                    ),
                }
            )

        if status not in ACCEPTED_STATUSES:
            continue

        if not final_relation:
            issues.append(
                {
                    "severity": "error",
                    "line": line,
                    "code": "missing_final_relation",
                    "message": "Accepted mapping has no final relation.",
                }
            )
            continue

        if final_relation not in SUPPORTED_RELATIONS:
            issues.append(
                {
                    "severity": "error",
                    "line": line,
                    "code": "unsupported_relation",
                    "message": f"Unsupported final relation '{final_relation}'.",
                }
            )
            continue

        subject_key = _review_subject_key(row)
        pair = (subject_key, row["target_iri"])
        accepted_pairs.setdefault(pair, []).append(line)
        accepted_mappings_by_subject.setdefault(subject_key, []).append(
            {
                "line": line,
                "relation": final_relation,
                "target_iri": row["target_iri"],
                "target_label": row["target_label"],
            }
        )

        if final_relation == "skos:exactMatch":
            exact_matches_by_subject.setdefault(subject_key, []).append(
                {
                    "line": line,
                    "target_iri": row["target_iri"],
                    "target_label": row["target_label"],
                }
            )
            if score is not None and score < EXACT_MATCH_MIN_SCORE:
                issues.append(
                    {
                        "severity": "warning",
                        "line": line,
                        "code": "low_score_exact_match",
                        "message": (
                            "Accepted exactMatch has score "
                            f"{score}, below {EXACT_MATCH_MIN_SCORE}."
                        ),
                    }
                )

    for pair, lines in accepted_pairs.items():
        if len(lines) <= 1:
            continue
        issues.append(
            {
                "severity": "warning",
                "line": lines[0],
                "code": "duplicate_accepted_pair",
                "message": (
                    f"Duplicate accepted mapping {pair[0]} -> {pair[1]} "
                    f"on lines {lines}."
                ),
            }
        )

    for subject_iri, matches in accepted_mappings_by_subject.items():
        targets = {str(match["target_iri"]) for match in matches}
        if len(targets) <= 1:
            continue
        issues.append(
            {
                "severity": "warning",
                "line": matches[0]["line"],
                "code": "multiple_accepted_mappings_for_subject",
                "message": (
                    f"Subject {subject_iri} has multiple accepted mapping targets: "
                    + ", ".join(
                        f"{match['relation']} -> {match['target_label']} ({match['target_iri']})"
                        for match in matches
                    )
                ),
            }
        )

    for subject_iri, matches in exact_matches_by_subject.items():
        targets = {str(match["target_iri"]) for match in matches}
        if len(targets) <= 1:
            continue
        issues.append(
            {
                "severity": "warning",
                "line": matches[0]["line"],
                "code": "multiple_exact_matches_for_subject",
                "message": (
                    f"Subject {subject_iri} has multiple accepted exactMatch targets: "
                    + ", ".join(sorted(targets))
                ),
            }
        )

    return {
        "input_file": str(input_file),
        "row_count": len(rows),
        "accepted_count": sum(
            1
            for row in rows
            if row.get("status", "").strip().casefold() in ACCEPTED_STATUSES
        ),
        "issue_count": len(issues),
        "error_count": sum(1 for issue in issues if issue["severity"] == "error"),
        "warning_count": sum(1 for issue in issues if issue["severity"] == "warning"),
        "issues": issues,
    }


def export_reviewed_mappings(input_file: Path, output_file: Path) -> dict[str, int | str]:
    """Export accepted review rows as RDF mappings.

    Role:
        Write reviewed mappings as Turtle triples, declare mapping properties
        that are actually used, and attach lightweight provenance and
        confidence metadata to each accepted subject-target assertion.

    Args:
        input_file: Detailed reviewed CSV file.
        output_file: Destination Turtle mapping file.

    Returns:
        Summary dictionary with accepted/skipped row counts and exported triple
        count.
    """
    rows = read_review_csv(input_file)
    graph = Graph()
    graph.bind("rdf", RDF)
    graph.bind("skos", SKOS)
    graph.bind("owl", OWL)
    graph.bind("rdfs", RDFS)
    graph.bind("prov", PROV)
    graph.bind("dcterms", DCTERMS)
    graph.bind("tsotsa-align", TSOTSA_ALIGNMENT)
    graph.bind("tsotsa", TSOTSA_VOCAB)

    accepted_count = 0
    skipped_count = 0
    for row in rows:
        status = row.get("status", "").strip().casefold()
        if status not in ACCEPTED_STATUSES:
            skipped_count += 1
            continue

        subject = URIRef(row["subject_iri"])
        target = URIRef(row["target_iri"])
        relation = _relation_iri(row)
        mapping = _mapping_iri(row)
        score = row.get("score", "").strip()

        if relation in OBJECT_MAPPING_PROPERTIES:
            graph.add((relation, RDF.type, OWL.ObjectProperty))
        elif relation in ANNOTATION_MAPPING_PROPERTIES:
            graph.add((relation, RDF.type, OWL.AnnotationProperty))

        graph.add((subject, relation, target))
        graph.add((mapping, RDF.type, PROV.Entity))
        graph.add((mapping, PROV.wasDerivedFrom, subject))
        graph.add((mapping, PROV.wasDerivedFrom, target))
        graph.add((mapping, TSOTSA_VOCAB.subjectKind, Literal(row["subject_kind"])))
        graph.add((mapping, TSOTSA_VOCAB.matchRelation, Literal(row.get("final_relation") or row.get("suggested_relation"))))
        graph.add((mapping, TSOTSA_VOCAB.matchMethod, Literal(row.get("match_method", ""))))
        graph.add((mapping, TSOTSA_VOCAB.reviewStatus, Literal(row.get("status", ""))))
        graph.add((mapping, DCTERMS.source, URIRef("https://tsotsa.org/graph/food-kg")))

        if score:
            graph.add((mapping, TSOTSA_VOCAB.confidence, Literal(score, datatype=XSD.decimal)))
        if row.get("reviewer_note"):
            graph.add((mapping, SKOS.note, Literal(row["reviewer_note"])))

        accepted_count += 1

    output_file.parent.mkdir(parents=True, exist_ok=True)
    graph.serialize(destination=output_file, format="turtle")

    return {
        "input_file": str(input_file),
        "output_file": str(output_file),
        "accepted_count": accepted_count,
        "skipped_count": skipped_count,
        "exported_triples": len(graph),
    }
