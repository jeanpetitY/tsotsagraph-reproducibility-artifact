import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from rapidfuzz import fuzz, process

from alignment.utils.terms import Term
from alignment.utils.text import normalize_label


GENERIC_TARGET_LABELS = {
    "bean",
    "canned",
    "dried",
    "dried raw",
    "food",
    "fresh",
    "raw",
    "ripe",
    "unripe",
}
ONTOLOGY_CLASS_SOURCES = {"chebi", "foodon", "ncit"}


@dataclass(frozen=True)
class Candidate:
    """A proposed mapping between one TSOTSA term and one external target term."""

    subject_iri: str
    subject_label: str
    subject_kind: str
    target_iri: str
    target_label: str
    score: float
    match_relation: str
    match_method: str


def _suggested_relation(target_term: Term, score: float) -> str:
    """Choose the RDF relation suggested for a lexical candidate.

    Role:
        Classify TSOTSA individuals with ``rdf:type`` when the target comes
        from an OWL class ontology. Use SKOS mapping relations for external
        resources that are not represented as ontology classes.

    Args:
        target_term: External term selected by lexical matching.
        score: RapidFuzz similarity score for the matched labels.

    Returns:
        Compact RDF relation name used by review and export workflows.
    """
    if target_term.source in ONTOLOGY_CLASS_SOURCES:
        return "rdf:type"
    return "skos:exactMatch" if score >= 98 else "skos:closeMatch"


def _build_target_choices(
    target_terms: list[Term],
) -> dict[str, list[tuple[Term, str]]]:
    """Build normalized target labels used by RapidFuzz.

    Role:
        Convert every target label and alias into a normalized lookup key while
        keeping the original target term attached to the key.

    Args:
        target_terms: External vocabulary terms that can be matched against
            TSOTSA terms.

    Returns:
        A dictionary keyed by normalized label. Each value contains every
        distinct target ``Term`` associated with that label and the original
        label that produced the key.
    """
    choices: dict[str, dict[str, tuple[Term, str]]] = {}
    for term in target_terms:
        for label in term.searchable_labels():
            normalized = normalize_label(label)
            if term.source == "foodon" and normalized in GENERIC_TARGET_LABELS:
                continue
            if normalized:
                choices.setdefault(normalized, {}).setdefault(
                    term.iri,
                    (term, label),
                )
    return {
        normalized: list(terms_by_iri.values())
        for normalized, terms_by_iri in choices.items()
    }


def generate_lexical_candidates(
    tsotsa_terms: list[Term],
    target_terms: list[Term],
    min_score: int,
    limit: int,
    progress: Callable[[dict[str, object]], None] | None = None,
    progress_interval: int = 10,
) -> list[Candidate]:
    """Generate lexical mapping candidates from normalized labels and aliases.

    Role:
        Compare TSOTSA labels against target vocabulary labels with
        ``token_sort_ratio`` and return the best candidate mappings for manual
        review. Repeated normalized TSOTSA labels are cached so large component
        exports do not repeat the same fuzzy search thousands of times.

    Args:
        tsotsa_terms: Source TSOTSA terms to align.
        target_terms: External target terms to search.
        min_score: Minimum RapidFuzz score required to keep a candidate.
        limit: Maximum number of candidates kept per TSOTSA term.
        progress: Optional callback that receives progress event dictionaries.
        progress_interval: Number of TSOTSA terms between progress events; use
            ``0`` to disable term-level progress.

    Returns:
        Candidate mappings sorted per source term by descending lexical score.
    """
    choices = _build_target_choices(target_terms)
    choice_labels = list(choices)
    match_cache: dict[str, list[tuple[str, float]]] = {}
    candidates: list[Candidate] = []
    normalized_query_label_count = _normalized_query_label_count(tsotsa_terms)

    _emit_progress(
        progress,
        {
            "event": "start",
            "tsotsa_terms": len(tsotsa_terms),
            "query_labels": normalized_query_label_count,
            "target_terms": len(target_terms),
            "target_labels": len(choice_labels),
            "min_score": min_score,
            "limit": limit,
        },
    )

    total_terms = len(tsotsa_terms)
    for term_index, tsotsa_term in enumerate(tsotsa_terms, start=1):
        if _should_report_progress(term_index, total_terms, progress_interval):
            _emit_progress(
                progress,
                {
                    "event": "term-start",
                    "term_index": term_index,
                    "total_terms": total_terms,
                    "candidate_count": len(candidates),
                    "term_label": tsotsa_term.label,
                },
            )

        term_candidates: dict[str, Candidate] = {}
        for label in tsotsa_term.searchable_labels():
            normalized_label = normalize_label(label)
            if not normalized_label:
                continue

            if normalized_label not in match_cache:
                match_cache[normalized_label] = [
                    (matched_label, score)
                    for matched_label, score, _ in process.extract(
                        normalized_label,
                        choice_labels,
                        scorer=fuzz.token_sort_ratio,
                        score_cutoff=min_score,
                        limit=limit,
                    )
                ]
            matches = match_cache[normalized_label]

            for matched_label, score in matches:
                for target_term, _ in choices[matched_label]:
                    relation = _suggested_relation(target_term, score)
                    candidate = Candidate(
                        subject_iri=tsotsa_term.iri,
                        subject_label=tsotsa_term.label,
                        subject_kind=tsotsa_term.kind,
                        target_iri=target_term.iri,
                        target_label=target_term.label,
                        score=round(float(score), 2),
                        match_relation=relation,
                        match_method=f"normalized-label-fuzzy:{target_term.source}",
                    )
                    previous = term_candidates.get(target_term.iri)
                    if previous is None or candidate.score > previous.score:
                        term_candidates[target_term.iri] = candidate

        sorted_candidates = sorted(
            term_candidates.values(),
            key=lambda item: (-item.score, item.target_iri),
        )
        if sorted_candidates and sorted_candidates[0].score >= 98:
            sorted_candidates = [
                candidate
                for candidate in sorted_candidates
                if candidate.score >= 98
            ]
        candidates.extend(sorted_candidates[:limit])

        if _should_report_progress(term_index, total_terms, progress_interval):
            _emit_progress(
                progress,
                {
                    "event": "term-end",
                    "term_index": term_index,
                    "total_terms": total_terms,
                    "candidate_count": len(candidates),
                    "matched_query_labels": len(match_cache),
                    "term_candidate_count": len(sorted_candidates[:limit]),
                },
            )

    _emit_progress(
        progress,
        {
            "event": "done",
            "candidate_count": len(candidates),
            "matched_query_labels": len(match_cache),
        },
    )
    return candidates


def write_candidates(candidates: list[Candidate], output_file: Path) -> Path:
    """Write generated candidates to a JSON Lines file.

    Role:
        Persist candidate mappings in a reproducible intermediate format before
        human review.

    Args:
        candidates: Candidate objects to serialize.
        output_file: Destination JSONL file.

    Returns:
        The destination path after it has been written.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as stream:
        for candidate in candidates:
            stream.write(json.dumps(asdict(candidate), ensure_ascii=False) + "\n")
    return output_file


def _emit_progress(
    progress: Callable[[dict[str, object]], None] | None,
    event: dict[str, object],
) -> None:
    """Forward a progress event to the configured callback.

    Role:
        Keep progress reporting optional and centralized for candidate
        generation.

    Args:
        progress: Optional callback that accepts one event dictionary.
        event: Progress payload to send.
    """
    if progress:
        progress(event)


def _should_report_progress(
    term_index: int,
    total_terms: int,
    progress_interval: int,
) -> bool:
    """Decide whether the current term should emit a progress event.

    Role:
        Emit progress for the first term, the last term, and every configured
        interval in between.

    Args:
        term_index: One-based index of the current TSOTSA term.
        total_terms: Total number of TSOTSA terms being processed.
        progress_interval: Number of terms between progress events; values less
            than or equal to zero disable interval reporting.

    Returns:
        ``True`` when progress should be reported for this term.
    """
    if progress_interval <= 0:
        return False
    return (
        term_index == 1
        or term_index == total_terms
        or term_index % progress_interval == 0
    )


def _normalized_query_label_count(tsotsa_terms: list[Term]) -> int:
    """Count distinct normalized labels that will be searched.

    Role:
        Report the real number of fuzzy searches after label normalization and
        cache reuse.

    Args:
        tsotsa_terms: Source terms whose labels and aliases will be normalized.

    Returns:
        Number of distinct normalized labels across all source terms.
    """
    labels = {
        normalized_label
        for term in tsotsa_terms
        for label in term.searchable_labels()
        if (normalized_label := normalize_label(label))
    }
    return len(labels)
