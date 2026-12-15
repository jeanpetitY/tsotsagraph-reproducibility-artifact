import json
from collections import defaultdict
from pathlib import Path

from rapidfuzz import fuzz

from alignment.context.profiles import ContextProfile
from alignment.utils.text import normalize_label


def rerank_candidates(
    input_file: Path,
    output_file: Path,
    source_profiles: dict[str, ContextProfile],
    target_profiles: dict[str, ContextProfile],
    lexical_weight: float = 0.70,
    alias_weight: float = 0.15,
    context_weight: float = 0.15,
    accept_threshold: float = 92.0,
    min_margin: float = 2.0,
) -> dict[str, object]:
    """Rerank lexical candidates with reproducible graph context features.

    Args:
        input_file: Existing lexical candidate JSONL file.
        output_file: Destination JSONL containing scores, ranks, and decisions.
        source_profiles: TSOTSA context profiles keyed by subject IRI.
        target_profiles: External context profiles keyed by target IRI.
        lexical_weight: Weight assigned to the existing fuzzy score.
        alias_weight: Weight assigned to the best label or synonym score.
        context_weight: Weight assigned to graph and metadata context.
        accept_threshold: Minimum combined score for automatic acceptance.
        min_margin: Minimum difference from the second candidate for automatic
            acceptance.

    Returns:
        Summary with candidate, subject, decision, and context coverage counts.
    """
    _validate_weights(lexical_weight, alias_weight, context_weight)
    _validate_thresholds(accept_threshold, min_margin)
    rows = read_feature_rows(input_file)
    feature_rows = []
    context_candidate_count = 0

    for row in rows:
        source = source_profiles.get(str(row["subject_iri"]))
        target = target_profiles.get(str(row["target_iri"]))
        if source is None or target is None:
            raise ValueError(
                "Missing context profile for candidate "
                f"{row['subject_iri']} -> {row['target_iri']}"
            )
        alias_score = _best_similarity(
            (source.label, *source.aliases),
            (target.label, *target.aliases),
        )
        context_score, context_available, matched_facets = _context_similarity(
            source,
            target,
        )
        if context_available:
            context_candidate_count += 1
        enriched = dict(row)
        enriched.update(
            {
                "lexical_score": round(float(row["score"]), 2),
                "alias_score": round(alias_score, 2),
                "context_score": round(context_score, 2),
                "context_available": context_available,
                "matched_context_facets": list(matched_facets),
            }
        )
        feature_rows.append(enriched)

    ranked_rows = rescore_feature_rows(
        feature_rows,
        lexical_weight=lexical_weight,
        alias_weight=alias_weight,
        context_weight=context_weight,
        accept_threshold=accept_threshold,
        min_margin=min_margin,
    )
    decision_counts = defaultdict(int)
    for row in ranked_rows:
        if row["context_rank"] == 1:
            decision_counts[str(row["context_decision"])] += 1

    write_ranked_rows(ranked_rows, output_file)

    return {
        "input_file": str(input_file),
        "output_file": str(output_file),
        "candidate_count": len(ranked_rows),
        "subject_count": len({str(row["subject_iri"]) for row in rows}),
        "context_candidate_count": context_candidate_count,
        "context_coverage": round(context_candidate_count / len(rows), 4) if rows else 0.0,
        "decisions": dict(sorted(decision_counts.items())),
        "weights": {
            "lexical": lexical_weight,
            "alias": alias_weight,
            "context": context_weight,
        },
        "thresholds": {
            "accept": accept_threshold,
            "min_margin": min_margin,
        },
    }


def rescore_feature_rows(
    rows: list[dict[str, object]],
    lexical_weight: float,
    alias_weight: float,
    context_weight: float,
    accept_threshold: float,
    min_margin: float,
) -> list[dict[str, object]]:
    """Apply weights, ranking, and decisions to precomputed feature rows.

    Args:
        rows: Candidate rows containing lexical, alias, and context scores.
        lexical_weight: Weight assigned to the lexical feature.
        alias_weight: Weight assigned to the alias feature.
        context_weight: Weight assigned to context when it is available.
        accept_threshold: Minimum combined score for acceptance.
        min_margin: Minimum top-two score margin for acceptance.

    Returns:
        New candidate dictionaries ordered by subject and contextual rank.
    """
    _validate_weights(lexical_weight, alias_weight, context_weight)
    _validate_thresholds(accept_threshold, min_margin)
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for original in rows:
        row = dict(original)
        active_context_weight = context_weight if row["context_available"] else 0.0
        active_weight = lexical_weight + alias_weight + active_context_weight
        row["combined_score"] = round(
            (
                float(row["lexical_score"]) * lexical_weight
                + float(row["alias_score"]) * alias_weight
                + float(row["context_score"]) * active_context_weight
            )
            / active_weight,
            2,
        )
        row["ranking_method"] = "weighted-lexical-alias-graph-context-v1"
        row["decision_policy"] = "score-threshold-and-margin-binary-v2"
        grouped[str(row["subject_iri"])].append(row)

    ranked_rows = []
    for subject_iri in sorted(grouped):
        candidates = sorted(
            grouped[subject_iri],
            key=lambda row: (-float(row["combined_score"]), str(row["target_iri"])),
        )
        top_score = float(candidates[0]["combined_score"])
        second_score = (
            float(candidates[1]["combined_score"])
            if len(candidates) > 1
            else 0.0
        )
        margin = top_score - second_score
        top_decision = _decision(
            top_score,
            margin,
            accept_threshold,
            min_margin,
        )
        for rank, candidate in enumerate(candidates, start=1):
            candidate["context_rank"] = rank
            candidate["top_score_margin"] = round(margin, 2) if rank == 1 else None
            candidate["context_decision"] = top_decision if rank == 1 else "not_selected"
            ranked_rows.append(candidate)
    return ranked_rows


def rescore_candidates(
    input_file: Path,
    output_file: Path,
    lexical_weight: float,
    alias_weight: float,
    context_weight: float,
    accept_threshold: float,
    min_margin: float,
) -> dict[str, object]:
    """Rescore an existing context feature file without rebuilding profiles.

    Args:
        input_file: JSONL containing precomputed lexical, alias, and context
            features from ``context-rerank``.
        output_file: Destination JSONL for the selected parameterization.
        lexical_weight: Weight assigned to the lexical feature.
        alias_weight: Weight assigned to the alias feature.
        context_weight: Weight assigned to available context.
        accept_threshold: Minimum combined score for acceptance.
        min_margin: Minimum top-two score margin for acceptance.

    Returns:
        Summary of the rescored candidates, decisions, and parameters.
    """
    rows = read_feature_rows(input_file)
    ranked_rows = rescore_feature_rows(
        rows,
        lexical_weight,
        alias_weight,
        context_weight,
        accept_threshold,
        min_margin,
    )
    write_ranked_rows(ranked_rows, output_file)
    decisions = defaultdict(int)
    for row in ranked_rows:
        if row["context_rank"] == 1:
            decisions[str(row["context_decision"])] += 1
    return {
        "input_file": str(input_file),
        "output_file": str(output_file),
        "candidate_count": len(ranked_rows),
        "subject_count": len({str(row["subject_iri"]) for row in ranked_rows}),
        "decisions": dict(sorted(decisions.items())),
        "weights": {
            "lexical": lexical_weight,
            "alias": alias_weight,
            "context": context_weight,
        },
        "thresholds": {
            "accept": accept_threshold,
            "min_margin": min_margin,
        },
    }


def read_feature_rows(input_file: Path) -> list[dict[str, object]]:
    """Read candidate or feature dictionaries from JSON Lines.

    Args:
        input_file: JSONL file to load.

    Returns:
        Parsed non-empty row dictionaries.
    """
    with input_file.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_ranked_rows(rows: list[dict[str, object]], output_file: Path) -> Path:
    """Write ranked candidate dictionaries as deterministic JSON Lines.

    Args:
        rows: Ranked candidate dictionaries.
        output_file: Destination JSONL path.

    Returns:
        Destination path after writing.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return output_file


def _context_similarity(
    source: ContextProfile,
    target: ContextProfile,
) -> tuple[float, bool, tuple[str, ...]]:
    """Calculate compatibility between source and target context facets.

    Args:
        source: TSOTSA entity profile.
        target: External target profile.

    Returns:
        Score, availability flag, and names of directly comparable facets.
    """
    shared_facets = tuple(sorted(set(source.facets) & set(target.facets)))
    facet_scores = [
        _best_similarity(source.facets[facet], target.facets[facet])
        for facet in shared_facets
    ]

    source_context = source.contextual_values()
    target_context = target.contextual_values()
    if source_context and target_context:
        facet_scores.append(_best_similarity(source_context, target_context))

    if not facet_scores:
        return 0.0, False, shared_facets
    return sum(facet_scores) / len(facet_scores), True, shared_facets


def _best_similarity(left_values: tuple[str, ...], right_values: tuple[str, ...]) -> float:
    """Return the best normalized token similarity across two value sets.

    Args:
        left_values: Labels or context values from the source profile.
        right_values: Labels or context values from the target profile.

    Returns:
        Maximum RapidFuzz token-set score in the inclusive range 0 to 100.
    """
    left = [normalize_label(value) for value in left_values if normalize_label(value)]
    right = [normalize_label(value) for value in right_values if normalize_label(value)]
    if not left or not right:
        return 0.0
    return max(fuzz.token_set_ratio(a, b) for a in left for b in right)


def _decision(
    score: float,
    margin: float,
    accept_threshold: float,
    min_margin: float,
) -> str:
    """Assign a binary acceptance or abstention decision.

    Args:
        score: Combined score of the top-ranked candidate.
        margin: Difference between the first and second candidate scores.
        accept_threshold: Minimum score required for acceptance.
        min_margin: Minimum separation required for acceptance.

    Returns:
        ``accepted`` when both criteria hold, otherwise ``abstained``.
    """
    if score >= accept_threshold and margin >= min_margin:
        return "accepted"
    return "abstained"


def _validate_weights(lexical: float, alias: float, context: float) -> None:
    """Validate non-negative reranking weights.

    Args:
        lexical: Lexical score weight.
        alias: Alias score weight.
        context: Context score weight.

    Returns:
        None.

    Raises:
        ValueError: If a weight is negative or all weights are zero.
    """
    weights = (lexical, alias, context)
    if any(weight < 0 for weight in weights) or lexical + alias <= 0:
        raise ValueError(
            "Weights must be non-negative and lexical_weight + alias_weight must be positive"
        )


def _validate_thresholds(accept: float, margin: float) -> None:
    """Validate decision thresholds before candidate processing.

    Args:
        accept: Minimum combined score required for acceptance.
        margin: Minimum top-two candidate separation.

    Returns:
        None.

    Raises:
        ValueError: If the threshold is outside the score range or the margin
            is negative.
    """
    if not 0 <= accept <= 100:
        raise ValueError("accept_threshold must be in the interval [0, 100]")
    if margin < 0:
        raise ValueError("min_margin must be non-negative")
