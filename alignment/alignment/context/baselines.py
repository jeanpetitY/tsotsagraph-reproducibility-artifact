import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from alignment.context.evaluation import evaluate_ranked_rows, load_gold
from alignment.context.profiles import ContextProfile
from alignment.context.reranker import read_feature_rows, write_ranked_rows
from alignment.context.splits import load_split_subjects


ProgressCallback = Callable[[dict[str, object]], None]
EMBEDDING_OBJECTIVES = {"f1", "mrr", "hits_at_1", "precision", "recall"}
LLM_CONTEXT_PROMPT_VERSION = "baseline-anchored-graph-context-v1"


def rerank_with_embeddings(
    input_file: Path,
    output_file: Path,
    source_profiles: dict[str, ContextProfile],
    target_profiles: dict[str, ContextProfile],
    model_name: str,
    model_revision: str | None = None,
    batch_size: int = 32,
    accept_threshold: float = 0.85,
    min_margin: float = 0.02,
    query_prefix: str = "query: ",
    document_prefix: str = "passage: ",
    device: str | None = None,
    local_files_only: bool = True,
    progress: ProgressCallback | None = None,
) -> dict[str, object]:
    """Rerank a fixed candidate pool with sentence embeddings.

    Args:
        input_file: Immutable lexical candidate JSONL defining the evaluated
            source-target pairs.
        output_file: Destination JSONL using the common ranking schema.
        source_profiles: Source profiles containing labels and synonyms only.
        target_profiles: Target profiles containing labels and synonyms only.
        model_name: Hugging Face model identifier or local model directory.
        model_revision: Optional immutable model commit or release identifier.
        batch_size: Number of texts encoded in each inference batch.
        accept_threshold: Minimum cosine similarity for automatic selection.
        min_margin: Minimum cosine gap between the first two candidates.
        query_prefix: Model-specific prefix prepended to source texts.
        document_prefix: Model-specific prefix prepended to target texts.
        device: Optional Sentence Transformers device such as ``cpu`` or
            ``cuda``. The library chooses automatically when omitted.
        local_files_only: Require the pinned model to exist in the local cache
            instead of silently downloading a different artifact.
        progress: Optional callback receiving progress event dictionaries.

    Returns:
        Summary containing model provenance, decisions, and output hashes.

    Raises:
        RuntimeError: If the optional Sentence Transformers dependency is not
            installed.
    """
    if not -1 <= accept_threshold <= 1:
        raise ValueError("accept_threshold must be between -1 and 1")
    if min_margin < 0:
        raise ValueError("min_margin cannot be negative")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "Embedding baseline dependencies are missing. Run "
            "`uv sync --group embeddings`."
        ) from error

    rows = read_feature_rows(input_file)
    grouped = _group_candidates(rows)
    source_iris = sorted(grouped)
    target_iris = sorted(
        {str(row["target_iri"]) for row in rows}
    )
    _emit(progress, {"event": "loading-model", "model": model_name})
    model = SentenceTransformer(
        model_name,
        revision=model_revision,
        device=device,
        local_files_only=local_files_only,
    )
    source_texts = [
        query_prefix + _lexical_text(source_profiles[iri])
        for iri in source_iris
    ]
    target_texts = [
        document_prefix + _lexical_text(target_profiles[iri])
        for iri in target_iris
    ]
    _emit(
        progress,
        {
            "event": "encoding",
            "source_count": len(source_texts),
            "target_count": len(target_texts),
            "batch_size": batch_size,
        },
    )
    source_vectors = model.encode(
        source_texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=progress is not None,
        convert_to_numpy=True,
    )
    target_vectors = model.encode(
        target_texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=progress is not None,
        convert_to_numpy=True,
    )
    source_index = dict(zip(source_iris, source_vectors, strict=True))
    target_index = dict(zip(target_iris, target_vectors, strict=True))
    ranked_rows = []
    decisions: dict[str, int] = defaultdict(int)
    for subject_index, subject_iri in enumerate(source_iris, start=1):
        candidates = []
        for original in grouped[subject_iri]:
            row = dict(original)
            target_iri = str(row["target_iri"])
            row["embedding_score"] = round(
                float(source_index[subject_iri] @ target_index[target_iri]),
                6,
            )
            row["ranking_method"] = "sentence-embedding-cosine-v1"
            row["embedding_model"] = model_name
            row["embedding_model_revision"] = model_revision
            candidates.append(row)
        candidates.sort(
            key=lambda row: (-float(row["embedding_score"]), str(row["target_iri"]))
        )
        top_score = float(candidates[0]["embedding_score"])
        second_score = float(candidates[1]["embedding_score"]) if len(candidates) > 1 else -1.0
        margin = top_score - second_score
        decision = (
            "accepted"
            if top_score >= accept_threshold and margin >= min_margin
            else "abstained"
        )
        decisions[decision] += 1
        for rank, row in enumerate(candidates, start=1):
            row["context_rank"] = rank
            row["context_decision"] = decision if rank == 1 else "not_selected"
            row["top_score_margin"] = round(margin, 6) if rank == 1 else None
            ranked_rows.append(row)
        if subject_index % 100 == 0 or subject_index == len(source_iris):
            _emit(
                progress,
                {
                    "event": "ranking",
                    "completed": subject_index,
                    "total": len(source_iris),
                },
            )
    write_ranked_rows(ranked_rows, output_file)
    return {
        "input_file": str(input_file),
        "input_sha256": _sha256(input_file),
        "output_file": str(output_file),
        "output_sha256": _sha256(output_file),
        "subject_count": len(source_iris),
        "candidate_count": len(rows),
        "model": model_name,
        "model_revision": model_revision,
        "device": str(model.device),
        "local_files_only": local_files_only,
        "query_prefix": query_prefix,
        "document_prefix": document_prefix,
        "accept_threshold": accept_threshold,
        "min_margin": min_margin,
        "decisions": dict(sorted(decisions.items())),
    }


def rerank_with_llm(
    input_file: Path,
    output_file: Path,
    source_profiles: dict[str, ContextProfile],
    target_profiles: dict[str, ContextProfile],
    endpoint: str,
    model: str,
    api_key: str | None = None,
    temperature: float = 0.0,
    seed: int = 42,
    timeout: int = 120,
    max_retries: int = 3,
    max_tokens: int = 128,
    workers: int = 1,
    progress: ProgressCallback | None = None,
    context_aware: bool = False,
    excluded_facets: tuple[str, ...] = (),
    max_values_per_facet: int = 12,
    max_value_chars: int = 240,
    baseline_ranking_file: Path | None = None,
) -> dict[str, object]:
    """Rerank candidates with a deterministic OpenAI-compatible chat model.

    Args:
        input_file: Immutable lexical candidate JSONL defining each choice set.
        output_file: Destination JSONL in the common ranking schema. Existing
            completed subjects are reused to make paid or remote runs resumable.
        source_profiles: Source lexical profiles supplied to the model.
        target_profiles: Target lexical profiles supplied to the model.
        endpoint: OpenAI-compatible ``/chat/completions`` endpoint URL.
        model: Fixed server-side model identifier.
        api_key: Optional bearer token. Local vLLM or Ollama servers may not
            require one.
        temperature: Sampling temperature recorded with the experiment.
        seed: Requested model seed for deterministic decoding when supported.
        timeout: HTTP timeout in seconds for each request.
        max_retries: Maximum attempts for transient HTTP failures.
        max_tokens: Maximum number of tokens generated for one structured
            decision.
        workers: Maximum number of concurrent HTTP requests.
        progress: Optional callback receiving progress events.
        context_aware: Include explicit graph facets in the prompt when true.
        excluded_facets: Facet names withheld from context-aware prompts for
            controlled ablation experiments.
        max_values_per_facet: Maximum values serialized for one graph facet.
        max_value_chars: Maximum characters retained for one facet value.
        baseline_ranking_file: Label-and-alias LLM output used as the strong
            prior by the context-aware method.

    Returns:
        Summary of requests, resumed subjects, decisions, and provenance.
    """
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    if workers < 1:
        raise ValueError("workers must be positive")
    if max_values_per_facet < 1:
        raise ValueError("max_values_per_facet must be positive")
    if max_value_chars < 1:
        raise ValueError("max_value_chars must be positive")
    rows = read_feature_rows(input_file)
    grouped = _group_candidates(rows)
    prompt_version = (
        LLM_CONTEXT_PROMPT_VERSION if context_aware else "label-alias-choice-v1"
    )
    normalized_exclusions = tuple(
        sorted({facet.strip() for facet in excluded_facets if facet.strip()})
    )
    baseline_priors = (
        _load_baseline_priors(baseline_ranking_file, grouped)
        if context_aware and baseline_ranking_file is not None
        else {}
    )
    if context_aware and baseline_ranking_file is None:
        raise ValueError("context-aware LLM reranking requires a baseline ranking")
    run_metadata = {
        "schema_version": 1,
        "input_sha256": _sha256(input_file),
        "endpoint": endpoint,
        "model": model,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "prompt_version": prompt_version,
    }
    if context_aware:
        run_metadata.update(
            {
                "excluded_facets": list(normalized_exclusions),
                "max_values_per_facet": max_values_per_facet,
                "max_value_chars": max_value_chars,
                "baseline_ranking_file": str(baseline_ranking_file),
                "baseline_ranking_sha256": _sha256(baseline_ranking_file),
            }
        )
    completed = _load_completed_llm_rows(output_file, run_metadata)
    final_by_subject = dict(completed)
    pending = [subject for subject in sorted(grouped) if subject not in completed]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _rank_llm_subject,
                subject_iri,
                grouped[subject_iri],
                source_profiles,
                target_profiles,
                endpoint,
                model,
                api_key,
                temperature,
                seed,
                timeout,
                max_retries,
                max_tokens,
                context_aware,
                normalized_exclusions,
                max_values_per_facet,
                max_value_chars,
                baseline_priors.get(subject_iri),
            ): subject_iri
            for subject_iri in pending
        }
        for completed_count, future in enumerate(as_completed(futures), start=1):
            subject_iri, ranked = future.result()
            final_by_subject[subject_iri] = ranked
            _write_subject_groups(final_by_subject, output_file, run_metadata)
            _emit(
                progress,
                {
                    "event": "llm-ranking",
                    "completed": len(completed) + completed_count,
                    "total": len(grouped),
                    "subject_iri": subject_iri,
                    "decision": ranked[0]["context_decision"],
                },
            )
    _write_subject_groups(final_by_subject, output_file, run_metadata)
    top_decisions = Counter(
        rows[0]["context_decision"]
        for rows in final_by_subject.values()
        if rows
    )
    return {
        "input_file": str(input_file),
        "input_sha256": _sha256(input_file),
        "output_file": str(output_file),
        "output_sha256": _sha256(output_file),
        "subject_count": len(grouped),
        "candidate_count": len(rows),
        "requested_subject_count": len(pending),
        "resumed_subject_count": len(completed),
        "endpoint": endpoint,
        "model": model,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "workers": workers,
        "prompt_version": prompt_version,
        "context_aware": context_aware,
        "excluded_facets": list(normalized_exclusions),
        "max_values_per_facet": max_values_per_facet,
        "max_value_chars": max_value_chars,
        "baseline_ranking_file": (
            str(baseline_ranking_file) if baseline_ranking_file else None
        ),
        "baseline_ranking_sha256": (
            _sha256(baseline_ranking_file) if baseline_ranking_file else None
        ),
        "decisions": dict(sorted(top_decisions.items())),
    }


def rescore_context_anchor_file(
    input_file: Path,
    output_file: Path,
) -> dict[str, object]:
    """Apply the fixed baseline-anchored context decision policy.

    Args:
        input_file: Raw context-aware LLM ranking JSONL.
        output_file: Destination JSONL containing final policy decisions.

    Returns:
        Output provenance, action counts, and final decision counts.
    """
    rows = rescore_context_anchor_rows(read_feature_rows(input_file))
    write_ranked_rows(rows, output_file)
    top_rows = [row for row in rows if int(row["context_rank"]) == 1]
    return {
        "input_file": str(input_file),
        "input_sha256": _sha256(input_file),
        "output_file": str(output_file),
        "output_sha256": _sha256(output_file),
        "policy": "baseline-anchored-action-v1",
        "actions": dict(sorted(Counter(
            str(row.get("llm_context_action", "")) for row in top_rows
        ).items())),
        "decisions": dict(sorted(Counter(
            str(row["context_decision"]) for row in top_rows
        ).items())),
    }


def rescore_context_anchor_rows(
    rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Combine a label-only prior with context-aware LLM actions.

    Args:
        rows: Raw context-aware candidate rows grouped by source entity.

    Returns:
        Deterministically ranked rows where ``keep`` preserves the complete
        prior decision, ``override`` applies a valid contextual match, and
        every other action abstains.
    """
    result = []
    for subject, originals in sorted(_group_candidates(rows).items()):
        top_rows = [row for row in originals if int(row.get("context_rank", 0)) == 1]
        if len(top_rows) != 1:
            raise ValueError(
                f"Expected one raw context rank-one row for {subject}, found {len(top_rows)}"
            )
        raw_top = top_rows[0]
        action = str(raw_top.get("llm_context_action", "")).lower()
        prior_target = str(raw_top.get("baseline_prior_target_iri", ""))
        model_target = str(raw_top.get("llm_selected_target_iri", ""))
        valid_targets = {str(row["target_iri"]) for row in originals}
        if action == "keep" and prior_target in valid_targets:
            selected_target = prior_target
            decision = (
                "accepted"
                if str(raw_top.get("baseline_prior_decision")) == "accepted"
                else "abstained"
            )
        elif (
            action == "override"
            and model_target in valid_targets
            and str(raw_top.get("llm_raw_decision")) == "match"
            and bool(raw_top.get("llm_output_valid", False))
        ):
            selected_target = model_target
            decision = "accepted"
        else:
            selected_target = (
                model_target if model_target in valid_targets else prior_target
            )
            decision = "abstained"
        ordered = sorted(
            (dict(row) for row in originals),
            key=lambda row: (
                0 if str(row["target_iri"]) == selected_target else 1,
                -float(row.get("score", 0)),
                str(row["target_iri"]),
            ),
        )
        for rank, row in enumerate(ordered, start=1):
            row["context_rank"] = rank
            row["context_decision"] = decision if rank == 1 else "not_selected"
            row["context_policy"] = "baseline-anchored-action-v1"
            result.append(row)
    return result


def tune_embedding_parameters(
    input_file: Path,
    gold_file: Path,
    split_file: Path,
    output_file: Path,
    accept_thresholds: tuple[float, ...] = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95),
    margins: tuple[float, ...] = (0.0, 0.01, 0.02, 0.05, 0.10),
    objective: str = "f1",
) -> dict[str, object]:
    """Tune embedding acceptance parameters on development entities only.

    Args:
        input_file: Ranked embedding JSONL produced by ``embedding-rerank``.
        gold_file: Detailed human-reviewed CSV.
        split_file: Leakage-safe development/test split manifest.
        output_file: Destination JSON tuning report.
        accept_thresholds: Cosine thresholds evaluated on development data.
        margins: Top-two cosine margins evaluated on development data.
        objective: Development metric maximized during model selection.

    Returns:
        Tuning report containing all tested configurations and the selected
        development-only parameterization.
    """
    if objective not in EMBEDDING_OBJECTIVES:
        raise ValueError(f"objective must be one of {sorted(EMBEDDING_OBJECTIVES)}")
    rows = read_feature_rows(input_file)
    gold = load_gold(gold_file)
    development = load_split_subjects(split_file, "development")
    results = []
    for threshold in accept_thresholds:
        for margin in margins:
            ranked = rescore_embedding_rows(rows, threshold, margin)
            metrics = evaluate_ranked_rows(ranked, gold, development)
            results.append(
                {
                    "parameters": {
                        "accept_threshold": threshold,
                        "min_margin": margin,
                    },
                    "metrics": {
                        key: value
                        for key, value in metrics.items()
                        if key != "missing_subjects"
                    },
                }
            )
    results.sort(
        key=lambda result: (
            float(result["metrics"][objective]),
            float(result["metrics"]["precision"]),
            float(result["metrics"]["recall"]),
            float(result["metrics"]["mrr"]),
            -float(result["parameters"]["accept_threshold"]),
            -float(result["parameters"]["min_margin"]),
        ),
        reverse=True,
    )
    report = {
        "schema_version": 1,
        "input_file": str(input_file),
        "input_sha256": _sha256(input_file),
        "gold_file": str(gold_file),
        "split_file": str(split_file),
        "tuned_partition": "development",
        "objective": objective,
        "configuration_count": len(results),
        "best": results[0] if results else None,
        "top_configurations": results[:10],
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def rescore_embedding_file(
    input_file: Path,
    output_file: Path,
    accept_threshold: float,
    min_margin: float,
) -> dict[str, object]:
    """Apply development-selected thresholds to embedding rankings.

    Args:
        input_file: Embedding ranking JSONL containing cosine scores.
        output_file: Destination JSONL for final evaluation.
        accept_threshold: Selected minimum top-candidate cosine score.
        min_margin: Selected minimum top-two cosine difference.

    Returns:
        Output provenance and automatic decision counts.
    """
    rows = rescore_embedding_rows(
        read_feature_rows(input_file),
        accept_threshold,
        min_margin,
    )
    write_ranked_rows(rows, output_file)
    decisions = Counter(
        str(row["context_decision"])
        for row in rows
        if int(row["context_rank"]) == 1
    )
    return {
        "input_file": str(input_file),
        "input_sha256": _sha256(input_file),
        "output_file": str(output_file),
        "output_sha256": _sha256(output_file),
        "accept_threshold": accept_threshold,
        "min_margin": min_margin,
        "decisions": dict(sorted(decisions.items())),
    }


def rescore_embedding_rows(
    rows: list[dict[str, object]],
    accept_threshold: float,
    min_margin: float,
) -> list[dict[str, object]]:
    """Reapply embedding decisions without repeating model inference.

    Args:
        rows: Candidate rows containing ``embedding_score`` values.
        accept_threshold: Minimum cosine score for selection.
        min_margin: Minimum first-versus-second cosine difference.

    Returns:
        New rows with deterministic ranks and updated decisions.
    """
    if not -1 <= accept_threshold <= 1:
        raise ValueError("accept_threshold must be between -1 and 1")
    if min_margin < 0:
        raise ValueError("min_margin cannot be negative")
    grouped = _group_candidates(rows)
    result = []
    for subject in sorted(grouped):
        candidates = sorted(
            (dict(row) for row in grouped[subject]),
            key=lambda row: (-float(row["embedding_score"]), str(row["target_iri"])),
        )
        top_score = float(candidates[0]["embedding_score"])
        second_score = float(candidates[1]["embedding_score"]) if len(candidates) > 1 else -1.0
        margin = top_score - second_score
        decision = (
            "accepted"
            if top_score >= accept_threshold and margin >= min_margin
            else "abstained"
        )
        for rank, row in enumerate(candidates, start=1):
            row["context_rank"] = rank
            row["context_decision"] = decision if rank == 1 else "not_selected"
            row["top_score_margin"] = round(margin, 6) if rank == 1 else None
            result.append(row)
    return result


def _llm_prompt(
    source: ContextProfile,
    candidates: list[dict[str, object]],
    targets: dict[str, ContextProfile],
) -> str:
    """Build the fixed label-and-synonym LLM baseline prompt.

    Args:
        source: Source lexical profile.
        candidates: Candidate rows for the source entity.
        targets: Target lexical profiles keyed by IRI.

    Returns:
        Prompt requiring one candidate identifier or explicit abstention.
    """
    options = [
        {
            "target_iri": str(row["target_iri"]),
            "label": targets[str(row["target_iri"])].label,
            "synonyms": list(targets[str(row["target_iri"])].aliases),
        }
        for row in candidates
    ]
    payload = {
        "source": {
            "label": source.label,
            "synonyms": list(source.aliases),
            "kind": source.kind,
        },
        "candidates": options,
    }
    return (
        "You are evaluating entity alignment. Select a candidate only when it "
        "denotes the same entity or the appropriate ontology class for the "
        "source. Do not rely on string similarity alone. If none is reliable, "
        "abstain. Return JSON only with keys selected_target_iri (string or "
        "null), decision (match or abstain), and rationale (one short sentence).\n"
        + json.dumps(payload, ensure_ascii=False, sort_keys=True)
    )


def _context_llm_prompt(
    source: ContextProfile,
    candidates: list[dict[str, object]],
    targets: dict[str, ContextProfile],
    excluded_facets: tuple[str, ...],
    max_values_per_facet: int,
    max_value_chars: int,
    baseline_prior: dict[str, object],
) -> str:
    """Build a graph-context prompt for the proposed LLM aligner.

    Args:
        source: TSOTSA source profile with explicit RDF-derived facets.
        candidates: Fixed candidate rows for the source entity.
        targets: External target profiles keyed by IRI.
        excluded_facets: Facets withheld for a controlled ablation.
        max_values_per_facet: Maximum values serialized per facet.
        max_value_chars: Maximum characters serialized per facet value.
        baseline_prior: Top decision from the label-and-alias LLM baseline.

    Returns:
        Deterministic prompt requiring a grounded decision and confidence.
    """
    options = []
    for row in candidates:
        target = targets[str(row["target_iri"])]
        option = _context_profile_payload(
            target,
            excluded_facets,
            max_values_per_facet,
            max_value_chars,
        )
        option["target_iri"] = str(row["target_iri"])
        option["alignment_relation"] = str(row.get("match_relation", ""))
        options.append(option)
    payload = {
        "source": _context_profile_payload(
            source,
            excluded_facets,
            max_values_per_facet,
            max_value_chars,
        ),
        "source_semantic_role": _source_semantic_role(source.kind),
        "candidates": options,
        "excluded_facets": list(excluded_facets),
        "label_alias_baseline": {
            "selected_target_iri": baseline_prior.get("target_iri"),
            "decision": baseline_prior.get("context_decision"),
            "rationale": baseline_prior.get("llm_rationale", ""),
        },
    }
    return (
        "You are aligning a TSOTSAGraph entity to an external food or "
        "biomedical knowledge resource. Use both lexical evidence and the "
        "explicit graph_context facets. The label_alias_baseline is a strong "
        "prior produced independently without graph context. Keep its selected "
        "candidate unless explicit discriminative graph evidence supports a "
        "different candidate or abstention. The prior never overrides the "
        "source_semantic_role. If every candidate is semantically incompatible, "
        "rank the closest candidate but return decision abstain and low match "
        "confidence. Missing context is unknown, not a "
        "contradiction. Different RDF kinds are expected when an instance is "
        "aligned to an ontology class. Nutrient numbers are target identifiers, "
        "not semantic evidence unless the source provides the same identifier. "
        "Convertible measurement scales such as mg and g do not denote different "
        "nutrient concepts; use units to distinguish candidates only when the "
        "candidate label or definition explicitly represents a unit-specific "
        "quantity, such as energy in kcal versus kJ. Mixed or broad source "
        "context is not sufficient evidence to replace the baseline. Prefer "
        "compatible definitions, hierarchy, "
        "ingredients, food components, geography, form, and provenance when "
        "available. Respect the requested alignment relation: rdf:type means "
        "the source instance may instantiate the target class rather than be "
        "the identical RDF entity. "
        "For a TSOTSAGraph food component, prefer a dietary nutrient, food "
        "constituent, molecule, ion, or chemical entity as appropriate. Reject "
        "measurement procedures, questionnaires, tissues, organisms, strains, "
        "diseases, roles, and retired concepts. When NCIT offers both a bare "
        "chemical element and a Dietary Mineral concept, prefer the Dietary "
        "Mineral because the source is a nutritional component. When it offers "
        "both a nutrient and a nutrient measurement, prefer the nutrient. "
        "A food-composition symbol such as K, Mo, Fe, Na, or Mg denotes the "
        "corresponding nutrient or chemical element, never an organism or "
        "strain sharing that short label. Numbered B vitamins are distinct: "
        "B1, B6, B12, folate, biotin, and niacin are not interchangeable. "
        "Dietary fat is not adipose tissue, and a nutrient is not its measurement "
        "procedure. "
        "Always rank the single best candidate and "
        "return its target IRI, even when recommending abstention. Confidence "
        "must estimate the probability that this selected alignment is correct, "
        "not confidence in the abstention decision. Return JSON only with "
        "selected_target_iri (a candidate IRI), decision (match or abstain), "
        "action (keep, override, or abstain), "
        "confidence (number from 0 to 1), evidence_facets (array containing only "
        "graph_context facet names), and rationale (one short sentence).\n"
        + json.dumps(payload, ensure_ascii=False, sort_keys=True)
    )


def _source_semantic_role(kind: str) -> str:
    """Describe the domain role represented by one TSOTSAGraph entity kind.

    Args:
        kind: Canonical TSOTSAGraph term kind.

    Returns:
        Short role statement used to interpret cross-KG class candidates.
    """
    return {
        "component": (
            "A nutritional constituent observed or quantified in foods; it is "
            "not the act, assay, or procedure used to measure that constituent."
        ),
        "ingredient": "An ingredient used to prepare or constitute a food.",
        "food": "A food, beverage, raw product, or prepared dish.",
    }.get(kind, f"A TSOTSAGraph entity of kind {kind}.")


def _context_profile_payload(
    profile: ContextProfile,
    excluded_facets: tuple[str, ...],
    max_values_per_facet: int,
    max_value_chars: int,
) -> dict[str, object]:
    """Serialize one bounded entity profile for a context-aware prompt.

    Args:
        profile: Source or target context profile.
        excluded_facets: Facet names omitted from the payload.
        max_values_per_facet: Maximum values retained for each facet.
        max_value_chars: Maximum characters retained for each value.

    Returns:
        JSON-compatible profile payload in deterministic order.
    """
    excluded = set(excluded_facets)
    facets = {
        facet: [
            value[:max_value_chars]
            for value in values[:max_values_per_facet]
        ]
        for facet, values in sorted(profile.facets.items())
        if facet not in excluded and values
    }
    return {
        "label": profile.label,
        "synonyms": list(profile.aliases),
        "kind": profile.kind,
        "graph_context": facets,
    }


def _chat_completion(
    endpoint: str,
    model: str,
    prompt: str,
    api_key: str | None,
    temperature: float,
    seed: int,
    timeout: int,
    max_retries: int,
    max_tokens: int,
) -> dict[str, object]:
    """Call an OpenAI-compatible chat completion endpoint and parse JSON.

    Args:
        endpoint: Full chat-completions URL.
        model: Server model identifier.
        prompt: Fixed alignment prompt.
        api_key: Optional bearer token.
        temperature: Requested decoding temperature.
        seed: Requested deterministic decoding seed.
        timeout: Request timeout in seconds.
        max_retries: Attempts for transient failures.
        max_tokens: Maximum generated tokens for the structured response.

    Returns:
        Parsed JSON object from the assistant message.
    """
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    for attempt in range(1, max_retries + 1):
        try:
            request = Request(endpoint, data=body, headers=headers, method="POST")
            with urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            content = payload["choices"][0]["message"]["content"]
            parsed = json.loads(_strip_code_fence(content))
            usage = payload.get("usage", {})
            parsed["_api_response"] = {
                "id": payload.get("id"),
                "model": payload.get("model"),
                "created": payload.get("created"),
                "system_fingerprint": payload.get("system_fingerprint"),
                "service_tier": payload.get("service_tier"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            }
            return parsed
        except (HTTPError, URLError, TimeoutError, KeyError, json.JSONDecodeError) as error:
            if attempt == max_retries:
                raise RuntimeError(
                    f"LLM request failed after {max_retries} attempts: {error}"
                ) from error
            time.sleep(min(2 ** (attempt - 1), 8))
    raise AssertionError("unreachable")


def _rank_llm_subject(
    subject_iri: str,
    candidates: list[dict[str, object]],
    source_profiles: dict[str, ContextProfile],
    target_profiles: dict[str, ContextProfile],
    endpoint: str,
    model: str,
    api_key: str | None,
    temperature: float,
    seed: int,
    timeout: int,
    max_retries: int,
    max_tokens: int,
    context_aware: bool,
    excluded_facets: tuple[str, ...],
    max_values_per_facet: int,
    max_value_chars: int,
    baseline_prior: dict[str, object] | None,
) -> tuple[str, list[dict[str, object]]]:
    """Request and normalize one source entity's LLM alignment decision.

    Args:
        subject_iri: Source entity being aligned.
        candidates: Fixed target candidates for the source entity.
        source_profiles: Source lexical profiles keyed by IRI.
        target_profiles: Target lexical profiles keyed by IRI.
        endpoint: OpenAI-compatible chat-completions endpoint.
        model: Fixed server model identifier.
        api_key: Optional bearer token.
        temperature: Requested decoding temperature.
        seed: Requested deterministic decoding seed.
        timeout: Per-request timeout in seconds.
        max_retries: Maximum transient failure attempts.
        max_tokens: Maximum generated tokens for the response.
        context_aware: Use graph-context profiles instead of lexical profiles.
        excluded_facets: Facets withheld for an ablation run.
        max_values_per_facet: Maximum context values serialized per facet.
        max_value_chars: Maximum characters serialized per context value.
        baseline_prior: Label-and-alias LLM top decision for this source.

    Returns:
        Source IRI and rows converted to the common ranking schema.
    """
    prompt = (
        _context_llm_prompt(
            source_profiles[subject_iri],
            candidates,
            target_profiles,
            excluded_facets,
            max_values_per_facet,
            max_value_chars,
            baseline_prior or {},
        )
        if context_aware
        else _llm_prompt(source_profiles[subject_iri], candidates, target_profiles)
    )
    response = _chat_completion(
        endpoint,
        model,
        prompt,
        api_key,
        temperature,
        seed,
        timeout,
        max_retries,
        max_tokens,
    )
    return subject_iri, _apply_llm_selection(
        candidates,
        response,
        model,
        seed,
        temperature,
        (
            LLM_CONTEXT_PROMPT_VERSION
            if context_aware
            else "label-alias-choice-v1"
        ),
        baseline_prior,
    )


def _apply_llm_selection(
    candidates: list[dict[str, object]],
    response: dict[str, object],
    model: str,
    seed: int,
    temperature: float,
    prompt_version: str = "label-alias-choice-v1",
    baseline_prior: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    """Convert one LLM selection into the common ranked-candidate schema.

    Args:
        candidates: Original candidate rows.
        response: Parsed structured model response.
        model: Model identifier recorded on every output row.
        seed: Decoding seed recorded for provenance.
        temperature: Decoding temperature recorded for provenance.
        prompt_version: Versioned prompt and ranking protocol identifier.
        baseline_prior: Optional label-and-alias LLM top decision.

    Returns:
        Selected candidate first, or original lexical order when abstaining or
        when the model selects a target outside the fixed candidate set.
    """
    valid_targets = {str(row["target_iri"]) for row in candidates}
    selected = response.get("selected_target_iri")
    selected = str(selected) if selected is not None else None
    decision = str(response.get("decision", "")).lower()
    action = str(response.get("action", "")).lower()
    api_response = response.get("_api_response", {})
    api_metadata = api_response if isinstance(api_response, dict) else {}
    confidence = _parse_confidence(response.get("confidence"))
    evidence = response.get("evidence_facets", [])
    evidence_facets = (
        sorted({str(value).strip() for value in evidence if str(value).strip()})
        if isinstance(evidence, list)
        else []
    )
    context_protocol = prompt_version == LLM_CONTEXT_PROMPT_VERSION
    invalid_output = (
        selected not in valid_targets
        if context_protocol
        else decision == "match" and selected not in valid_targets
    )
    accepted = decision == "match" and selected in valid_targets
    selected_is_valid = selected in valid_targets
    ordered = sorted(
        candidates,
        key=lambda row: (
            0 if selected_is_valid and str(row["target_iri"]) == selected else 1,
            -float(row.get("score", 0)),
            str(row["target_iri"]),
        ),
    )
    result = []
    for rank, original in enumerate(ordered, start=1):
        row = dict(original)
        row["context_rank"] = rank
        if rank == 1:
            row["context_decision"] = (
                "accepted" if accepted else "invalid_output" if invalid_output else "abstained"
            )
        else:
            row["context_decision"] = "not_selected"
        row["ranking_method"] = f"llm-{prompt_version}"
        row["llm_model"] = model
        row["llm_seed"] = seed
        row["llm_temperature"] = temperature
        row["llm_selected_target_iri"] = selected
        row["llm_output_valid"] = not invalid_output
        row["llm_raw_decision"] = decision
        row["llm_context_action"] = action
        row["llm_confidence"] = confidence
        row["llm_evidence_facets"] = evidence_facets
        row["llm_prompt_version"] = prompt_version
        row["llm_response_id"] = api_metadata.get("id")
        row["llm_response_model"] = api_metadata.get("model")
        row["llm_response_created"] = api_metadata.get("created")
        row["llm_system_fingerprint"] = api_metadata.get("system_fingerprint")
        row["llm_service_tier"] = api_metadata.get("service_tier")
        row["llm_prompt_tokens"] = api_metadata.get("prompt_tokens")
        row["llm_completion_tokens"] = api_metadata.get("completion_tokens")
        row["llm_total_tokens"] = api_metadata.get("total_tokens")
        row["baseline_prior_target_iri"] = (
            str(baseline_prior.get("target_iri")) if baseline_prior else None
        )
        row["baseline_prior_decision"] = (
            str(baseline_prior.get("context_decision")) if baseline_prior else None
        )
        row["llm_rationale"] = str(response.get("rationale", "")).strip()
        result.append(row)
    return result


def _parse_confidence(value: object) -> float | None:
    """Parse and clamp a model-reported confidence value.

    Args:
        value: Arbitrary parsed JSON value returned by the model.

    Returns:
        Confidence in the inclusive range zero to one, or ``None`` when the
        value is absent or non-numeric.
    """
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None
    return min(1.0, max(0.0, confidence))


def _group_candidates(
    rows: list[dict[str, object]],
) -> dict[str, list[dict[str, object]]]:
    """Group candidates by source while retaining deterministic lexical order.

    Args:
        rows: Candidate dictionaries.

    Returns:
        Source-keyed candidate lists.
    """
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["subject_iri"])].append(row)
    for candidates in grouped.values():
        candidates.sort(
            key=lambda row: (-float(row.get("score", 0)), str(row["target_iri"]))
        )
    return dict(grouped)


def _load_baseline_priors(
    baseline_file: Path,
    candidate_groups: dict[str, list[dict[str, object]]],
) -> dict[str, dict[str, object]]:
    """Load and validate one label-only LLM prior per source entity.

    Args:
        baseline_file: Existing label-and-alias LLM ranking JSONL.
        candidate_groups: Current immutable candidate groups keyed by source.

    Returns:
        Top baseline rows keyed by source IRI.

    Raises:
        ValueError: If a source is missing, duplicated at rank one, or selects
            a target outside the current candidate pool.
    """
    grouped = _group_candidates(read_feature_rows(baseline_file))
    priors: dict[str, dict[str, object]] = {}
    for subject, candidates in candidate_groups.items():
        top_rows = [
            row
            for row in grouped.get(subject, [])
            if int(row.get("context_rank", 0)) == 1
        ]
        if len(top_rows) != 1:
            raise ValueError(
                f"Expected one baseline rank-one row for {subject}, found {len(top_rows)}"
            )
        prior = top_rows[0]
        valid_targets = {str(row["target_iri"]) for row in candidates}
        if str(prior["target_iri"]) not in valid_targets:
            raise ValueError(
                f"Baseline prior for {subject} is outside the candidate pool"
            )
        priors[subject] = prior
    return priors


def _lexical_text(profile: ContextProfile) -> str:
    """Serialize a profile's preferred label and synonyms for a baseline.

    Args:
        profile: Lexical entity profile.

    Returns:
        Compact deterministic text without graph context.
    """
    aliases = tuple(alias for alias in profile.aliases if alias != profile.label)
    return profile.label + ("; synonyms: " + "; ".join(aliases) if aliases else "")


def _load_completed_llm_rows(
    output_file: Path,
    expected_metadata: dict[str, object],
) -> dict[str, list[dict[str, object]]]:
    """Load valid completed subjects from a resumable LLM output.

    Args:
        output_file: Existing output JSONL, when present.
        expected_metadata: Current input, model, prompt, and decoding settings.

    Returns:
        Completed candidate groups keyed by source IRI.
    """
    if not output_file.exists():
        return {}
    metadata_file = output_file.with_suffix(output_file.suffix + ".meta.json")
    if not metadata_file.exists():
        raise ValueError(
            f"Cannot safely resume {output_file}: metadata sidecar is missing"
        )
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    if metadata != expected_metadata:
        raise ValueError(
            "Cannot resume LLM baseline with different input, model, prompt, "
            "endpoint, or decoding parameters. Choose a new --output file."
        )
    grouped = _group_candidates(read_feature_rows(output_file))
    return {
        subject: sorted(rows, key=lambda row: int(row["context_rank"]))
        for subject, rows in grouped.items()
        if rows and any(int(row.get("context_rank", 0)) == 1 for row in rows)
    }


def _write_subject_groups(
    groups: dict[str, list[dict[str, object]]],
    output_file: Path,
    metadata: dict[str, object],
) -> None:
    """Atomically checkpoint completed LLM source groups.

    Args:
        groups: Completed output rows keyed by source IRI.
        output_file: Destination JSONL path.
        metadata: Run identity written beside the checkpoint.

    Returns:
        None.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_file.with_suffix(output_file.suffix + ".tmp")
    write_ranked_rows(
        [row for subject in sorted(groups) for row in groups[subject]],
        temporary,
    )
    temporary.replace(output_file)
    metadata_file = output_file.with_suffix(output_file.suffix + ".meta.json")
    metadata_temporary = metadata_file.with_suffix(metadata_file.suffix + ".tmp")
    metadata_temporary.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    metadata_temporary.replace(metadata_file)


def _strip_code_fence(value: str) -> str:
    """Remove optional Markdown fences from a JSON model response.

    Args:
        value: Assistant message content.

    Returns:
        Bare JSON text.
    """
    stripped = value.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[-1]
        stripped = stripped.rsplit("```", 1)[0]
    return stripped.strip()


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


def _emit(progress: ProgressCallback | None, event: dict[str, object]) -> None:
    """Emit one progress event when a callback is configured.

    Args:
        progress: Optional event callback.
        event: JSON-compatible progress payload.

    Returns:
        None.
    """
    if progress:
        progress(event)
