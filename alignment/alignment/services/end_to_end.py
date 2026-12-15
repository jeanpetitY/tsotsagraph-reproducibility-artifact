"""End-to-end candidate-generation study for TSOTSAGraph food alignment."""

from __future__ import annotations

import csv
import hashlib
import heapq
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Iterable

from rapidfuzz import fuzz, process
from rdflib import RDF, URIRef

from alignment.kg.tsotsa import load_tsotsa_graph
from alignment.services.candidates import _build_target_choices
from alignment.context.splits import load_split_subjects
from alignment.utils.terms import Term
from alignment.utils.text import normalize_label


ProgressCallback = Callable[[dict[str, object]], None]
FAO_WEST_AFRICA_CLASS = URIRef("http://orkg.org/orkg/class/C133000")
FOOD_CLASSES = {
    "http://orkg.org/orkg/class/C77000": "beverage",
    "http://orkg.org/orkg/class/C77006": "manufactured_food",
    "http://orkg.org/orkg/class/C77008": "food_with_complement",
    "http://orkg.org/orkg/class/C77009": "raw_food",
}
PREPARATION_MARKERS = (
    "raw",
    "boiled",
    "fried",
    "dried",
    "cooked",
    "roasted",
    "smoked",
    "fermented",
    "fresh",
)


def build_fao_food_sample(
    tsotsa_terms: list[Term],
    graph_file: Path,
    graph_format: str,
    gold_files: tuple[Path, ...],
    output_file: Path,
    manifest_file: Path,
    sample_size: int = 200,
    seed: int = 42,
) -> dict[str, object]:
    """Create a deterministic stratified sample of currently unlinked FAO foods.

    Role:
        Identify the explicitly typed FAO West Africa population, preserve all
        previously accepted FAO foods as positive controls, and sample foods
        without an accepted FoodOn or FoodKG link for end-to-end evaluation.

    Args:
        tsotsa_terms: Extracted TSOTSAGraph terms containing food labels and
            aliases.
        graph_file: Frozen RDF graph used to identify FAO membership and food
            subclasses.
        graph_format: RDFLib parser format for ``graph_file``.
        gold_files: Reviewed mapping CSV files whose accepted subjects define
            the known-positive controls.
        output_file: JSONL destination for sampled and control source records.
        manifest_file: JSON destination recording population and stratum counts.
        sample_size: Number of previously unlinked FAO foods to sample.
        seed: Random seed used within every stratum.

    Returns:
        Machine-readable sampling summary written to ``manifest_file``.
    """
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    graph = load_tsotsa_graph(graph_file, graph_format)
    food_terms = {term.iri: term for term in tsotsa_terms if term.kind == "food"}
    fao_iris = {
        str(subject)
        for subject in graph.subjects(RDF.type, FAO_WEST_AFRICA_CLASS)
        if str(subject) in food_terms
    }
    accepted_by_target = {
        gold_file.stem: _accepted_subjects(gold_file) & fao_iris
        for gold_file in gold_files
    }
    known_positive_iris = set().union(*accepted_by_target.values())
    unlinked_iris = sorted(fao_iris - known_positive_iris)
    if sample_size > len(unlinked_iris):
        raise ValueError(
            f"sample_size={sample_size} exceeds the {len(unlinked_iris)} "
            "currently unlinked FAO foods"
        )

    records = {
        iri: _source_record(food_terms[iri], graph, "unlinked_population")
        for iri in unlinked_iris
    }
    selected_iris = _stratified_sample(records, sample_size, seed)
    selected_records = [records[iri] for iri in selected_iris]
    for record in selected_records:
        record["cohort"] = "unlinked_sample"
    control_records = [
        _source_record(food_terms[iri], graph, "known_positive")
        for iri in sorted(known_positive_iris)
    ]
    all_records = sorted(
        [*control_records, *selected_records],
        key=lambda row: (str(row["cohort"]), str(row["subject_iri"])),
    )
    _write_jsonl(all_records, output_file)

    summary = {
        "schema_version": 1,
        "study": "TSOTSAGraph end-to-end food candidate generation",
        "seed": seed,
        "sample_size": sample_size,
        "selection_policy": "explicit rdf:type FAO West Africa membership",
        "graph_file": graph_file.name,
        "graph_sha256": _sha256(graph_file),
        "gold_files": [
            {"path": str(path), "sha256": _sha256(path)} for path in gold_files
        ],
        "fao_population_count": len(fao_iris),
        "known_positive_count": len(known_positive_iris),
        "known_positive_by_gold_file": {
            name: len(subjects) for name, subjects in accepted_by_target.items()
        },
        "unlinked_population_count": len(unlinked_iris),
        "unlinked_sample_count": len(selected_records),
        "population_strata": _stratum_counts(records.values()),
        "sample_strata": _stratum_counts(selected_records),
        "output_file": str(output_file),
        "output_sha256": _sha256(output_file),
    }
    _write_json(summary, manifest_file)
    return summary


def build_split_source_sample(
    tsotsa_terms: list[Term],
    split_file: Path,
    output_file: Path,
    partition: str = "test",
) -> dict[str, object]:
    """Freeze source records from an existing evaluation split.

    Role:
        Materialize exactly the source entities assigned to one leakage-safe
        partition so complete-vocabulary candidate retrieval can be compared
        with established matchers on the same source population.

    Args:
        tsotsa_terms: Terms extracted from the frozen TSOTSAGraph release.
        split_file: Evaluation split manifest containing source IRIs.
        output_file: JSONL destination for source labels and aliases.
        partition: Split partition to materialize, normally ``test``.

    Returns:
        Summary containing partition counts and immutable input/output hashes.

    Raises:
        ValueError: If a split source is absent from the frozen graph terms.
    """
    subjects = load_split_subjects(split_file, partition)
    terms = {term.iri: term for term in tsotsa_terms if term.iri in subjects}
    missing = sorted(subjects - set(terms))
    if missing:
        raise ValueError(
            f"{len(missing)} {partition} split sources are absent from TSOTSAGraph"
        )
    records = [
        {
            "subject_iri": term.iri,
            "subject_label": term.label,
            "subject_kind": term.kind,
            "aliases": list(term.aliases),
            "cohort": f"split_{partition}",
        }
        for term in sorted(terms.values(), key=lambda value: value.iri)
    ]
    _write_jsonl(records, output_file)
    return {
        "schema_version": 1,
        "partition": partition,
        "subject_count": len(records),
        "split_file": str(split_file),
        "split_sha256": _sha256(split_file),
        "output_file": str(output_file),
        "output_sha256": _sha256(output_file),
    }


def retrieve_lexical_candidates(
    source_file: Path,
    target_terms: list[Term],
    output_file: Path,
    target_name: str,
    limit: int = 10,
    progress: ProgressCallback | None = None,
) -> dict[str, object]:
    """Retrieve lexical candidates from a complete pinned target snapshot.

    Role:
        Search every target label and synonym without a score cutoff so the
        candidate generator itself can be evaluated at fixed ranks.

    Args:
        source_file: JSONL sample produced by ``build_fao_food_sample``.
        target_terms: Complete target terms after target-kind filtering.
        output_file: Destination JSONL for ranked candidates.
        target_name: Stable target identifier such as ``foodon`` or ``foodkg``.
        limit: Maximum candidates retained per source.
        progress: Optional callback receiving progress events.

    Returns:
        Summary with source, target, candidate, and checksum counts.
    """
    if limit < 1:
        raise ValueError("limit must be positive")
    sources = _read_jsonl(source_file)
    choices = _build_target_choices(target_terms)
    labels = list(choices)
    rows: list[dict[str, object]] = []
    cache: dict[str, list[tuple[str, float]]] = {}
    _emit(progress, {"event": "start", "sources": len(sources), "targets": len(target_terms)})
    for source_index, source in enumerate(sources, start=1):
        by_target: dict[str, dict[str, object]] = {}
        for label in _source_labels(source):
            normalized = normalize_label(label)
            if not normalized:
                continue
            if normalized not in cache:
                cache[normalized] = [
                    (matched, float(score))
                    for matched, score, _ in process.extract(
                        normalized,
                        labels,
                        scorer=fuzz.token_sort_ratio,
                        score_cutoff=0,
                        limit=limit,
                    )
                ]
            for matched, score in cache[normalized]:
                for target, _ in choices[matched]:
                    row = _candidate_row(source, target, target_name, "lexical", score)
                    previous = by_target.get(target.iri)
                    if previous is None or float(previous["score"]) < score:
                        by_target[target.iri] = row
        ranked = sorted(
            by_target.values(),
            key=lambda row: (-float(row["score"]), str(row["target_iri"])),
        )[:limit]
        for rank, row in enumerate(ranked, start=1):
            row["rank"] = rank
            rows.append(row)
        if source_index % 10 == 0 or source_index == len(sources):
            _emit(progress, {"event": "ranking", "completed": source_index, "total": len(sources)})
    _write_jsonl(rows, output_file)
    return _retrieval_summary(source_file, output_file, target_name, "lexical", sources, target_terms, rows, limit)


def retrieve_dense_candidates(
    source_file: Path,
    target_terms: list[Term],
    output_file: Path,
    target_name: str,
    model_name: str,
    model_revision: str | None,
    limit: int = 10,
    batch_size: int = 512,
    device: str | None = None,
    local_files_only: bool = True,
    checkpoint_interval: int = 25,
    progress: ProgressCallback | None = None,
) -> dict[str, object]:
    """Retrieve dense candidates while streaming the complete target snapshot.

    Role:
        Encode source records once, stream target embeddings in bounded batches,
        and retain only the top candidates per source. A checkpoint permits
        resuming long FoodKG runs without storing the full embedding matrix.

    Args:
        source_file: JSONL sample produced by ``build_fao_food_sample``.
        target_terms: Complete filtered target vocabulary.
        output_file: Destination JSONL for ranked candidates.
        target_name: Stable target identifier.
        model_name: Sentence Transformers model identifier or local path.
        model_revision: Immutable model revision.
        limit: Maximum candidates retained per source.
        batch_size: Number of targets encoded per streaming batch.
        device: Optional inference device, for example ``cuda``.
        local_files_only: Prevent unpinned model downloads when true.
        checkpoint_interval: Number of batches between checkpoint writes.
        progress: Optional callback receiving progress events.

    Returns:
        Summary with model provenance and output checksums.
    """
    if limit < 1 or batch_size < 1:
        raise ValueError("limit and batch_size must be positive")
    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError("Run `uv sync --group embeddings` for dense retrieval.") from error

    sources = _read_jsonl(source_file)
    metadata = {
        "source_sha256": _sha256(source_file),
        "target_count": len(target_terms),
        "target_fingerprint": _terms_fingerprint(target_terms),
        "target": target_name,
        "model": model_name,
        "model_revision": model_revision,
        "limit": limit,
        "batch_size": batch_size,
    }
    checkpoint_file = output_file.with_suffix(output_file.suffix + ".checkpoint.json")
    start_offset, heaps = _load_dense_checkpoint(checkpoint_file, metadata, len(sources))
    _emit(progress, {"event": "loading-model", "model": model_name, "resume_offset": start_offset})
    model = SentenceTransformer(
        model_name,
        revision=model_revision,
        device=device,
        local_files_only=local_files_only,
    )
    source_vectors = model.encode(
        ["query: " + _record_text(source) for source in sources],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=progress is not None,
        convert_to_numpy=True,
    )
    total_batches = (len(target_terms) + batch_size - 1) // batch_size
    for batch_number, offset in enumerate(range(start_offset, len(target_terms), batch_size), start=(start_offset // batch_size) + 1):
        batch = target_terms[offset:offset + batch_size]
        target_vectors = model.encode(
            ["passage: " + _term_text(term) for term in batch],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        similarities = source_vectors @ target_vectors.T
        local_k = min(limit, len(batch))
        indices = np.argpartition(similarities, -local_k, axis=1)[:, -local_k:]
        for source_index, candidate_indices in enumerate(indices):
            heap = heaps[source_index]
            for candidate_index in candidate_indices:
                score = float(similarities[source_index, candidate_index])
                term = batch[int(candidate_index)]
                item = (score, term.iri, term.label, term.kind)
                if len(heap) < limit:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
        next_offset = offset + len(batch)
        if checkpoint_interval > 0 and (
            batch_number % checkpoint_interval == 0 or next_offset == len(target_terms)
        ):
            _write_dense_checkpoint(checkpoint_file, metadata, next_offset, heaps)
        _emit(progress, {"event": "encoding-targets", "batch": batch_number, "total_batches": total_batches, "completed_targets": next_offset})

    rows: list[dict[str, object]] = []
    target_by_iri = {term.iri: term for term in target_terms}
    for source, heap in zip(sources, heaps, strict=True):
        ranked = sorted(heap, key=lambda item: (-item[0], item[1]))
        for rank, (score, target_iri, _, _) in enumerate(ranked, start=1):
            row = _candidate_row(source, target_by_iri[target_iri], target_name, "dense", score)
            row["rank"] = rank
            rows.append(row)
    _write_jsonl(rows, output_file)
    checkpoint_file.unlink(missing_ok=True)
    summary = _retrieval_summary(source_file, output_file, target_name, "dense", sources, target_terms, rows, limit)
    summary.update({"model": model_name, "model_revision": model_revision, "device": str(model.device), "batch_size": batch_size})
    return summary


def evaluate_candidate_recall(
    candidate_files: tuple[Path, ...],
    gold_file: Path,
    output_file: Path,
    ranks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, object]:
    """Measure candidate recall against previously accepted FAO controls.

    Role:
        Evaluate candidate generation independently of reranking by checking
        whether each accepted target appears within fixed retrieval depths.

    Args:
        candidate_files: Ranked JSONL outputs from one or more generators.
        gold_file: Reviewed CSV containing accepted source-target mappings.
        output_file: JSON destination for per-generator and union metrics.
        ranks: Retrieval depths at which recall is reported.

    Returns:
        Candidate-recall report persisted to ``output_file``.
    """
    if not ranks or min(ranks) < 1:
        raise ValueError("ranks must contain positive integers")
    gold = _accepted_pairs(gold_file)
    rankings = {path.stem: _candidate_rankings(path) for path in candidate_files}
    controls = sorted(set(gold) & set().union(*(set(value) for value in rankings.values())))
    if not controls:
        raise ValueError("No known-positive controls occur in the candidate files")
    methods: dict[str, object] = {}
    for name, ranking in rankings.items():
        methods[name] = _recall_metrics(ranking, gold, controls, ranks)
    union_ranking = _union_rankings(rankings.values(), max(ranks))
    methods["union"] = _recall_metrics(union_ranking, gold, controls, ranks)
    report = {
        "schema_version": 1,
        "gold_file": str(gold_file),
        "gold_sha256": _sha256(gold_file),
        "control_subject_count": len(controls),
        "ranks": list(sorted(set(ranks))),
        "methods": methods,
        "candidate_files": [
            {"path": str(path), "sha256": _sha256(path)} for path in candidate_files
        ],
    }
    _write_json(report, output_file)
    return report


def merge_candidate_rankings(
    candidate_files: tuple[Path, ...],
    output_file: Path,
    limit: int = 20,
    rrf_constant: int = 60,
) -> dict[str, object]:
    """Fuse complete-vocabulary candidate rankings with reciprocal ranks.

    Role:
        Create one deterministic candidate pool for downstream reranking while
        retaining each generator's rank and score. Reciprocal-rank fusion puts
        lexical and dense retrieval on a common scale without fitting weights
        on evaluation labels.

    Args:
        candidate_files: Ranked JSONL outputs produced from the same sources
            and target snapshot.
        output_file: Destination JSONL for the fused rankings.
        limit: Maximum fused candidates retained per source.
        rrf_constant: Positive reciprocal-rank fusion smoothing constant.

    Returns:
        Summary containing source, candidate, input, and output provenance.
    """
    if len(candidate_files) < 2:
        raise ValueError("At least two candidate rankings are required for fusion")
    if limit < 1 or rrf_constant < 1:
        raise ValueError("limit and rrf_constant must be positive")
    by_source: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    for path in candidate_files:
        generator_name = path.stem
        for row in _read_jsonl(path):
            source = str(row["subject_iri"])
            target = str(row["target_iri"])
            merged = by_source[source].setdefault(
                target,
                {
                    **row,
                    "retrieval": {},
                    "rrf_score": 0.0,
                    "generator": "reciprocal_rank_fusion",
                },
            )
            rank = int(row["rank"])
            merged["retrieval"][generator_name] = {
                "rank": rank,
                "score": row.get("score"),
                "generator": row.get("generator"),
                "source_file": str(path),
            }
            merged["rrf_score"] = float(merged["rrf_score"]) + 1.0 / (
                rrf_constant + rank
            )
    rows = []
    for source in sorted(by_source):
        ranked = sorted(
            by_source[source].values(),
            key=lambda row: (-float(row["rrf_score"]), str(row["target_iri"])),
        )[:limit]
        for rank, row in enumerate(ranked, start=1):
            row["rank"] = rank
            row["score"] = round(float(row["rrf_score"]), 9)
            row["rrf_score"] = round(float(row["rrf_score"]), 9)
            row["rrf_constant"] = rrf_constant
            rows.append(row)
    _write_jsonl(rows, output_file)
    return {
        "schema_version": 1,
        "method": "reciprocal-rank-fusion",
        "rrf_constant": rrf_constant,
        "limit": limit,
        "source_count": len(by_source),
        "candidate_count": len(rows),
        "candidate_files": [
            {"path": str(path), "sha256": _sha256(path)}
            for path in candidate_files
        ],
        "output_file": str(output_file),
        "output_sha256": _sha256(output_file),
    }


def build_blind_review_files(
    candidate_files: tuple[Path, ...],
    output_dir: Path,
    target_name: str,
    seed: int = 42,
) -> dict[str, object]:
    """Merge generators and create two method-blind annotation sheets.

    Role:
        Preserve a provenance-rich candidate union while withholding generator,
        rank, and score from annotators. Candidate order is randomized within
        each source using a fixed seed.

    Args:
        candidate_files: Lexical and dense ranked JSONL files.
        output_dir: Directory receiving the union and annotation CSV files.
        target_name: Target resource identifier.
        seed: Seed controlling within-source candidate order.

    Returns:
        Summary containing output paths, checksums, and pair counts.
    """
    by_pair: dict[tuple[str, str], dict[str, object]] = {}
    for path in candidate_files:
        for row in _read_jsonl(path):
            if row.get("cohort") != "unlinked_sample":
                continue
            key = (str(row["subject_iri"]), str(row["target_iri"]))
            merged = by_pair.setdefault(
                key,
                {
                    "candidate_id": hashlib.sha256("\0".join(key).encode()).hexdigest()[:16],
                    "subject_iri": row["subject_iri"],
                    "subject_label": row["subject_label"],
                    "target_iri": row["target_iri"],
                    "target_label": row["target_label"],
                    "target_kind": row["target_kind"],
                    "suggested_relation": row["suggested_relation"],
                    "retrieval": {},
                },
            )
            merged["retrieval"][str(row["generator"])] = {
                "rank": row["rank"],
                "score": row["score"],
                "source_file": str(path),
            }
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in by_pair.values():
        grouped[str(row["subject_iri"])].append(row)
    rng = random.Random(seed)
    ordered: list[dict[str, object]] = []
    for subject_iri in sorted(grouped):
        candidates = sorted(grouped[subject_iri], key=lambda row: str(row["candidate_id"]))
        rng.shuffle(candidates)
        ordered.extend(candidates)
    output_dir.mkdir(parents=True, exist_ok=True)
    union_file = output_dir / f"{target_name}_candidate_union.jsonl"
    _write_jsonl(ordered, union_file)
    review_files = []
    review_row_counts = {}
    for annotator in ("a", "b"):
        review_file = output_dir / f"{target_name}_blind_review_annotator_{annotator}.csv"
        review_row_counts[annotator] = _write_blind_review(
            ordered,
            review_file,
            target_name,
        )
        review_files.append(review_file)
    return {
        "target": target_name,
        "source_count": len(grouped),
        "candidate_pair_count": len(ordered),
        "candidate_union": {"path": str(union_file), "sha256": _sha256(union_file)},
        "review_files": [
            {
                "path": str(path),
                "sha256": _sha256(path),
                "row_count": review_row_counts[path.stem.rsplit("_", 1)[-1]],
            }
            for path in review_files
        ],
        "seed": seed,
    }


def _source_record(term: Term, graph, cohort: str) -> dict[str, object]:
    """Serialize one FAO source term with reproducible sampling strata."""
    types = {str(value) for value in graph.objects(URIRef(term.iri), RDF.type)}
    food_class = next((label for iri, label in FOOD_CLASSES.items() if iri in types), "food")
    normalized = normalize_label(" ".join(term.searchable_labels()))
    preparation = next((marker for marker in PREPARATION_MARKERS if marker in normalized.split()), "other")
    token_count = len(normalize_label(term.label).split())
    length_bucket = "short" if token_count <= 2 else "medium" if token_count <= 4 else "long"
    stratum = "|".join((food_class, preparation, length_bucket, "aliases" if term.aliases else "no_aliases"))
    return {
        "subject_iri": term.iri,
        "subject_label": term.label,
        "subject_kind": term.kind,
        "aliases": list(term.aliases),
        "cohort": cohort,
        "food_class": food_class,
        "preparation_state": preparation,
        "label_length_bucket": length_bucket,
        "has_aliases": bool(term.aliases),
        "stratum": stratum,
    }


def _stratified_sample(records: dict[str, dict[str, object]], sample_size: int, seed: int) -> list[str]:
    """Allocate a proportional seeded sample using largest remainders."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for iri, record in records.items():
        grouped[str(record["stratum"])].append(iri)
    population = len(records)
    quotas = {key: sample_size * len(values) / population for key, values in grouped.items()}
    allocations = {key: min(len(grouped[key]), int(value)) for key, value in quotas.items()}
    remaining = sample_size - sum(allocations.values())
    order = sorted(grouped, key=lambda key: (-(quotas[key] - int(quotas[key])), key))
    while remaining:
        progressed = False
        for key in order:
            if allocations[key] < len(grouped[key]):
                allocations[key] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            raise RuntimeError("Could not complete stratified sample allocation")
    rng = random.Random(seed)
    selected = []
    for key in sorted(grouped):
        values = sorted(grouped[key])
        selected.extend(rng.sample(values, allocations[key]))
    return sorted(selected)


def _accepted_subjects(path: Path) -> set[str]:
    """Read subjects having at least one accepted row in a reviewed CSV."""
    return set(_accepted_pairs(path))


def _accepted_pairs(path: Path) -> dict[str, set[str]]:
    """Read accepted source-target pairs grouped by source IRI."""
    pairs: dict[str, set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("status", "").strip().lower() == "accepted":
                pairs[row["subject_iri"].strip()].add(row["target_iri"].strip())
    return dict(pairs)


def _source_labels(source: dict[str, object]) -> tuple[str, ...]:
    """Return unique source labels and aliases from a sample record."""
    return tuple(dict.fromkeys((str(source["subject_label"]), *(str(value) for value in source.get("aliases", [])))))


def _record_text(source: dict[str, object]) -> str:
    """Serialize a source record for dense retrieval."""
    labels = _source_labels(source)
    return labels[0] + ("; synonyms: " + "; ".join(labels[1:]) if len(labels) > 1 else "")


def _term_text(term: Term) -> str:
    """Serialize a target term for dense retrieval."""
    labels = term.searchable_labels()
    return labels[0] + ("; synonyms: " + "; ".join(labels[1:]) if len(labels) > 1 else "")


def _candidate_row(source: dict[str, object], target: Term, target_name: str, generator: str, score: float) -> dict[str, object]:
    """Create one common-schema end-to-end candidate row."""
    relation = (
        "rdf:type"
        if target_name in {"foodon", "chebi", "ncit"}
        else "skos:closeMatch"
    )
    return {
        **source,
        "target": target_name,
        "target_iri": target.iri,
        "target_label": target.label,
        "target_kind": target.kind,
        "score": round(float(score), 6),
        "generator": generator,
        "suggested_relation": relation,
        "match_relation": relation,
    }


def _candidate_rankings(path: Path) -> dict[str, list[str]]:
    """Load target IRIs in rank order for every source."""
    grouped: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for row in _read_jsonl(path):
        grouped[str(row["subject_iri"])].append(
            (int(row["rank"]), str(row["target_iri"]))
        )
    return {iri: [target for _, target in sorted(values)] for iri, values in grouped.items()}


def _union_rankings(rankings: Iterable[dict[str, list[str]]], limit: int) -> dict[str, list[str]]:
    """Fuse rankings by best rank, then retain a deterministic top-k list."""
    scores: dict[str, dict[str, int]] = defaultdict(dict)
    for ranking in rankings:
        for source, targets in ranking.items():
            for rank, target in enumerate(targets, start=1):
                scores[source][target] = min(rank, scores[source].get(target, rank))
    return {
        source: [target for target, _ in sorted(values.items(), key=lambda item: (item[1], item[0]))[:limit]]
        for source, values in scores.items()
    }


def _recall_metrics(ranking: dict[str, list[str]], gold: dict[str, set[str]], controls: list[str], ranks: tuple[int, ...]) -> dict[str, object]:
    """Compute source-level Recall@k and MRR for known-positive controls."""
    hits = {rank: 0 for rank in ranks}
    reciprocal_ranks = []
    for source in controls:
        targets = ranking.get(source, [])
        first = next((index for index, target in enumerate(targets, start=1) if target in gold[source]), None)
        reciprocal_ranks.append(0.0 if first is None else 1.0 / first)
        for rank in ranks:
            hits[rank] += int(first is not None and first <= rank)
    return {
        "control_subject_count": len(controls),
        **{f"recall_at_{rank}": round(hits[rank] / len(controls), 6) for rank in sorted(ranks)},
        "mrr": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 6),
        "missed_subjects": [
            source for source in controls if not set(ranking.get(source, [])) & gold[source]
        ],
    }


def _write_blind_review(
    rows: list[dict[str, object]],
    path: Path,
    target_name: str,
) -> int:
    """Write one pair-level annotation sheet without retrieval evidence.

    Role:
        Present one source-target candidate per row using the same review
        structure as the original agreement study. Existing pair-level
        decisions are retained, and the former source-level review format is
        migrated without losing accepted, rejected, or external targets.

    Args:
        rows: Method-blind candidate-union rows in deterministic order.
        path: Review CSV to create or update.
        target_name: Target resource name used in the task label.

    Returns:
        Number of pair-level review rows written.
    """
    fields = (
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
    decisions, external_rows = _load_existing_blind_review(path)
    task = f"{'FoodKG' if target_name == 'foodkg' else 'FoodOn'} foods end-to-end"
    output_rows = []
    candidate_pairs = set()
    for row in rows:
        key = (str(row["subject_iri"]), str(row["target_iri"]))
        candidate_pairs.add(key)
        decision = decisions.get(key, {})
        output_rows.append(
            {
                "item_id": row["candidate_id"],
                "task": task,
                "subject_iri": row["subject_iri"],
                "subject_label": row["subject_label"],
                "subject_kind": "food",
                "target_iri": row["target_iri"],
                "target_label": row["target_label"],
                "annotator_status": decision.get("status", ""),
                "annotator_relation": decision.get("relation", ""),
                "annotator_note": decision.get("note", ""),
            }
        )
    for key, row in sorted(external_rows.items()):
        if key not in candidate_pairs:
            external_row = {**row, "task": row.get("task") or task}
            if not str(external_row.get("item_id", "")).strip():
                external_row["item_id"] = hashlib.sha256(
                    "\0".join(key).encode()
                ).hexdigest()[:16]
            output_rows.append(external_row)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    return len(output_rows)


def _load_existing_blind_review(
    path: Path,
) -> tuple[
    dict[tuple[str, str], dict[str, str]],
    dict[tuple[str, str], dict[str, str]],
]:
    """Load pair decisions or migrate the former source-level review schema.

    Args:
        path: Existing review CSV, or a path that does not yet exist.

    Returns:
        Pair decisions keyed by source and target IRI, followed by accepted
        external-target rows that are absent from the candidate union.
    """
    if not path.exists():
        return {}, {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        existing = list(reader)
    if "annotator_status" in fields:
        decisions = {
            (row["subject_iri"].strip(), row["target_iri"].strip()): {
                "status": row.get("annotator_status", "").strip(),
                "relation": row.get("annotator_relation", "").strip(),
                "note": row.get("annotator_note", "").strip(),
            }
            for row in existing
        }
        external = {
            (row["subject_iri"].strip(), row["target_iri"].strip()): row
            for row in existing
            if row.get("annotator_status", "").strip() == "accepted"
        }
        return decisions, external
    if "subject_outcome" not in fields:
        raise ValueError(f"Unsupported review schema: {path}")
    return _migrate_source_level_review(existing, path)


def _migrate_source_level_review(
    rows: list[dict[str, str]],
    path: Path,
) -> tuple[
    dict[tuple[str, str], dict[str, str]],
    dict[tuple[str, str], dict[str, str]],
]:
    """Convert one-row-per-source decisions into pair-level decisions.

    Args:
        rows: Existing source-level review records.
        path: Source file used in validation error messages.

    Returns:
        Candidate-pair decisions and accepted external-target rows.
    """
    decisions = {}
    external_rows = {}
    for row in rows:
        subject = row["subject_iri"].strip()
        candidate_ids = row.get("candidate_ids", "").split(" || ")
        target_iris = row.get("candidate_iris", "").split(" || ")
        target_labels = row.get("candidate_labels", "").split(" || ")
        if not (len(candidate_ids) == len(target_iris) == len(target_labels)):
            raise ValueError(f"Misaligned candidate columns in {path}: {subject}")
        outcome = row.get("subject_outcome", "").strip()
        selected = {
            value.strip()
            for value in row.get("selected_candidate_ids", "").split(" || ")
            if value.strip()
        }
        if outcome == "accepted_candidate" and not selected:
            raise ValueError(f"Accepted source has no selected target in {path}: {subject}")
        unknown = selected - set(candidate_ids)
        if unknown:
            raise ValueError(f"Unknown selected candidate IDs in {path}: {sorted(unknown)}")
        for candidate_id, target_iri, target_label in zip(
            candidate_ids,
            target_iris,
            target_labels,
        ):
            key = (subject, target_iri)
            if outcome == "pending":
                decisions[key] = {"status": "", "relation": "", "note": ""}
            elif candidate_id in selected:
                decisions[key] = {
                    "status": "accepted",
                    "relation": row.get("final_relation", "").strip(),
                    "note": row.get("annotator_note", "").strip(),
                }
            else:
                decisions[key] = {
                    "status": "rejected",
                    "relation": "",
                    "note": row.get("annotator_note", "").strip(),
                }
        external_iri = row.get("external_target_iri", "").strip()
        if outcome == "missing_candidate":
            if not external_iri or not row.get("external_target_label", "").strip():
                raise ValueError(f"Missing external target in {path}: {subject}")
            key = (subject, external_iri)
            external_rows[key] = {
                "item_id": hashlib.sha256("\0".join(key).encode()).hexdigest()[:16],
                "task": "",
                "subject_iri": subject,
                "subject_label": row["subject_label"],
                "subject_kind": "food",
                "target_iri": external_iri,
                "target_label": row["external_target_label"].strip(),
                "annotator_status": "accepted",
                "annotator_relation": row.get("final_relation", "").strip(),
                "annotator_note": row.get("annotator_note", "").strip(),
            }
    return decisions, external_rows


def _load_dense_checkpoint(path: Path, metadata: dict[str, object], source_count: int) -> tuple[int, list[list[tuple[float, str, str, str]]]]:
    """Load a compatible dense-retrieval checkpoint or initialize heaps."""
    if not path.exists():
        return 0, [[] for _ in range(source_count)]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("metadata") != metadata:
        raise ValueError(f"Dense checkpoint metadata differs: {path}")
    heaps = [[tuple(item) for item in values] for values in payload["heaps"]]
    if len(heaps) != source_count:
        raise ValueError("Dense checkpoint source count differs")
    for heap in heaps:
        heapq.heapify(heap)
    return int(payload["next_offset"]), heaps


def _write_dense_checkpoint(path: Path, metadata: dict[str, object], next_offset: int, heaps: list[list[tuple[float, str, str, str]]]) -> None:
    """Atomically persist bounded dense-retrieval state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps({"metadata": metadata, "next_offset": next_offset, "heaps": heaps}, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _retrieval_summary(source_file: Path, output_file: Path, target_name: str, generator: str, sources: list[dict[str, object]], targets: list[Term], rows: list[dict[str, object]], limit: int) -> dict[str, object]:
    """Build a common provenance summary for one retrieval run."""
    return {
        "source_file": str(source_file),
        "source_sha256": _sha256(source_file),
        "output_file": str(output_file),
        "output_sha256": _sha256(output_file),
        "target": target_name,
        "generator": generator,
        "source_count": len(sources),
        "target_count": len(targets),
        "candidate_count": len(rows),
        "limit": limit,
    }


def _stratum_counts(records: Iterable[dict[str, object]]) -> dict[str, int]:
    """Count source records by composite sampling stratum."""
    return dict(sorted(Counter(str(row["stratum"]) for row in records).items()))


def _terms_fingerprint(terms: list[Term]) -> str:
    """Hash target identity and lexical content without writing embeddings."""
    digest = hashlib.sha256()
    for term in terms:
        digest.update("\0".join((term.iri, term.label, term.kind, *term.aliases)).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read non-empty JSON objects from a JSON Lines file."""
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_jsonl(rows: Iterable[dict[str, object]], path: Path) -> None:
    """Write dictionaries as deterministic JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(value: dict[str, object], path: Path) -> None:
    """Write an indented deterministic JSON document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    """Return the SHA-256 digest of a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _emit(progress: ProgressCallback | None, event: dict[str, object]) -> None:
    """Forward a progress event when a callback is configured."""
    if progress is not None:
        progress(event)
