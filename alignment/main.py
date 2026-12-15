import argparse
import json
import os
import sys
from pathlib import Path

from alignment.context.baselines import (
    EMBEDDING_OBJECTIVES,
    rerank_with_embeddings,
    rerank_with_llm,
    rescore_context_anchor_file,
    rescore_embedding_file,
    tune_embedding_parameters,
)
from alignment.context.agreement import build_agreement_sample
from alignment.context.agreement_evaluation import (
    build_adjudicated_gold,
    carry_forward_adjudications,
    evaluate_agreement,
)
from alignment.context.ambiguity import (
    evaluate_ambiguity_effect,
    summarize_ambiguity_reports,
)
from alignment.context.benchmark import run_benchmark
from alignment.context.error_analysis import analyze_method_errors
from alignment.context.evaluation import evaluate_ranking
from alignment.context.result_release import (
    freeze_alignment_results,
    verify_alignment_result_release,
)
from alignment.context.profiles import (
    ContextProfile,
    build_target_profiles,
    build_term_profiles,
    build_tsotsa_profiles,
)
from alignment.context.reranker import rerank_candidates, rescore_candidates
from alignment.context.splits import build_evaluation_split, load_split_subjects
from alignment.context.tuning import SUPPORTED_OBJECTIVES, tune_context_parameters
from alignment.services.candidates import generate_lexical_candidates, write_candidates
from alignment.services.end_to_end import (
    build_blind_review_files,
    build_fao_food_sample,
    build_split_source_sample,
    evaluate_candidate_recall,
    merge_candidate_rankings,
    retrieve_dense_candidates,
    retrieve_lexical_candidates,
)
from alignment.services.end_to_end_evaluation import evaluate_end_to_end_annotations
from alignment.services.established_matchers import prepare_established_matcher_proxy
from alignment.services.matcher_audit import (
    build_matcher_audit_gold,
    evaluate_matcher_output_audit,
    freeze_matcher_output_review,
    prepare_matcher_output_audit,
    rescore_matcher_output_audit,
)
from alignment.services.rq1_coverage import evaluate_rq1_coverage
from alignment.kg.chebi import (
    build_chebi_terms_snapshot,
    extract_chebi_terms,
    fetch_chebi_ontology,
    inspect_chebi_ontology,
)
from alignment.core.config import AlignmentSettings, get_settings
from alignment.kg.fdc import build_fdc_nutrients_csv, extract_fdc_nutrient_terms
from alignment.kg.foodkg import (
    extract_foodkg_terms,
    fetch_foodkg_context_snapshot,
    fetch_foodkg_terms_snapshot,
    inspect_foodkg_repo,
)
from alignment.kg.foodon import extract_foodon_terms
from alignment.kg.ncit import (
    build_ncit_terms_snapshot,
    extract_ncit_terms,
    fetch_ncit_ontology,
    inspect_ncit_ontology,
)
from alignment.kg.obo_context import build_obo_context_snapshot
from alignment.services.review import (
    apply_label_review_csv,
    export_reviewed_mappings,
    paired_reviewed_path,
    validate_review_csv,
    write_label_review_csv,
    write_review_csv,
)
from alignment.kg.tsotsa import extract_fao_food_terms, extract_tsotsa_terms
from alignment.utils.terms import Term


def _add_baseline_candidate_arguments(parser: argparse.ArgumentParser) -> None:
    """Add common fixed-candidate arguments to learned baselines.

    Args:
        parser: Embedding or LLM baseline subparser to configure.

    Returns:
        None. The parser is modified in place.
    """
    parser.add_argument("--input", required=True, help="Immutable candidate JSONL")
    parser.add_argument("--output", required=True, help="Ranked output JSONL")
    parser.add_argument(
        "--target",
        required=True,
        choices=["foodon", "fdc", "foodkg", "chebi", "ncit"],
        help="External target represented by the candidate file",
    )


def _add_end_to_end_retrieval_arguments(parser: argparse.ArgumentParser) -> None:
    """Add common complete-snapshot retrieval arguments.

    Role:
        Keep lexical and dense end-to-end retrieval commands on the same
        source population, target-kind filter, and top-k depth.

    Args:
        parser: Lexical or dense end-to-end subparser to configure.

    Returns:
        None. The parser is modified in place.
    """
    parser.add_argument(
        "--source",
        default="data/end_to_end/fao_food_sample.jsonl",
        help="Frozen source sample JSONL.",
    )
    parser.add_argument(
        "--target",
        required=True,
        choices=["foodon", "foodkg", "fdc", "chebi", "ncit"],
    )
    parser.add_argument(
        "--target-kind",
        action="append",
        required=True,
        help="Target kind to search, normally class for FoodOn or recipe for FoodKG.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=10)


def build_parser() -> argparse.ArgumentParser:
    """Build the alignment command-line parser.

    Role:
        Define the top-level CLI and all subcommands used to inspect sources,
        fetch target vocabularies, generate candidates, prepare review files,
        apply review decisions, validate mappings, and export RDF alignments.

    Args:
        None.

    Returns:
        A configured ``argparse.ArgumentParser`` instance ready to parse CLI
        arguments.
    """
    parser = argparse.ArgumentParser(description="TSOTSA graph alignment utilities")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("config", help="Print resolved runtime configuration")
    subparsers.add_parser("stats", help="Print local source and target term counts")
    subparsers.add_parser("inspect-foodkg", help="Inspect the local FoodKG repository")
    subparsers.add_parser("inspect-chebi", help="Inspect the local ChEBI ontology")
    subparsers.add_parser("inspect-ncit", help="Inspect the local NCIT ontology")

    fetch_chebi_parser = subparsers.add_parser(
        "fetch-chebi",
        help="Download or copy the ChEBI OWL ontology into the local module cache",
    )
    fetch_chebi_parser.add_argument(
        "--source",
        default=None,
        help="ChEBI OWL URL or local OWL file. Defaults to ALIGNMENT_CHEBI_DOWNLOAD_URL.",
    )
    fetch_chebi_parser.add_argument(
        "--output",
        default=None,
        help="Output OWL file. Defaults to ALIGNMENT_CHEBI_ONTOLOGY_FILE.",
    )
    fetch_chebi_parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP timeout in seconds when --source is a URL.",
    )
    fetch_chebi_parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable progress messages on stderr.",
    )

    build_chebi_terms_parser = subparsers.add_parser(
        "build-chebi-terms",
        help="Extract compact ChEBI terms from the local OWL file",
    )
    build_chebi_terms_parser.add_argument(
        "--input",
        default=None,
        help="Input ChEBI OWL file. Defaults to ALIGNMENT_CHEBI_ONTOLOGY_FILE.",
    )
    build_chebi_terms_parser.add_argument(
        "--output",
        default=None,
        help="Output JSONL snapshot. Defaults to ALIGNMENT_CHEBI_TERMS_FILE.",
    )

    fetch_ncit_parser = subparsers.add_parser(
        "fetch-ncit",
        help="Download or copy the NCIT OWL ontology into the local module cache",
    )
    fetch_ncit_parser.add_argument(
        "--source",
        default=None,
        help="NCIT OWL URL or local OWL file. Defaults to ALIGNMENT_NCIT_DOWNLOAD_URL.",
    )
    fetch_ncit_parser.add_argument(
        "--output",
        default=None,
        help="Output OWL file. Defaults to ALIGNMENT_NCIT_ONTOLOGY_FILE.",
    )
    fetch_ncit_parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP timeout in seconds when --source is a URL.",
    )
    fetch_ncit_parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable progress messages on stderr.",
    )

    build_ncit_terms_parser = subparsers.add_parser(
        "build-ncit-terms",
        help="Extract compact NCIT terms from the local OWL file",
    )
    build_ncit_terms_parser.add_argument(
        "--input",
        default=None,
        help="Input NCIT OWL file. Defaults to ALIGNMENT_NCIT_ONTOLOGY_FILE.",
    )
    build_ncit_terms_parser.add_argument(
        "--output",
        default=None,
        help="Output JSONL snapshot. Defaults to ALIGNMENT_NCIT_TERMS_FILE.",
    )

    for target_name in ("chebi", "ncit"):
        context_parser = subparsers.add_parser(
            f"build-{target_name}-context",
            help=f"Build a separate structural context snapshot for {target_name.upper()}",
        )
        context_parser.add_argument(
            "--candidates",
            action="append",
            required=True,
            help="Candidate JSONL selecting target classes. Repeat for multiple files.",
        )
        context_parser.add_argument(
            "--output",
            default=None,
            help=f"Output context JSONL. Defaults to ALIGNMENT_{target_name.upper()}_CONTEXT_FILE.",
        )

    fetch_fdc_parser = subparsers.add_parser(
        "fetch-fdc-nutrients",
        help="Build the local FDC nutrient CSV from a USDA FoodData Central CSV source",
    )
    fetch_fdc_parser.add_argument(
        "--source",
        default=None,
        help=(
            "FDC CSV ZIP URL, local ZIP file, extracted CSV directory, or nutrient.csv "
            "file. Defaults to ALIGNMENT_FDC_DOWNLOAD_SOURCE."
        ),
    )
    fetch_fdc_parser.add_argument(
        "--output",
        default=None,
        help="Output local nutrient CSV. Defaults to ALIGNMENT_FDC_NUTRIENTS_FILE.",
    )
    fetch_fdc_parser.add_argument(
        "--selection",
        default=None,
        help=(
            "Optional CSV selecting a subset of official nutrient IDs and local groups. "
            "By default, every official FDC nutrient is retained."
        ),
    )
    fetch_fdc_parser.add_argument(
        "--download-dir",
        default=None,
        help="Directory used when --source is an HTTP(S) URL.",
    )

    fetch_foodkg_parser = subparsers.add_parser(
        "fetch-foodkg-terms",
        help="Fetch FoodKG terms from a SPARQL endpoint into a local JSONL snapshot",
    )
    fetch_foodkg_parser.add_argument(
        "--endpoint",
        default=None,
        help="FoodKG SPARQL endpoint. Defaults to ALIGNMENT_FOODKG_ENDPOINT.",
    )
    fetch_foodkg_parser.add_argument(
        "--output",
        default=None,
        help="Output JSONL snapshot. Defaults to ALIGNMENT_FOODKG_TERMS_FILE.",
    )
    fetch_foodkg_parser.add_argument(
        "--page-size",
        type=int,
        default=1000,
        help="SPARQL page size used while fetching terms.",
    )
    fetch_foodkg_parser.add_argument(
        "--max-terms",
        type=int,
        default=0,
        help="Optional maximum number of distinct terms to keep. 0 means no limit.",
    )
    fetch_foodkg_parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP timeout in seconds for each SPARQL request.",
    )
    fetch_foodkg_parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=1,
        help=(
            "Write the output snapshot every N pages. "
            "Use 0 to write only at the end."
        ),
    )
    fetch_foodkg_parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable progress messages on stderr.",
    )

    fetch_foodkg_context_parser = subparsers.add_parser(
        "fetch-foodkg-context",
        help="Fetch a separate structural context snapshot for FoodKG candidates",
    )
    fetch_foodkg_context_parser.add_argument(
        "--candidates",
        action="append",
        required=True,
        help="Candidate JSONL selecting FoodKG targets. Repeat for multiple files.",
    )
    fetch_foodkg_context_parser.add_argument(
        "--output",
        default=None,
        help="Output JSONL. Defaults to ALIGNMENT_FOODKG_CONTEXT_FILE.",
    )
    fetch_foodkg_context_parser.add_argument("--endpoint", default=None)
    fetch_foodkg_context_parser.add_argument("--batch-size", type=int, default=25)
    fetch_foodkg_context_parser.add_argument("--timeout", type=int, default=60)
    fetch_foodkg_context_parser.add_argument("--retries", type=int, default=3)

    candidates_parser = subparsers.add_parser(
        "candidates",
        help="Generate lexical TSOTSA candidate mappings",
    )
    candidates_parser.add_argument(
        "--output",
        default="data/candidates/foodon_candidates.jsonl",
        help="JSONL file where candidate mappings are written",
    )
    candidates_parser.add_argument(
        "--target",
        choices=["foodon", "fdc", "foodkg", "chebi", "ncit"],
        default="foodon",
        help="Target vocabulary used for candidate generation",
    )
    candidates_parser.add_argument(
        "--min-score",
        type=int,
        default=90,
        help="Minimum fuzzy lexical score",
    )
    candidates_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum candidates per TSOTSA term",
    )
    candidates_parser.add_argument(
        "--kind",
        action="append",
        choices=["food", "ingredient", "component"],
        help="TSOTSA term kind to align. Repeat to select multiple kinds.",
    )
    candidates_parser.add_argument(
        "--target-kind",
        action="append",
        help="Target term kind to keep. Repeat to select multiple target kinds.",
    )
    candidates_parser.add_argument(
        "--progress-interval",
        type=int,
        default=100,
        help="Print candidate generation progress every N TSOTSA terms. 0 disables it.",
    )
    candidates_parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable progress messages on stderr.",
    )

    end_to_end_sample_parser = subparsers.add_parser(
        "end-to-end-sample",
        help="Freeze the FAO food sample and known-positive controls",
    )
    end_to_end_sample_parser.add_argument(
        "--gold",
        action="append",
        required=True,
        help="Reviewed food mapping CSV. Repeat for FoodOn and FoodKG.",
    )
    end_to_end_sample_parser.add_argument(
        "--output",
        default="data/end_to_end/fao_food_sample.jsonl",
    )
    end_to_end_sample_parser.add_argument(
        "--manifest",
        default="data/end_to_end/fao_food_sample.manifest.json",
    )
    end_to_end_sample_parser.add_argument("--sample-size", type=int, default=200)
    end_to_end_sample_parser.add_argument("--seed", type=int, default=42)

    split_source_parser = subparsers.add_parser(
        "end-to-end-split-sources",
        help="Freeze one evaluation split for complete-vocabulary retrieval",
    )
    split_source_parser.add_argument("--split", required=True)
    split_source_parser.add_argument(
        "--partition",
        choices=["development", "test"],
        default="test",
    )
    split_source_parser.add_argument("--output", required=True)

    end_to_end_lexical_parser = subparsers.add_parser(
        "end-to-end-lexical",
        help="Retrieve lexical top-k candidates from a complete target snapshot",
    )
    _add_end_to_end_retrieval_arguments(end_to_end_lexical_parser)

    end_to_end_dense_parser = subparsers.add_parser(
        "end-to-end-dense",
        help="Stream dense top-k retrieval over a complete target snapshot",
    )
    _add_end_to_end_retrieval_arguments(end_to_end_dense_parser)
    end_to_end_dense_parser.add_argument(
        "--model",
        default="intfloat/multilingual-e5-large",
    )
    end_to_end_dense_parser.add_argument(
        "--model-revision",
        default="3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
    )
    end_to_end_dense_parser.add_argument("--batch-size", type=int, default=512)
    end_to_end_dense_parser.add_argument("--device", default=None)
    end_to_end_dense_parser.add_argument("--checkpoint-interval", type=int, default=25)
    end_to_end_dense_parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading the pinned embedding model when absent locally.",
    )

    end_to_end_recall_parser = subparsers.add_parser(
        "end-to-end-recall",
        help="Evaluate Recall@k on known-positive controls",
    )
    end_to_end_recall_parser.add_argument("--input", action="append", required=True)
    end_to_end_recall_parser.add_argument("--gold", required=True)
    end_to_end_recall_parser.add_argument("--output", required=True)
    end_to_end_recall_parser.add_argument("--ranks", default="1,5,10")

    end_to_end_merge_parser = subparsers.add_parser(
        "end-to-end-merge",
        help="Fuse complete-vocabulary candidate rankings without label fitting",
    )
    end_to_end_merge_parser.add_argument("--input", action="append", required=True)
    end_to_end_merge_parser.add_argument("--output", required=True)
    end_to_end_merge_parser.add_argument("--limit", type=int, default=20)
    end_to_end_merge_parser.add_argument("--rrf-constant", type=int, default=60)

    end_to_end_review_parser = subparsers.add_parser(
        "end-to-end-review",
        help="Merge candidate generators and create two blind review sheets",
    )
    end_to_end_review_parser.add_argument("--input", action="append", required=True)
    end_to_end_review_parser.add_argument(
        "--target",
        required=True,
        choices=["foodon", "foodkg"],
    )
    end_to_end_review_parser.add_argument("--output-dir", required=True)
    end_to_end_review_parser.add_argument("--seed", type=int, default=42)

    end_to_end_evaluate_parser = subparsers.add_parser(
        "end-to-end-evaluate",
        help="Evaluate two blind end-to-end reviews and optional adjudication",
    )
    end_to_end_evaluate_parser.add_argument(
        "--target", required=True, choices=["foodon", "foodkg"]
    )
    end_to_end_evaluate_parser.add_argument("--candidate-union", required=True)
    end_to_end_evaluate_parser.add_argument("--annotator-a", required=True)
    end_to_end_evaluate_parser.add_argument("--annotator-b", required=True)
    end_to_end_evaluate_parser.add_argument("--output-dir", required=True)
    end_to_end_evaluate_parser.add_argument("--adjudication", default=None)
    end_to_end_evaluate_parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=10_000,
    )
    end_to_end_evaluate_parser.add_argument("--seed", type=int, default=42)

    rq1_parser = subparsers.add_parser(
        "rq1-coverage-evaluate",
        help="Evaluate FAO-food descriptive and external-link coverage for RQ1",
    )
    rq1_parser.add_argument("--graph", required=True, help="Frozen linked RDF graph")
    rq1_parser.add_argument("--graph-format", default="ttl")
    rq1_parser.add_argument("--output-dir", required=True)
    rq1_parser.add_argument(
        "--mapping",
        action="append",
        default=[],
        metavar="TARGET=CSV",
        help="Reviewed historical mapping CSV; repeat for FoodOn and FoodKG",
    )
    rq1_parser.add_argument(
        "--end-to-end-report",
        action="append",
        default=[],
        metavar="TARGET=JSON",
        help="Optional adjudicated end-to-end evaluation report",
    )

    ambiguity_parser = subparsers.add_parser(
        "ambiguity-evaluate",
        help="Compare label-only and contextual methods by lexical ambiguity",
    )
    ambiguity_parser.add_argument("--candidates", required=True)
    ambiguity_parser.add_argument("--baseline", required=True)
    ambiguity_parser.add_argument("--method", required=True)
    ambiguity_parser.add_argument("--gold", required=True)
    ambiguity_parser.add_argument("--split", required=True)
    ambiguity_parser.add_argument("--output-dir", required=True)
    ambiguity_parser.add_argument("--partition", default="test")
    ambiguity_parser.add_argument("--task-name", default="alignment")
    ambiguity_parser.add_argument(
        "--lexical-margin-threshold",
        type=float,
        default=0.0,
        help="Top-two lexical score gap defining ambiguity; zero means a tie",
    )
    ambiguity_parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    ambiguity_parser.add_argument("--seed", type=int, default=42)

    ambiguity_summary_parser = subparsers.add_parser(
        "ambiguity-summarize",
        help="Aggregate immutable task-level ambiguity reports",
    )
    ambiguity_summary_parser.add_argument(
        "--report",
        action="append",
        required=True,
        help="Task-level ambiguity-evaluation.json; repeat for each task",
    )
    ambiguity_summary_parser.add_argument("--output-dir", required=True)

    established_proxy_parser = subparsers.add_parser(
        "established-proxy-prepare",
        help="Prepare a reversible class proxy for established matchers",
    )
    established_proxy_parser.add_argument("--graph", required=True)
    established_proxy_parser.add_argument("--graph-format", default="ttl")
    established_proxy_parser.add_argument("--target-terms", required=True)
    established_proxy_parser.add_argument("--target-kind", required=True)
    established_proxy_parser.add_argument("--gold", required=True)
    established_proxy_parser.add_argument("--split", required=True)
    established_proxy_parser.add_argument("--partition", default="test")
    established_proxy_parser.add_argument("--output-dir", required=True)

    matcher_audit_parser = subparsers.add_parser(
        "matcher-audit-prepare",
        help="Create blind reviews only for previously unjudged matcher outputs",
    )
    matcher_audit_parser.add_argument("--source", required=True)
    matcher_audit_parser.add_argument("--target-terms", required=True)
    matcher_audit_parser.add_argument("--target-context", default=None)
    matcher_audit_parser.add_argument("--gold", required=True)
    matcher_audit_parser.add_argument(
        "--prediction",
        action="append",
        required=True,
        metavar="SYSTEM=JSONL",
    )
    matcher_audit_parser.add_argument("--output-dir", required=True)
    matcher_audit_parser.add_argument("--depth", type=int, default=1)
    matcher_audit_parser.add_argument("--seed", type=int, default=42)

    matcher_audit_freeze_parser = subparsers.add_parser(
        "matcher-audit-freeze",
        help="Validate and checksum one completed matcher-output review",
    )
    matcher_audit_freeze_parser.add_argument("--manifest", required=True)
    matcher_audit_freeze_parser.add_argument("--review", required=True)
    matcher_audit_freeze_parser.add_argument("--annotator", required=True)
    matcher_audit_freeze_parser.add_argument("--output", required=True)

    matcher_audit_evaluate_parser = subparsers.add_parser(
        "matcher-audit-evaluate",
        help="Evaluate two frozen matcher-output reviews",
    )
    matcher_audit_evaluate_parser.add_argument("--manifest", required=True)
    matcher_audit_evaluate_parser.add_argument("--annotator-a", required=True)
    matcher_audit_evaluate_parser.add_argument("--annotator-b", required=True)
    matcher_audit_evaluate_parser.add_argument("--output-dir", required=True)
    matcher_audit_evaluate_parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=10_000,
    )
    matcher_audit_evaluate_parser.add_argument("--seed", type=int, default=42)

    matcher_audit_gold_parser = subparsers.add_parser(
        "matcher-audit-build-gold",
        help="Build an extended gold after independent audit adjudication",
    )
    matcher_audit_gold_parser.add_argument("--manifest", required=True)
    matcher_audit_gold_parser.add_argument("--historical-gold", required=True)
    matcher_audit_gold_parser.add_argument("--annotator-a", required=True)
    matcher_audit_gold_parser.add_argument("--annotator-b", required=True)
    matcher_audit_gold_parser.add_argument("--adjudication", required=True)
    matcher_audit_gold_parser.add_argument("--output", required=True)

    matcher_audit_rescore_parser = subparsers.add_parser(
        "matcher-audit-rescore",
        help="Rescore every pooled matcher against the extended gold",
    )
    matcher_audit_rescore_parser.add_argument("--manifest", required=True)
    matcher_audit_rescore_parser.add_argument("--gold", required=True)
    matcher_audit_rescore_parser.add_argument("--output-dir", required=True)
    matcher_audit_rescore_parser.add_argument(
        "--proposed-system",
        default="proposed-context",
    )

    review_parser = subparsers.add_parser(
        "review",
        help="Create an editable CSV review file from candidate mappings",
    )
    review_parser.add_argument(
        "--input",
        default="data/candidates/foodon_candidates.jsonl",
        help="Input candidate JSONL file",
    )
    review_parser.add_argument(
        "--output",
        default="data/not_reviewed/foodon/foodon_review.csv",
        help="Archival CSV below data/not_reviewed",
    )
    review_parser.add_argument(
        "--reviewed-output",
        default=None,
        help=(
            "Editable CSV path. Defaults to the matching path below "
            "data/reviewed."
        ),
    )

    review_labels_parser = subparsers.add_parser(
        "review-labels",
        help="Create a compact CSV review grouped by source label and target IRI",
    )
    review_labels_parser.add_argument(
        "--input",
        required=True,
        help="Input detailed review CSV file",
    )
    review_labels_parser.add_argument(
        "--output",
        required=True,
        help="Archival compact CSV below data/not_reviewed",
    )
    review_labels_parser.add_argument(
        "--reviewed-output",
        default=None,
        help=(
            "Editable compact CSV path. Defaults to the matching path below "
            "data/reviewed."
        ),
    )

    apply_label_review_parser = subparsers.add_parser(
        "apply-label-review",
        help="Apply compact label-level review decisions to a detailed review CSV",
    )
    apply_label_review_parser.add_argument(
        "--input",
        required=True,
        help="Input detailed review CSV file",
    )
    apply_label_review_parser.add_argument(
        "--labels",
        required=True,
        help="Input compact label-level review CSV file",
    )
    apply_label_review_parser.add_argument(
        "--output",
        required=True,
        help="Output detailed review CSV with propagated decisions",
    )

    export_parser = subparsers.add_parser(
        "export",
        help="Export accepted review rows as RDF mapping triples",
    )
    export_parser.add_argument(
        "--input",
        default="data/reviewed/foodon/foodon_review.csv",
        help="Input reviewed CSV file",
    )
    export_parser.add_argument(
        "--output",
        default="mappings/foodon_mappings.ttl",
        help="Output Turtle mapping file",
    )

    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate reviewed mapping CSV before RDF export",
    )
    validate_parser.add_argument(
        "--input",
        default="data/reviewed/foodon/foodon_review.csv",
        help="Input reviewed CSV file",
    )

    context_parser = subparsers.add_parser(
        "context-rerank",
        help="Rerank existing lexical candidates with graph context",
    )
    context_parser.add_argument(
        "--input",
        required=True,
        help="Existing lexical candidate JSONL file",
    )
    context_parser.add_argument(
        "--output",
        required=True,
        help="Output JSONL file containing contextual scores and ranks",
    )
    context_parser.add_argument(
        "--target",
        required=True,
        choices=["foodon", "fdc", "foodkg", "chebi", "ncit"],
        help="External target represented by the candidate file",
    )
    context_parser.add_argument(
        "--lexical-weight",
        type=float,
        default=0.70,
        help="Weight of the existing lexical candidate score",
    )
    context_parser.add_argument(
        "--alias-weight",
        type=float,
        default=0.15,
        help="Weight of source-to-target label and synonym similarity",
    )
    context_parser.add_argument(
        "--context-weight",
        type=float,
        default=0.15,
        help="Weight of graph and metadata context compatibility",
    )
    context_parser.add_argument(
        "--accept-threshold",
        type=float,
        default=92.0,
        help="Minimum combined score for an automatic acceptance proposal",
    )
    context_parser.add_argument(
        "--min-margin",
        type=float,
        default=2.0,
        help="Minimum top-two score margin for automatic acceptance",
    )

    context_evaluate_parser = subparsers.add_parser(
        "context-evaluate",
        help="Evaluate contextual rankings against a reviewed CSV",
    )
    context_evaluate_parser.add_argument(
        "--input",
        required=True,
        help="Context-aware candidate JSONL produced by context-rerank",
    )
    context_evaluate_parser.add_argument(
        "--gold",
        required=True,
        help="Detailed human-reviewed CSV used as evaluation reference",
    )
    context_evaluate_parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON evaluation report",
    )
    context_evaluate_parser.add_argument(
        "--split",
        default=None,
        help="Optional context-split JSON manifest",
    )
    context_evaluate_parser.add_argument(
        "--partition",
        choices=["development", "test"],
        default="test",
        help="Split partition to evaluate when --split is provided",
    )

    context_split_parser = subparsers.add_parser(
        "context-split",
        help="Create a leakage-safe development/test split from reviewed data",
    )
    context_split_parser.add_argument(
        "--gold",
        required=True,
        help="Detailed human-reviewed CSV",
    )
    context_split_parser.add_argument(
        "--output",
        required=True,
        help="Output JSON split manifest",
    )
    context_split_parser.add_argument(
        "--development-ratio",
        type=float,
        default=0.30,
        help="Fraction of normalized-label groups assigned to development",
    )
    context_split_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic split seed",
    )

    context_tune_parser = subparsers.add_parser(
        "context-tune",
        help="Tune context weights and thresholds on the development split",
    )
    context_tune_parser.add_argument("--input", required=True, help="Context feature JSONL")
    context_tune_parser.add_argument("--gold", required=True, help="Detailed reviewed CSV")
    context_tune_parser.add_argument("--split", required=True, help="Split JSON manifest")
    context_tune_parser.add_argument("--output", required=True, help="Output tuning JSON")
    context_tune_parser.add_argument(
        "--weight-step",
        type=float,
        default=0.10,
        help="Simplex grid increment for the three feature weights",
    )
    context_tune_parser.add_argument(
        "--accept-thresholds",
        default="88,90,92,94,96,98",
        help="Comma-separated automatic acceptance thresholds",
    )
    context_tune_parser.add_argument(
        "--margins",
        default="0,1,2,3,5",
        help="Comma-separated top-two score margins",
    )
    context_tune_parser.add_argument(
        "--objective",
        choices=sorted(SUPPORTED_OBJECTIVES),
        default="f1",
        help="Development metric optimized by grid search",
    )

    context_rescore_parser = subparsers.add_parser(
        "context-rescore",
        help="Apply selected parameters without rebuilding context profiles",
    )
    context_rescore_parser.add_argument("--input", required=True, help="Context feature JSONL")
    context_rescore_parser.add_argument("--output", required=True, help="Rescored JSONL")
    context_rescore_parser.add_argument("--lexical-weight", type=float, required=True)
    context_rescore_parser.add_argument("--alias-weight", type=float, required=True)
    context_rescore_parser.add_argument("--context-weight", type=float, required=True)
    context_rescore_parser.add_argument("--accept-threshold", type=float, required=True)
    context_rescore_parser.add_argument("--min-margin", type=float, required=True)

    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Run the fixed multi-task benchmark with confidence intervals",
    )
    benchmark_parser.add_argument(
        "--config",
        default="experiments/alignment-benchmark.json",
        help="Experiment manifest listing tasks, reviews, splits, and methods",
    )
    benchmark_parser.add_argument(
        "--output-dir",
        default="data/evaluation/benchmark",
        help="Directory receiving benchmark JSON, CSV, Markdown, and errors",
    )
    benchmark_parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
        help="Number of source-level bootstrap replicates",
    )
    benchmark_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic bootstrap seed",
    )

    error_analysis_parser = subparsers.add_parser(
        "error-analyze",
        help="Compare two ranked methods and export paired error transitions",
    )
    error_analysis_parser.add_argument(
        "--baseline", required=True, help="Reference ranked JSONL"
    )
    error_analysis_parser.add_argument(
        "--method", required=True, help="Compared ranked JSONL"
    )
    error_analysis_parser.add_argument(
        "--gold", required=True, help="Expert-reviewed gold CSV"
    )
    error_analysis_parser.add_argument(
        "--split", required=True, help="Deterministic split manifest"
    )
    error_analysis_parser.add_argument(
        "--partition", default="test", help="Split partition to analyze"
    )
    error_analysis_parser.add_argument(
        "--output-dir", required=True, help="Directory receiving analysis artifacts"
    )
    error_analysis_parser.add_argument("--task-name", default="alignment")
    error_analysis_parser.add_argument("--baseline-name", default="baseline")
    error_analysis_parser.add_argument("--method-name", default="method")

    results_freeze_parser = subparsers.add_parser(
        "results-freeze",
        help="Create an immutable checksummed release of alignment results",
    )
    results_freeze_parser.add_argument("--version", required=True)
    results_freeze_parser.add_argument(
        "--output-dir", default="results", help="Parent directory for result releases"
    )

    results_verify_parser = subparsers.add_parser(
        "results-verify",
        help="Verify every checksum in a frozen alignment-result release",
    )
    results_verify_parser.add_argument(
        "--release-dir", required=True, help="Frozen result release directory"
    )

    agreement_parser = subparsers.add_parser(
        "agreement-sample",
        help="Build a deterministic blinded sample for a second annotator",
    )
    agreement_parser.add_argument(
        "--config",
        default="experiments/agreement-sample.json",
        help="Task quotas and reviewed reference files",
    )
    agreement_parser.add_argument(
        "--output-dir",
        default="data/agreement",
        help="Directory receiving blinded samples and provenance",
    )
    agreement_parser.add_argument("--seed", type=int, default=42)

    agreement_evaluate_parser = subparsers.add_parser(
        "agreement-evaluate",
        help="Validate independent annotations and compute agreement statistics",
    )
    agreement_evaluate_parser.add_argument(
        "--config",
        default="experiments/agreement-sample.json",
        help="Task manifest used to construct the blinded sample",
    )
    agreement_evaluate_parser.add_argument(
        "--sample-dir",
        default="data/agreement/blind",
        help="Immutable blinded sample directory",
    )
    agreement_evaluate_parser.add_argument(
        "--annotations-dir",
        required=True,
        help="Directory containing completed second-annotator CSV files",
    )
    agreement_evaluate_parser.add_argument(
        "--output-dir",
        default="data/agreement/evaluation",
        help="Directory receiving agreement reports and disagreements",
    )
    agreement_evaluate_parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
        help="Number of stratified source-level bootstrap replicates",
    )
    agreement_evaluate_parser.add_argument("--seed", type=int, default=42)

    agreement_carry_parser = subparsers.add_parser(
        "agreement-carry-forward",
        help="Reuse adjudications only for strictly unchanged disagreements",
    )
    agreement_carry_parser.add_argument("--disagreements", required=True)
    agreement_carry_parser.add_argument("--previous", required=True)
    agreement_carry_parser.add_argument("--output", required=True)
    agreement_carry_parser.add_argument("--manifest", required=True)

    agreement_gold_parser = subparsers.add_parser(
        "agreement-build-gold",
        help="Build final gold files from completed expert adjudications",
    )
    agreement_gold_parser.add_argument(
        "--config",
        default="experiments/agreement-sample.json",
        help="Task manifest identifying the first-review files",
    )
    agreement_gold_parser.add_argument(
        "--adjudication",
        default="data/agreement/evaluation/adjudicated_disagreements.csv",
        help="Completed adjudication CSV",
    )
    agreement_gold_parser.add_argument(
        "--output-dir",
        default="data/gold",
        help="Directory receiving final gold CSV files and their manifest",
    )
    agreement_gold_parser.add_argument(
        "--approval",
        default=None,
        help="Optional expert approval JSON bound to the adjudication checksum",
    )

    embedding_parser = subparsers.add_parser(
        "embedding-rerank",
        help="Rerank a fixed candidate pool with a pinned embedding model",
    )
    _add_baseline_candidate_arguments(embedding_parser)
    embedding_parser.add_argument(
        "--model",
        default="intfloat/multilingual-e5-large",
        help="Hugging Face model identifier or local model directory",
    )
    embedding_parser.add_argument(
        "--model-revision",
        default="3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
        help="Immutable model commit or release identifier",
    )
    embedding_parser.add_argument("--batch-size", type=int, default=32)
    embedding_parser.add_argument("--accept-threshold", type=float, default=0.85)
    embedding_parser.add_argument("--min-margin", type=float, default=0.02)
    embedding_parser.add_argument("--query-prefix", default="query: ")
    embedding_parser.add_argument("--document-prefix", default="passage: ")
    embedding_parser.add_argument("--device", default=None)
    embedding_parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow Hugging Face downloads when the pinned model is not cached",
    )

    embedding_tune_parser = subparsers.add_parser(
        "embedding-tune",
        help="Tune embedding thresholds on the development partition",
    )
    embedding_tune_parser.add_argument("--input", required=True)
    embedding_tune_parser.add_argument("--gold", required=True)
    embedding_tune_parser.add_argument("--split", required=True)
    embedding_tune_parser.add_argument("--output", required=True)
    embedding_tune_parser.add_argument(
        "--accept-thresholds",
        default="0.70,0.75,0.80,0.85,0.90,0.95",
    )
    embedding_tune_parser.add_argument("--margins", default="0,0.01,0.02,0.05,0.10")
    embedding_tune_parser.add_argument(
        "--objective",
        choices=sorted(EMBEDDING_OBJECTIVES),
        default="f1",
    )

    embedding_rescore_parser = subparsers.add_parser(
        "embedding-rescore",
        help="Apply development-selected thresholds to embedding rankings",
    )
    embedding_rescore_parser.add_argument("--input", required=True)
    embedding_rescore_parser.add_argument("--output", required=True)
    embedding_rescore_parser.add_argument("--accept-threshold", type=float, required=True)
    embedding_rescore_parser.add_argument("--min-margin", type=float, required=True)

    llm_parser = subparsers.add_parser(
        "llm-rerank",
        help="Rerank a fixed candidate pool with an OpenAI-compatible LLM",
    )
    _add_baseline_candidate_arguments(llm_parser)
    llm_parser.add_argument(
        "--endpoint",
        default="http://localhost:8000/v1/chat/completions",
        help="OpenAI-compatible chat-completions endpoint",
    )
    llm_parser.add_argument("--model", required=True, help="Pinned server model identifier")
    llm_parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable containing an optional bearer token",
    )
    llm_parser.add_argument("--temperature", type=float, default=0.0)
    llm_parser.add_argument("--seed", type=int, default=42)
    llm_parser.add_argument("--timeout", type=int, default=120)
    llm_parser.add_argument("--max-retries", type=int, default=3)
    llm_parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Maximum generated tokens for one structured decision",
    )
    llm_parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Maximum concurrent requests to the inference server",
    )

    context_llm_parser = subparsers.add_parser(
        "llm-context-rerank",
        help="Rerank candidates with lexical and explicit graph context",
    )
    _add_baseline_candidate_arguments(context_llm_parser)
    context_llm_parser.add_argument(
        "--endpoint",
        default="http://localhost:8000/v1/chat/completions",
        help="OpenAI-compatible chat-completions endpoint",
    )
    context_llm_parser.add_argument(
        "--model", required=True, help="Pinned server model identifier"
    )
    context_llm_parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable containing an optional bearer token",
    )
    context_llm_parser.add_argument("--temperature", type=float, default=0.0)
    context_llm_parser.add_argument("--seed", type=int, default=42)
    context_llm_parser.add_argument("--timeout", type=int, default=120)
    context_llm_parser.add_argument("--max-retries", type=int, default=3)
    context_llm_parser.add_argument("--max-tokens", type=int, default=256)
    context_llm_parser.add_argument("--workers", type=int, default=1)
    context_llm_parser.add_argument(
        "--baseline-ranking",
        required=True,
        help="Label-and-alias LLM ranking used as the strong prior",
    )
    context_llm_parser.add_argument(
        "--exclude-facets",
        default="",
        help="Comma-separated graph facets withheld for an ablation",
    )
    context_llm_parser.add_argument(
        "--max-values-per-facet",
        type=int,
        default=12,
        help="Maximum graph values serialized for one facet",
    )
    context_llm_parser.add_argument(
        "--max-value-chars",
        type=int,
        default=240,
        help="Maximum characters serialized for one graph value",
    )

    llm_context_rescore_parser = subparsers.add_parser(
        "llm-context-rescore",
        help="Apply the fixed baseline-anchored context action policy",
    )
    llm_context_rescore_parser.add_argument("--input", required=True)
    llm_context_rescore_parser.add_argument("--output", required=True)
    return parser


def main() -> None:
    """Run the alignment command-line interface.

    Role:
        Parse command-line arguments, load runtime settings, dispatch the
        selected alignment command, and print JSON summaries for reproducible
        pipeline steps.

    Args:
        None.

    Returns:
        None. The function writes command output to stdout/stderr and exits
        with a non-zero status when validation fails or arguments are invalid.
    """
    parser = build_parser()
    args = parser.parse_args()
    settings = get_settings()

    if args.command in {None, "config"}:
        print(json.dumps(settings.redacted(), ensure_ascii=False, indent=2))
        return

    if args.command == "stats":
        tsotsa_terms = extract_tsotsa_terms(
            settings.tsotsa_graph_file,
            settings.tsotsa_graph_format,
        )
        foodon_terms = extract_foodon_terms(
            settings.foodon_ontology_file,
            settings.foodon_synonyms_file,
        )
        fdc_terms = extract_fdc_nutrient_terms(settings.fdc_nutrients_file)
        foodkg_terms = extract_foodkg_terms(
            settings.foodkg_repo,
            settings.foodkg_terms_file,
        )
        chebi_terms = (
            extract_chebi_terms(
                settings.chebi_ontology_file,
                settings.chebi_terms_file,
            )
            if settings.chebi_terms_file.exists() or settings.chebi_ontology_file.exists()
            else []
        )
        ncit_terms = (
            extract_ncit_terms(
                settings.ncit_ontology_file,
                settings.ncit_terms_file,
            )
            if settings.ncit_terms_file.exists() or settings.ncit_ontology_file.exists()
            else []
        )
        print(
            json.dumps(
                {
                    "tsotsa_terms": len(tsotsa_terms),
                    "foodon_terms": len(foodon_terms),
                    "fdc_terms": len(fdc_terms),
                    "foodkg_terms": len(foodkg_terms),
                    "chebi_terms": len(chebi_terms),
                    "ncit_terms": len(ncit_terms),
                    "tsotsa_by_kind": {
                        kind: sum(1 for term in tsotsa_terms if term.kind == kind)
                        for kind in sorted({term.kind for term in tsotsa_terms})
                    },
                    "foodon_ontology_file": str(settings.foodon_ontology_file),
                    "foodon_synonyms_file": str(settings.foodon_synonyms_file),
                    "fdc_nutrients_file": str(settings.fdc_nutrients_file),
                    "foodkg_repo": str(settings.foodkg_repo),
                    "foodkg_endpoint": settings.foodkg_endpoint,
                    "foodkg_terms_file": str(settings.foodkg_terms_file),
                    "foodkg_context_file": str(settings.foodkg_context_file),
                    "chebi_ontology_file": str(settings.chebi_ontology_file),
                    "chebi_terms_file": str(settings.chebi_terms_file),
                    "chebi_context_file": str(settings.chebi_context_file),
                    "ncit_ontology_file": str(settings.ncit_ontology_file),
                    "ncit_terms_file": str(settings.ncit_terms_file),
                    "ncit_context_file": str(settings.ncit_context_file),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.command == "end-to-end-sample":
        tsotsa_terms = extract_fao_food_terms(
            settings.tsotsa_graph_file,
            settings.tsotsa_graph_format,
        )
        summary = build_fao_food_sample(
            tsotsa_terms=tsotsa_terms,
            graph_file=settings.tsotsa_graph_file,
            graph_format=settings.tsotsa_graph_format,
            gold_files=tuple(Path(path) for path in args.gold),
            output_file=Path(args.output),
            manifest_file=Path(args.manifest),
            sample_size=args.sample_size,
            seed=args.seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "end-to-end-split-sources":
        summary = build_split_source_sample(
            tsotsa_terms=extract_tsotsa_terms(
                settings.tsotsa_graph_file,
                settings.tsotsa_graph_format,
            ),
            split_file=Path(args.split),
            output_file=Path(args.output),
            partition=args.partition,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command in {"end-to-end-lexical", "end-to-end-dense"}:
        target_terms = _load_end_to_end_target_terms(
            settings,
            args.target,
            set(args.target_kind),
        )
        if args.command == "end-to-end-lexical":
            summary = retrieve_lexical_candidates(
                source_file=Path(args.source),
                target_terms=target_terms,
                output_file=Path(args.output),
                target_name=args.target,
                limit=args.limit,
                progress=_print_end_to_end_progress,
            )
        else:
            summary = retrieve_dense_candidates(
                source_file=Path(args.source),
                target_terms=target_terms,
                output_file=Path(args.output),
                target_name=args.target,
                model_name=args.model,
                model_revision=args.model_revision,
                limit=args.limit,
                batch_size=args.batch_size,
                device=args.device,
                local_files_only=not args.allow_download,
                checkpoint_interval=args.checkpoint_interval,
                progress=_print_end_to_end_progress,
            )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "end-to-end-recall":
        ranks = tuple(
            dict.fromkeys(
                int(value.strip())
                for value in args.ranks.split(",")
                if value.strip()
            )
        )
        report = evaluate_candidate_recall(
            candidate_files=tuple(Path(path) for path in args.input),
            gold_file=Path(args.gold),
            output_file=Path(args.output),
            ranks=ranks,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    if args.command == "end-to-end-merge":
        summary = merge_candidate_rankings(
            candidate_files=tuple(Path(path) for path in args.input),
            output_file=Path(args.output),
            limit=args.limit,
            rrf_constant=args.rrf_constant,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "end-to-end-review":
        summary = build_blind_review_files(
            candidate_files=tuple(Path(path) for path in args.input),
            output_dir=Path(args.output_dir),
            target_name=args.target,
            seed=args.seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "end-to-end-evaluate":
        summary = evaluate_end_to_end_annotations(
            candidate_union_file=Path(args.candidate_union),
            annotator_a_file=Path(args.annotator_a),
            annotator_b_file=Path(args.annotator_b),
            output_dir=Path(args.output_dir),
            target_name=args.target,
            adjudication_file=(
                Path(args.adjudication) if args.adjudication else None
            ),
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "rq1-coverage-evaluate":
        summary = evaluate_rq1_coverage(
            graph_file=Path(args.graph),
            graph_format=args.graph_format,
            output_dir=Path(args.output_dir),
            mapping_files=_parse_named_paths(args.mapping),
            end_to_end_reports=_parse_named_paths(args.end_to_end_report),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "ambiguity-evaluate":
        summary = evaluate_ambiguity_effect(
            candidate_file=Path(args.candidates),
            baseline_file=Path(args.baseline),
            method_file=Path(args.method),
            gold_file=Path(args.gold),
            split_file=Path(args.split),
            output_dir=Path(args.output_dir),
            partition=args.partition,
            lexical_margin_threshold=args.lexical_margin_threshold,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
            task_name=args.task_name,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "ambiguity-summarize":
        summary = summarize_ambiguity_reports(
            report_files=[Path(path) for path in args.report],
            output_dir=Path(args.output_dir),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "established-proxy-prepare":
        summary = prepare_established_matcher_proxy(
            graph_file=Path(args.graph),
            graph_format=args.graph_format,
            target_terms_file=Path(args.target_terms),
            target_kind=args.target_kind,
            gold_file=Path(args.gold),
            split_file=Path(args.split),
            output_dir=Path(args.output_dir),
            partition=args.partition,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "matcher-audit-prepare":
        summary = prepare_matcher_output_audit(
            source_file=Path(args.source),
            target_terms_file=Path(args.target_terms),
            target_context_file=(
                Path(args.target_context) if args.target_context else None
            ),
            gold_file=Path(args.gold),
            prediction_files=_parse_named_paths(args.prediction),
            output_dir=Path(args.output_dir),
            depth=args.depth,
            seed=args.seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "matcher-audit-freeze":
        summary = freeze_matcher_output_review(
            manifest_file=Path(args.manifest),
            review_file=Path(args.review),
            annotator=args.annotator,
            output_file=Path(args.output),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "matcher-audit-evaluate":
        summary = evaluate_matcher_output_audit(
            manifest_file=Path(args.manifest),
            annotator_a_file=Path(args.annotator_a),
            annotator_b_file=Path(args.annotator_b),
            output_dir=Path(args.output_dir),
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "matcher-audit-build-gold":
        summary = build_matcher_audit_gold(
            manifest_file=Path(args.manifest),
            historical_gold_file=Path(args.historical_gold),
            annotator_a_file=Path(args.annotator_a),
            annotator_b_file=Path(args.annotator_b),
            adjudication_file=Path(args.adjudication),
            output_file=Path(args.output),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "matcher-audit-rescore":
        summary = rescore_matcher_output_audit(
            manifest_file=Path(args.manifest),
            extended_gold_file=Path(args.gold),
            output_dir=Path(args.output_dir),
            proposed_system=args.proposed_system,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "fetch-chebi":
        summary = fetch_chebi_ontology(
            source=args.source or settings.chebi_download_url,
            output_file=(
                Path(args.output)
                if args.output
                else settings.chebi_ontology_file
            ),
            timeout=args.timeout,
            progress=None if args.quiet else _print_chebi_progress,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "build-chebi-terms":
        summary = build_chebi_terms_snapshot(
            ontology_file=(
                Path(args.input)
                if args.input
                else settings.chebi_ontology_file
            ),
            output_file=(
                Path(args.output)
                if args.output
                else settings.chebi_terms_file
            ),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "inspect-chebi":
        print(
            json.dumps(
                inspect_chebi_ontology(settings.chebi_ontology_file),
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.command == "fetch-ncit":
        summary = fetch_ncit_ontology(
            source=args.source or settings.ncit_download_url,
            output_file=(
                Path(args.output)
                if args.output
                else settings.ncit_ontology_file
            ),
            timeout=args.timeout,
            progress=None if args.quiet else _print_ncit_progress,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "build-ncit-terms":
        summary = build_ncit_terms_snapshot(
            ontology_file=(
                Path(args.input)
                if args.input
                else settings.ncit_ontology_file
            ),
            output_file=(
                Path(args.output)
                if args.output
                else settings.ncit_terms_file
            ),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command in {"build-chebi-context", "build-ncit-context"}:
        target = args.command.removeprefix("build-").removesuffix("-context")
        if target == "chebi":
            ontology_file = settings.chebi_ontology_file
            terms_file = settings.chebi_terms_file
            default_output = settings.chebi_context_file
        else:
            ontology_file = settings.ncit_ontology_file
            terms_file = settings.ncit_terms_file
            default_output = settings.ncit_context_file
        summary = build_obo_context_snapshot(
            ontology_file=ontology_file,
            terms_file=terms_file,
            candidate_files=tuple(Path(path) for path in args.candidates),
            output_file=Path(args.output) if args.output else default_output,
            source=target,
            progress=_print_context_snapshot_progress,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "inspect-ncit":
        print(
            json.dumps(
                inspect_ncit_ontology(settings.ncit_ontology_file),
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.command == "fetch-foodkg-terms":
        summary = fetch_foodkg_terms_snapshot(
            endpoint=args.endpoint or settings.foodkg_endpoint,
            output_file=(
                Path(args.output)
                if args.output
                else settings.foodkg_terms_file
            ),
            page_size=args.page_size,
            max_terms=args.max_terms,
            timeout=args.timeout,
            checkpoint_interval=args.checkpoint_interval,
            progress=None if args.quiet else _print_foodkg_progress,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "fetch-foodkg-context":
        summary = fetch_foodkg_context_snapshot(
            endpoint=args.endpoint or settings.foodkg_endpoint,
            candidate_files=tuple(Path(path) for path in args.candidates),
            output_file=(
                Path(args.output)
                if args.output
                else settings.foodkg_context_file
            ),
            batch_size=args.batch_size,
            timeout=args.timeout,
            retries=args.retries,
            progress=_print_foodkg_context_progress,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "inspect-foodkg":
        print(
            json.dumps(
                inspect_foodkg_repo(settings.foodkg_repo),
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.command == "fetch-fdc-nutrients":
        source = args.source or settings.fdc_download_source
        if not source:
            parser.error(
                "fetch-fdc-nutrients requires --source or "
                "ALIGNMENT_FDC_DOWNLOAD_SOURCE"
            )
        summary = build_fdc_nutrients_csv(
            source=source,
            output_file=(
                Path(args.output)
                if args.output
                else settings.fdc_nutrients_file
            ),
            selection_file=(
                Path(args.selection)
                if args.selection
                else None
            ),
            download_dir=(
                Path(args.download_dir)
                if args.download_dir
                else settings.fdc_download_dir
            ),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "candidates":
        if not args.quiet:
            print(
                f"Loading TSOTSA graph terms from {settings.tsotsa_graph_file}",
                file=sys.stderr,
                flush=True,
            )
        tsotsa_terms = extract_tsotsa_terms(
            settings.tsotsa_graph_file,
            settings.tsotsa_graph_format,
        )
        selected_kinds = set(args.kind or ["food", "ingredient"])
        tsotsa_terms = [
            term for term in tsotsa_terms
            if term.kind in selected_kinds
        ]
        if not args.quiet:
            print(
                f"Loaded {len(tsotsa_terms)} TSOTSA terms for kinds "
                f"{', '.join(sorted(selected_kinds))}",
                file=sys.stderr,
                flush=True,
            )

        if not args.quiet:
            print(
                f"Loading {args.target} target terms",
                file=sys.stderr,
                flush=True,
            )
        if args.target == "foodon":
            target_terms = extract_foodon_terms(
                settings.foodon_ontology_file,
                settings.foodon_synonyms_file,
            )
        elif args.target == "fdc":
            target_terms = extract_fdc_nutrient_terms(settings.fdc_nutrients_file)
        elif args.target == "foodkg":
            target_terms = extract_foodkg_terms(
                settings.foodkg_repo,
                settings.foodkg_terms_file,
            )
        elif args.target == "chebi":
            target_terms = extract_chebi_terms(
                settings.chebi_ontology_file,
                settings.chebi_terms_file,
            )
        else:
            target_terms = extract_ncit_terms(
                settings.ncit_ontology_file,
                settings.ncit_terms_file,
            )
        if args.target_kind:
            selected_target_kinds = set(args.target_kind)
            target_terms = [
                term for term in target_terms
                if term.kind in selected_target_kinds
            ]
        if not args.quiet:
            print(
                f"Loaded {len(target_terms)} {args.target} target terms",
                file=sys.stderr,
                flush=True,
            )

        candidates = generate_lexical_candidates(
            tsotsa_terms=tsotsa_terms,
            target_terms=target_terms,
            min_score=args.min_score or settings.min_lexical_score,
            limit=args.limit or settings.candidate_limit,
            progress=None if args.quiet else _print_candidates_progress,
            progress_interval=args.progress_interval,
        )
        output_path = write_candidates(candidates, Path(args.output))
        print(
            json.dumps(
                {
                    "output_file": str(output_path),
                    "candidate_count": len(candidates),
                    "target": args.target,
                    "selected_kinds": sorted(selected_kinds),
                    "selected_target_kinds": sorted(args.target_kind or []),
                    "min_lexical_score": args.min_score or settings.min_lexical_score,
                    "candidate_limit": args.limit or settings.candidate_limit,
                    "progress_interval": args.progress_interval,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.command == "review":
        output_file = Path(args.output)
        try:
            reviewed_output_file = (
                Path(args.reviewed_output)
                if args.reviewed_output
                else paired_reviewed_path(output_file)
            )
        except ValueError as error:
            parser.error(f"{error} Pass --reviewed-output explicitly.")
        summary = write_review_csv(
            input_file=Path(args.input),
            output_file=output_file,
            reviewed_output_file=reviewed_output_file,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "review-labels":
        output_file = Path(args.output)
        try:
            reviewed_output_file = (
                Path(args.reviewed_output)
                if args.reviewed_output
                else paired_reviewed_path(output_file)
            )
        except ValueError as error:
            parser.error(f"{error} Pass --reviewed-output explicitly.")
        summary = write_label_review_csv(
            input_file=Path(args.input),
            output_file=output_file,
            reviewed_output_file=reviewed_output_file,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "apply-label-review":
        summary = apply_label_review_csv(
            input_file=Path(args.input),
            label_review_file=Path(args.labels),
            output_file=Path(args.output),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "export":
        summary = export_reviewed_mappings(
            input_file=Path(args.input),
            output_file=Path(args.output),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "validate":
        summary = validate_review_csv(input_file=Path(args.input))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if summary["error_count"]:
            raise SystemExit(1)
        return

    if args.command == "context-rerank":
        input_file = Path(args.input)
        print(f"Reading candidate identities from {input_file}", file=sys.stderr, flush=True)
        subject_iris, target_iris = _candidate_iris(input_file)
        print(
            f"Loading {len(subject_iris)} TSOTSA entities from "
            f"{settings.tsotsa_graph_file}",
            file=sys.stderr,
            flush=True,
        )
        tsotsa_terms = [
            term
            for term in extract_tsotsa_terms(
                settings.tsotsa_graph_file,
                settings.tsotsa_graph_format,
            )
            if term.iri in subject_iris
        ]
        print(f"Loading {args.target} target terms", file=sys.stderr, flush=True)
        if args.target == "foodon":
            target_terms = extract_foodon_terms(
                settings.foodon_ontology_file,
                settings.foodon_synonyms_file,
            )
        elif args.target == "fdc":
            target_terms = extract_fdc_nutrient_terms(settings.fdc_nutrients_file)
        elif args.target == "foodkg":
            target_terms = extract_foodkg_terms(
                settings.foodkg_repo,
                settings.foodkg_terms_file,
            )
        elif args.target == "chebi":
            target_terms = extract_chebi_terms(
                settings.chebi_ontology_file,
                settings.chebi_terms_file,
            )
        else:
            target_terms = extract_ncit_terms(
                settings.ncit_ontology_file,
                settings.ncit_terms_file,
            )
        target_terms = [term for term in target_terms if term.iri in target_iris]
        print(
            f"Building target profiles for {len(target_terms)} {args.target} entities",
            file=sys.stderr,
            flush=True,
        )
        target_profiles = build_target_profiles(
            target_terms,
            args.target,
            settings.foodon_ontology_file,
            settings.fdc_nutrients_file,
            {
                "chebi": settings.chebi_context_file,
                "foodkg": settings.foodkg_context_file,
                "ncit": settings.ncit_context_file,
            }.get(args.target),
        )
        has_target_context = any(
            profile.contextual_values()
            for profile in target_profiles.values()
        )
        if has_target_context:
            print(
                f"Building graph profiles for {len(tsotsa_terms)} TSOTSA entities",
                file=sys.stderr,
                flush=True,
            )
            source_profiles = build_tsotsa_profiles(
                settings.tsotsa_graph_file,
                settings.tsotsa_graph_format,
                tsotsa_terms,
            )
        else:
            print(
                f"No structural context is available in the {args.target} snapshot; "
                "using lexical-only source profiles",
                file=sys.stderr,
                flush=True,
            )
            source_profiles = build_term_profiles(tsotsa_terms)
        print("Scoring and reranking candidates", file=sys.stderr, flush=True)
        summary = rerank_candidates(
            input_file=input_file,
            output_file=Path(args.output),
            source_profiles=source_profiles,
            target_profiles=target_profiles,
            lexical_weight=args.lexical_weight,
            alias_weight=args.alias_weight,
            context_weight=args.context_weight,
            accept_threshold=args.accept_threshold,
            min_margin=args.min_margin,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "context-evaluate":
        subject_filter = (
            load_split_subjects(Path(args.split), args.partition)
            if args.split
            else None
        )
        summary = evaluate_ranking(
            input_file=Path(args.input),
            gold_file=Path(args.gold),
            output_file=Path(args.output) if args.output else None,
            subject_filter=subject_filter,
            split_file=Path(args.split) if args.split else None,
            partition=args.partition if args.split else None,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "context-split":
        summary = build_evaluation_split(
            gold_file=Path(args.gold),
            output_file=Path(args.output),
            development_ratio=args.development_ratio,
            seed=args.seed,
        )
        print(
            json.dumps(
                {
                    "output_file": args.output,
                    "seed": summary["seed"],
                    "development_ratio": summary["development_ratio"],
                    "grouping": summary["grouping"],
                    "group_count": summary["group_count"],
                    "development_group_count": summary["development"]["group_count"],
                    "development_subject_count": summary["development"]["subject_count"],
                    "test_group_count": summary["test"]["group_count"],
                    "test_subject_count": summary["test"]["subject_count"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.command == "context-tune":
        summary = tune_context_parameters(
            input_file=Path(args.input),
            gold_file=Path(args.gold),
            split_file=Path(args.split),
            output_file=Path(args.output),
            weight_step=args.weight_step,
            accept_thresholds=_parse_float_list(args.accept_thresholds),
            margins=_parse_float_list(args.margins),
            objective=args.objective,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "context-rescore":
        summary = rescore_candidates(
            input_file=Path(args.input),
            output_file=Path(args.output),
            lexical_weight=args.lexical_weight,
            alias_weight=args.alias_weight,
            context_weight=args.context_weight,
            accept_threshold=args.accept_threshold,
            min_margin=args.min_margin,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "benchmark":
        summary = run_benchmark(
            config_file=Path(args.config),
            output_dir=Path(args.output_dir),
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "error-analyze":
        summary = analyze_method_errors(
            baseline_file=Path(args.baseline),
            method_file=Path(args.method),
            gold_file=Path(args.gold),
            split_file=Path(args.split),
            output_dir=Path(args.output_dir),
            partition=args.partition,
            task_name=args.task_name,
            baseline_name=args.baseline_name,
            method_name=args.method_name,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "results-freeze":
        summary = freeze_alignment_results(
            project_dir=Path(__file__).resolve().parent,
            version=args.version,
            releases_dir=Path(args.output_dir),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "results-verify":
        summary = verify_alignment_result_release(Path(args.release_dir))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "agreement-sample":
        summary = build_agreement_sample(
            config_file=Path(args.config),
            output_dir=Path(args.output_dir),
            seed=args.seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "agreement-evaluate":
        summary = evaluate_agreement(
            config_file=Path(args.config),
            sample_dir=Path(args.sample_dir),
            annotations_dir=Path(args.annotations_dir),
            output_dir=Path(args.output_dir),
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "agreement-carry-forward":
        summary = carry_forward_adjudications(
            disagreements_file=Path(args.disagreements),
            previous_adjudication_file=Path(args.previous),
            output_file=Path(args.output),
            manifest_file=Path(args.manifest),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "agreement-build-gold":
        summary = build_adjudicated_gold(
            config_file=Path(args.config),
            adjudication_file=Path(args.adjudication),
            output_dir=Path(args.output_dir),
            approval_file=Path(args.approval) if args.approval else None,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command in {"embedding-rerank", "llm-rerank", "llm-context-rerank"}:
        input_file = Path(args.input)
        source_profiles, target_profiles = (
            _load_context_llm_profiles(settings, args.target, input_file)
            if args.command == "llm-context-rerank"
            else _load_baseline_profiles(settings, args.target, input_file)
        )
        if args.command == "embedding-rerank":
            summary = rerank_with_embeddings(
                input_file=input_file,
                output_file=Path(args.output),
                source_profiles=source_profiles,
                target_profiles=target_profiles,
                model_name=args.model,
                model_revision=args.model_revision,
                batch_size=args.batch_size,
                accept_threshold=args.accept_threshold,
                min_margin=args.min_margin,
                query_prefix=args.query_prefix,
                document_prefix=args.document_prefix,
                device=args.device,
                local_files_only=not args.allow_download,
                progress=_print_baseline_progress,
            )
        else:
            summary = rerank_with_llm(
                input_file=input_file,
                output_file=Path(args.output),
                source_profiles=source_profiles,
                target_profiles=target_profiles,
                endpoint=args.endpoint,
                model=args.model,
                api_key=os.getenv(args.api_key_env),
                temperature=args.temperature,
                seed=args.seed,
                timeout=args.timeout,
                max_retries=args.max_retries,
                max_tokens=args.max_tokens,
                workers=args.workers,
                progress=_print_baseline_progress,
                context_aware=args.command == "llm-context-rerank",
                excluded_facets=(
                    tuple(
                        value.strip()
                        for value in args.exclude_facets.split(",")
                        if value.strip()
                    )
                    if args.command == "llm-context-rerank"
                    else ()
                ),
                max_values_per_facet=(
                    args.max_values_per_facet
                    if args.command == "llm-context-rerank"
                    else 12
                ),
                max_value_chars=(
                    args.max_value_chars
                    if args.command == "llm-context-rerank"
                    else 240
                ),
                baseline_ranking_file=(
                    Path(args.baseline_ranking)
                    if args.command == "llm-context-rerank"
                    else None
                ),
            )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "embedding-tune":
        summary = tune_embedding_parameters(
            input_file=Path(args.input),
            gold_file=Path(args.gold),
            split_file=Path(args.split),
            output_file=Path(args.output),
            accept_thresholds=_parse_float_list(args.accept_thresholds),
            margins=_parse_float_list(args.margins),
            objective=args.objective,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "embedding-rescore":
        summary = rescore_embedding_file(
            input_file=Path(args.input),
            output_file=Path(args.output),
            accept_threshold=args.accept_threshold,
            min_margin=args.min_margin,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "llm-context-rescore":
        summary = rescore_context_anchor_file(
            input_file=Path(args.input),
            output_file=Path(args.output),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    parser.error(f"Unsupported command: {args.command}")


def _load_end_to_end_target_terms(
    settings: AlignmentSettings,
    target: str,
    target_kinds: set[str],
) -> list[Term]:
    """Load and filter a complete pinned alignment target snapshot.

    Role:
        Resolve an external target through the existing snapshot loaders and
        enforce an explicit target-kind filter before end-to-end retrieval.

    Args:
        settings: Resolved alignment paths and snapshot configuration.
        target: External target resource name.
        target_kinds: Target term kinds retained for the experiment.

    Returns:
        Complete filtered target term list in deterministic loader order.
    """
    if target == "foodon":
        terms = extract_foodon_terms(
            settings.foodon_ontology_file,
            settings.foodon_synonyms_file,
        )
    elif target == "foodkg":
        terms = extract_foodkg_terms(
            settings.foodkg_repo,
            settings.foodkg_terms_file,
        )
    elif target == "fdc":
        terms = extract_fdc_nutrient_terms(settings.fdc_nutrients_file)
    elif target == "chebi":
        terms = extract_chebi_terms(
            settings.chebi_ontology_file,
            settings.chebi_terms_file,
        )
    elif target == "ncit":
        terms = extract_ncit_terms(
            settings.ncit_ontology_file,
            settings.ncit_terms_file,
        )
    else:
        raise ValueError(f"Unsupported end-to-end target: {target}")
    filtered = [term for term in terms if term.kind in target_kinds]
    if not filtered:
        raise ValueError(
            f"No {target} terms match target kinds: {sorted(target_kinds)}"
        )
    print(
        f"Loaded {len(filtered):,} {target} targets for kinds "
        f"{', '.join(sorted(target_kinds))}",
        file=sys.stderr,
        flush=True,
    )
    return filtered


def _candidate_iris(input_file: Path) -> tuple[set[str], set[str]]:
    """Read source and target IRIs referenced by a candidate JSONL file.

    Args:
        input_file: Existing candidate JSONL file.

    Returns:
        Pair containing subject IRIs and target IRIs, respectively.
    """
    subject_iris = set()
    target_iris = set()
    with input_file.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            subject_iris.add(str(row["subject_iri"]))
            target_iris.add(str(row["target_iri"]))
    return subject_iris, target_iris


def _load_baseline_profiles(
    settings: AlignmentSettings,
    target: str,
    input_file: Path,
) -> tuple[dict[str, ContextProfile], dict[str, ContextProfile]]:
    """Load label-and-synonym profiles for a learned baseline.

    Args:
        settings: Resolved alignment settings containing source snapshot paths.
        target: External target name represented by the candidate file.
        input_file: Candidate JSONL whose source and target IRIs define scope.

    Returns:
        Source and target profile dictionaries restricted to candidate IRIs.

    Raises:
        ValueError: If an entity referenced by the candidate file is absent
            from its pinned lexical snapshot.
    """
    subject_iris, target_iris = _candidate_iris(input_file)
    print(
        f"Loading lexical profiles for {len(subject_iris)} sources and "
        f"{len(target_iris)} {target} targets",
        file=sys.stderr,
        flush=True,
    )
    source_terms = [
        term
        for term in extract_tsotsa_terms(
            settings.tsotsa_graph_file,
            settings.tsotsa_graph_format,
        )
        if term.iri in subject_iris
    ]
    if target == "foodon":
        target_terms = extract_foodon_terms(
            settings.foodon_ontology_file,
            settings.foodon_synonyms_file,
        )
    elif target == "fdc":
        target_terms = extract_fdc_nutrient_terms(settings.fdc_nutrients_file)
    elif target == "foodkg":
        target_terms = extract_foodkg_terms(
            settings.foodkg_repo,
            settings.foodkg_terms_file,
        )
    elif target == "chebi":
        target_terms = extract_chebi_terms(
            settings.chebi_ontology_file,
            settings.chebi_terms_file,
        )
    else:
        target_terms = extract_ncit_terms(
            settings.ncit_ontology_file,
            settings.ncit_terms_file,
        )
    target_terms = [term for term in target_terms if term.iri in target_iris]
    source_profiles = build_term_profiles(source_terms)
    target_profiles = build_term_profiles(target_terms)
    missing_sources = sorted(subject_iris - set(source_profiles))
    missing_targets = sorted(target_iris - set(target_profiles))
    if missing_sources or missing_targets:
        raise ValueError(
            "Candidate identities are missing from pinned lexical snapshots: "
            f"sources={len(missing_sources)}, targets={len(missing_targets)}"
        )
    return source_profiles, target_profiles


def _load_context_llm_profiles(
    settings: AlignmentSettings,
    target: str,
    input_file: Path,
) -> tuple[dict[str, ContextProfile], dict[str, ContextProfile]]:
    """Load bounded-scope RDF context profiles for the proposed LLM method.

    Role:
        Reuse the immutable lexical snapshots to resolve candidate identities,
        then enrich only those identities from the pinned TSOTSAGraph and
        target context snapshots. Baseline profile loading remains unchanged.

    Args:
        settings: Resolved paths for pinned source and target snapshots.
        target: External target represented by the candidate file.
        input_file: Candidate JSONL defining the exact experiment scope.

    Returns:
        Source and target profiles containing labels, aliases, and explicit
        graph facets.
    """
    lexical_sources, lexical_targets = _load_baseline_profiles(
        settings, target, input_file
    )
    source_terms = [
        Term(
            iri=profile.iri,
            label=profile.label,
            source="tsotsa",
            kind=profile.kind,
            aliases=profile.aliases,
        )
        for profile in lexical_sources.values()
    ]
    target_terms = [
        Term(
            iri=profile.iri,
            label=profile.label,
            source=target,
            kind=profile.kind,
            aliases=profile.aliases,
        )
        for profile in lexical_targets.values()
    ]
    context_file = {
        "chebi": settings.chebi_context_file,
        "foodkg": settings.foodkg_context_file,
        "ncit": settings.ncit_context_file,
    }.get(target)
    if context_file is not None and not context_file.exists():
        print(
            f"Target context snapshot is unavailable for {target}: {context_file}",
            file=sys.stderr,
            flush=True,
        )
        context_file = None
    print(
        f"Building RDF context profiles for {len(source_terms)} TSOTSA sources",
        file=sys.stderr,
        flush=True,
    )
    source_profiles = build_tsotsa_profiles(
        settings.tsotsa_graph_file,
        settings.tsotsa_graph_format,
        source_terms,
    )
    print(
        f"Building context profiles for {len(target_terms)} {target} targets",
        file=sys.stderr,
        flush=True,
    )
    target_profiles = build_target_profiles(
        target_terms,
        target,
        settings.foodon_ontology_file,
        settings.fdc_nutrients_file,
        context_file,
    )
    source_context_count = sum(
        bool(profile.contextual_values()) for profile in source_profiles.values()
    )
    target_context_count = sum(
        bool(profile.contextual_values()) for profile in target_profiles.values()
    )
    print(
        "Context coverage: "
        f"sources={source_context_count}/{len(source_profiles)}, "
        f"targets={target_context_count}/{len(target_profiles)}",
        file=sys.stderr,
        flush=True,
    )
    return source_profiles, target_profiles


def _print_baseline_progress(event: dict[str, object]) -> None:
    """Print embedding and LLM baseline progress to stderr.

    Args:
        event: Structured baseline progress event.

    Returns:
        None. A concise status line is written to stderr.
    """
    event_type = event["event"]
    if event_type == "loading-model":
        message = f"Loading embedding model {event['model']}"
    elif event_type == "encoding":
        message = (
            f"Encoding {event['source_count']} sources and "
            f"{event['target_count']} targets (batch_size={event['batch_size']})"
        )
    elif event_type == "ranking":
        message = f"Embedding ranking {event['completed']}/{event['total']}"
    elif event_type == "llm-ranking":
        message = (
            f"LLM ranking {event['completed']}/{event['total']}: "
            f"{event['decision']}"
        )
    else:
        message = json.dumps(event, ensure_ascii=False, sort_keys=True)
    print(message, file=sys.stderr, flush=True)


def _print_end_to_end_progress(event: dict[str, object]) -> None:
    """Print complete-snapshot retrieval progress to stderr.

    Args:
        event: Structured lexical or dense retrieval progress event.

    Returns:
        None. A concise progress line is written immediately.
    """
    event_type = event["event"]
    if event_type == "start":
        message = (
            f"Searching {int(event['sources']):,} sources against "
            f"{int(event['targets']):,} targets"
        )
    elif event_type == "ranking":
        message = f"Lexical retrieval {event['completed']}/{event['total']}"
    elif event_type == "loading-model":
        message = (
            f"Loading embedding model {event['model']} "
            f"(resume_offset={event.get('resume_offset', 0)})"
        )
    elif event_type == "encoding-targets":
        message = (
            f"Dense retrieval batch {event['batch']}/{event['total_batches']} "
            f"({int(event['completed_targets']):,} targets)"
        )
    else:
        message = json.dumps(event, ensure_ascii=False, sort_keys=True)
    print(message, file=sys.stderr, flush=True)


def _parse_float_list(raw_value: str) -> tuple[float, ...]:
    """Parse a comma-separated CLI list into unique floating-point values.

    Args:
        raw_value: Comma-separated numeric values.

    Returns:
        Values in input order with duplicates removed.
    """
    values = tuple(
        dict.fromkeys(
            float(value.strip())
            for value in raw_value.split(",")
            if value.strip()
        )
    )
    if not values:
        raise ValueError("At least one numeric value is required")
    return values


def _parse_named_paths(values: list[str]) -> dict[str, Path]:
    """Parse repeatable ``NAME=PATH`` command-line values.

    Role:
        Convert named mapping and evaluation inputs into deterministic path
        dictionaries while rejecting malformed or duplicate target names.

    Args:
        values: Raw command-line values such as ``foodon=data/report.json``.

    Returns:
        Paths keyed by their normalized lower-case target names.

    Raises:
        ValueError: If a value lacks ``=``, has an empty side, or repeats a
            target name.
    """
    parsed: dict[str, Path] = {}
    for value in values:
        name, separator, raw_path = value.partition("=")
        name = name.strip().lower()
        raw_path = raw_path.strip()
        if not separator or not name or not raw_path:
            raise ValueError(f"Expected TARGET=PATH, received: {value}")
        if name in parsed:
            raise ValueError(f"Duplicate named path: {name}")
        parsed[name] = Path(raw_path)
    return parsed


def _print_context_snapshot_progress(event: dict[str, object]) -> None:
    """Print progress for memory-bounded structural context extraction.

    Args:
        event: Structured start, scan, or completion event from the context
            snapshot builder.

    Returns:
        None. Progress is written to stderr.
    """
    if event["event"] == "start":
        print(
            f"Building {event['source']} context for {event['target_count']} targets",
            file=sys.stderr,
            flush=True,
        )
    elif event["event"] == "scan":
        print(
            f"Scanned {event['classes_scanned']} OWL classes "
            f"({event['contexts_found']} selected contexts found)",
            file=sys.stderr,
            flush=True,
        )
    elif event["event"] == "done":
        print(
            f"Context snapshot complete: {event['records_with_context']}/"
            f"{event['context_record_count']} records contain structural context",
            file=sys.stderr,
            flush=True,
        )


def _print_foodkg_progress(event: dict[str, object]) -> None:
    """Print human-readable FoodKG fetch progress to stderr.

    Role:
        Convert structured FoodKG fetch events into terminal messages so long
        endpoint downloads visibly report pages, checkpoints, writes, and
        completion.

    Args:
        event: Progress event emitted by ``fetch_foodkg_terms_snapshot``.
            Expected keys depend on ``event["event"]`` and include values such
            as page number, offset, known term count, output file, and total
            term count.

    Returns:
        None. Messages are written to stderr.
    """
    event_type = event["event"]
    if event_type == "start":
        print(
            "Fetching FoodKG terms "
            f"(page_size={event['page_size']}, max_terms={event['max_terms']})",
            file=sys.stderr,
            flush=True,
        )
    elif event_type == "page-start":
        print(
            f"FoodKG page {event['page']} started "
            f"(offset={event['offset']}, known_terms={event['known_terms']})",
            file=sys.stderr,
            flush=True,
        )
    elif event_type == "page-end":
        print(
            f"FoodKG page {event['page']} finished "
            f"(rows={event['rows']}, rows_read={event['rows_read']}, "
            f"known_terms={event['known_terms']})",
            file=sys.stderr,
            flush=True,
        )
    elif event_type == "write":
        print(
            f"Writing FoodKG snapshot ({event['term_count']} terms) "
            f"to {event['output_file']}",
            file=sys.stderr,
            flush=True,
        )
    elif event_type == "checkpoint":
        print(
            f"FoodKG checkpoint after page {event['page']} "
            f"({event['term_count']} terms written to {event['output_file']})",
            file=sys.stderr,
            flush=True,
        )
    elif event_type == "done":
        print(
            f"FoodKG fetch done ({event['term_count']} terms)",
            file=sys.stderr,
            flush=True,
        )


def _print_foodkg_context_progress(event: dict[str, object]) -> None:
    """Print progress for candidate-scoped FoodKG context retrieval.

    Args:
        event: Structured context start, batch, or completion event.

    Returns:
        None. Progress is written to stderr.
    """
    if event["event"] == "context-start":
        print(
            f"Fetching FoodKG context for {event['target_count']} targets "
            f"in batches of {event['batch_size']}",
            file=sys.stderr,
            flush=True,
        )
    elif event["event"] == "context-batch":
        print(
            f"FoodKG context batch {event['batch']}/{event['batch_count']} "
            f"({event['targets_processed']} targets, {event['bindings']} bindings)",
            file=sys.stderr,
            flush=True,
        )
    elif event["event"] == "context-done":
        print(
            f"FoodKG context complete: {event['records_with_context']}/"
            f"{event['target_count']} targets contain structural context",
            file=sys.stderr,
            flush=True,
        )


def _print_candidates_progress(event: dict[str, object]) -> None:
    """Print human-readable candidate generation progress to stderr.

    Role:
        Convert structured candidate-generation events into terminal messages
        so large lexical matching runs show their current term, candidate count,
        and final totals.

    Args:
        event: Progress event emitted by ``generate_lexical_candidates``.
            Expected keys depend on ``event["event"]`` and include values such
            as term index, label, matched query labels, score threshold, and
            candidate totals.

    Returns:
        None. Messages are written to stderr.
    """
    event_type = event["event"]
    if event_type == "start":
        print(
            "Generating candidates "
            f"({event['tsotsa_terms']} TSOTSA terms, "
            f"{event['query_labels']} distinct query labels, "
            f"{event['target_terms']} target terms, "
            f"{event['target_labels']} target labels, "
            f"min_score={event['min_score']}, limit={event['limit']})",
            file=sys.stderr,
            flush=True,
        )
    elif event_type == "term-start":
        print(
            f"Matching term {event['term_index']}/{event['total_terms']} "
            f"({event['candidate_count']} candidates so far): "
            f"{event['term_label']}",
            file=sys.stderr,
            flush=True,
        )
    elif event_type == "term-end":
        print(
            f"Finished term {event['term_index']}/{event['total_terms']} "
            f"(+{event['term_candidate_count']} candidates, "
            f"{event['candidate_count']} total, "
            f"{event['matched_query_labels']} query labels matched)",
            file=sys.stderr,
            flush=True,
        )
    elif event_type == "done":
        print(
            f"Candidate generation done "
            f"({event['candidate_count']} candidates, "
            f"{event['matched_query_labels']} query labels matched)",
            file=sys.stderr,
            flush=True,
        )


def _print_chebi_progress(event: dict[str, object]) -> None:
    """Print human-readable ChEBI fetch progress to stderr.

    Role:
        Adapt generic ontology fetch events to ChEBI-specific terminal output.

    Args:
        event: Progress event emitted while fetching or copying the ChEBI
            ontology.

    Returns:
        None. Messages are delegated to ``_print_ontology_fetch_progress``.
    """
    _print_ontology_fetch_progress(event, "ChEBI")


def _print_ncit_progress(event: dict[str, object]) -> None:
    """Print human-readable NCIT fetch progress to stderr.

    Role:
        Adapt generic ontology fetch events to NCIT-specific terminal output.

    Args:
        event: Progress event emitted while fetching or copying the NCIT
            ontology.

    Returns:
        None. Messages are delegated to ``_print_ontology_fetch_progress``.
    """
    _print_ontology_fetch_progress(event, "NCIT")


def _print_ontology_fetch_progress(event: dict[str, object], label: str) -> None:
    """Print human-readable ontology fetch progress to stderr.

    Role:
        Render generic ontology fetch events as concise progress messages,
        including the source path or URL, destination file, downloaded size,
        and completion status.

    Args:
        event: Structured progress event emitted by ontology-fetch helpers.
            Expected keys depend on ``event["event"]`` and can include
            ``source``, ``output_file``, ``content_length``, and ``bytes``.
        label: Human-readable ontology name displayed in the terminal message,
            for example ``"ChEBI"`` or ``"NCIT"``.

    Returns:
        None. Messages are written to stderr.
    """
    event_type = event["event"]
    if event_type == "start":
        print(
            f"Fetching {label} ontology from {event['source']} to {event['output_file']}",
            file=sys.stderr,
            flush=True,
        )
    elif event_type == "download":
        total = int(event["content_length"])
        downloaded = int(event["bytes"])
        if total:
            percent = downloaded * 100 / total
            message = (
                f"{label} download progress: {downloaded // CHUNK_MIB} MiB "
                f"of {total // CHUNK_MIB} MiB ({percent:.1f}%)"
            )
        else:
            message = f"{label} download progress: {downloaded // CHUNK_MIB} MiB"
        print(message, file=sys.stderr, flush=True)
    elif event_type == "done":
        print(
            f"{label} fetch done ({int(event['bytes']) // CHUNK_MIB} MiB)",
            file=sys.stderr,
            flush=True,
        )


CHUNK_MIB = 1024 * 1024


if __name__ == "__main__":
    main()
