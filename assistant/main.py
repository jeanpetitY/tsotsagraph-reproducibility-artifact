"""Command-line entry point for the assistant and QA benchmark workflow."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from rdflib import Graph

from assistant.baselines.evaluation import (
    evaluate_kg_query_baseline,
    evaluate_kg_query_challenges,
)
from assistant.baselines.external_qa import (
    evaluate_external_qa,
    read_external_questions,
)
from assistant.baselines.kg_query import KGQueryBaseline
from assistant.benchmark.audit import audit_benchmark_population
from assistant.benchmark.challenges import (
    generate_abstention_cases,
    generate_robustness_cases,
    read_abstention_cases,
    read_robustness_cases,
    validate_challenge_cases,
    write_challenge_jsonl,
    write_challenge_manifest,
)
from assistant.benchmark.generator import (
    generate_benchmark_candidates,
    write_benchmark_candidates,
    write_benchmark_splits,
)
from assistant.benchmark.external import parse_source_spec, prepare_external_questions
from assistant.benchmark.external_fact_audit import audit_external_questions
from assistant.benchmark.external_agreement import (
    evaluate_external_agreement,
    prepare_external_agreement_sample,
)
from assistant.benchmark.external_validation import validate_external_gold
from assistant.benchmark.integrity import sha256_file, verify_release_integrity
from assistant.benchmark.quality_overlap import audit_factual_error_overlap
from assistant.benchmark.supported_authoring import (
    finalize_supported_authoring,
    prepare_supported_authoring,
    verify_supported_protocol,
)
from assistant.benchmark.validation import (
    read_benchmark_questions,
    validate_benchmark_candidates,
)
from assistant.config import get_settings
from assistant.utils.runtime import run_server


def _add_generated_challenge_arguments(
    parser: argparse.ArgumentParser,
    run_directory: str,
    clean_predictions: str,
    workers: int,
) -> None:
    """Add common full-pipeline challenge arguments to one CLI parser.

    Args:
        parser: Subcommand parser receiving the shared options.
        run_directory: Default output directory below ``data/runs``.
        clean_predictions: Frozen clean test prediction file used for pairing.
        workers: Default number of concurrent model requests.
    """
    parser.add_argument(
        "--robustness-input",
        type=Path,
        default=Path("data/benchmark/benchmark.robustness.jsonl"),
    )
    parser.add_argument(
        "--abstention-input",
        type=Path,
        default=Path("data/benchmark/benchmark.abstention.jsonl"),
    )
    parser.add_argument(
        "--clean-predictions",
        type=Path,
        default=Path(clean_predictions),
    )
    parser.add_argument(
        "--clean-summary",
        type=Path,
        default=Path(clean_predictions).with_name("test.summary.json"),
        help="Frozen clean-test summary used to verify identical settings.",
    )
    parser.add_argument(
        "--robustness-output",
        type=Path,
        default=Path(f"{run_directory}/robustness.predictions.jsonl"),
    )
    parser.add_argument(
        "--abstention-output",
        type=Path,
        default=Path(f"{run_directory}/abstention.predictions.jsonl"),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path(f"{run_directory}/challenges.summary.json"),
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=workers)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument(
        "--embedding-device",
        choices=["cpu", "cuda"],
        default="cpu",
    )
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the assistant command-line parser.

    Returns:
        Parser defining server and reproducibility commands.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("serve", help="Start the grounded QA API.")
    subparsers.add_parser("config", help="Print the resolved experiment configuration.")
    subparsers.add_parser("verify-release", help="Verify graph version and checksum.")
    audit_parser = subparsers.add_parser(
        "audit-population",
        help="Audit graph facts eligible for benchmark construction.",
    )
    audit_parser.add_argument("--output", type=Path, default=None)
    generate_parser = subparsers.add_parser(
        "benchmark-generate",
        help="Generate the deterministic graph-derived QA benchmark.",
    )
    generate_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/benchmark/benchmark.jsonl"),
    )
    generate_parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/benchmark/benchmark.manifest.json"),
    )
    generate_parser.add_argument(
        "--development-output",
        type=Path,
        default=Path("data/benchmark/benchmark.development.jsonl"),
    )
    generate_parser.add_argument(
        "--test-output",
        type=Path,
        default=Path("data/benchmark/benchmark.test.jsonl"),
    )
    generate_parser.add_argument("--per-category", type=int, default=100)
    generate_parser.add_argument("--seed", type=int, default=42)
    generate_parser.add_argument("--development-ratio", type=float, default=0.2)
    supported_prepare_parser = subparsers.add_parser(
        "benchmark-supported-authoring-prepare",
        help="Prepare balanced fact cards for independent human question writing.",
    )
    supported_prepare_parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path("data/benchmark/benchmark.test.jsonl"),
    )
    supported_prepare_parser.add_argument(
        "--errata",
        type=Path,
        default=Path(
            "../quality_evaluation/data/v2.1.0/factual-audit/evaluation/"
            "factual-audit-errata.csv"
        ),
    )
    supported_prepare_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/benchmark/supported-authoring"),
    )
    supported_prepare_parser.add_argument("--per-category", type=int, default=20)
    supported_prepare_parser.add_argument("--seed", type=int, default=42)
    supported_finalize_parser = subparsers.add_parser(
        "benchmark-supported-authoring-finalize",
        help="Merge completed human questions with the private executable gold.",
    )
    supported_finalize_parser.add_argument("--key", type=Path, required=True)
    supported_finalize_parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("experiments/supported-human-qa-protocol.json"),
    )
    supported_finalize_parser.add_argument(
        "--packet",
        action="append",
        required=True,
        help="Repeatable AUTHOR_CODE=COMPLETED_CSV packet.",
    )
    supported_finalize_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/benchmark/supported/supported.test.jsonl"),
    )
    supported_finalize_parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/benchmark/supported/supported.manifest.json"),
    )
    supported_verify_parser = subparsers.add_parser(
        "benchmark-supported-protocol-verify",
        help="Verify preregistered supported-QA inputs and implementation files.",
    )
    supported_verify_parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("experiments/supported-human-qa-protocol.json"),
    )
    external_parser = subparsers.add_parser(
        "benchmark-external-prepare",
        help="Freeze independently authored questions for blind adjudication.",
    )
    external_parser.add_argument(
        "--source",
        action="append",
        required=True,
        help="Repeatable AUTHOR_CODE=CSV_PATH external question source.",
    )
    external_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/benchmark/external/prepared"),
    )
    external_parser.add_argument(
        "--near-duplicate-threshold",
        type=float,
        default=0.92,
    )
    external_validate_parser = subparsers.add_parser(
        "benchmark-external-validate",
        help="Validate external gold evidence and freeze leakage-safe splits.",
    )
    external_validate_parser.add_argument(
        "--questions",
        type=Path,
        default=Path("data/benchmark/external/prepared/external-questions.jsonl"),
    )
    external_validate_parser.add_argument(
        "--annotations",
        type=Path,
        default=Path(
            "data/benchmark/external/prepared/external-gold-annotation.csv"
        ),
    )
    external_validate_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/benchmark/external/final"),
    )
    external_validate_parser.add_argument(
        "--development-ratio",
        type=float,
        default=0.2,
    )
    external_validate_parser.add_argument("--seed", type=int, default=42)
    external_audit_parser = subparsers.add_parser(
        "benchmark-external-audit",
        help="Resolve external food mentions and draft evidence-backed gold.",
    )
    external_audit_parser.add_argument(
        "--questions",
        type=Path,
        default=Path("data/benchmark/external-v2/prepared/external-questions.jsonl"),
    )
    external_audit_parser.add_argument(
        "--audit",
        type=Path,
        default=Path("data/benchmark/external-v2/audit/fact-level-audit.csv"),
    )
    external_audit_parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("data/benchmark/external-v2/prepared/external-gold-annotation.csv"),
    )
    external_agreement_parser = subparsers.add_parser(
        "benchmark-external-agreement-prepare",
        help="Prepare a blind independent audit of external-QA answerability.",
    )
    external_agreement_parser.add_argument("--annotations", type=Path, required=True)
    external_agreement_parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Optional benchmark JSONL split restricting audited question IDs.",
    )
    external_agreement_parser.add_argument("--output-dir", type=Path, required=True)
    external_agreement_parser.add_argument("--unsupported-count", type=int, default=50)
    external_agreement_parser.add_argument("--ambiguous-count", type=int, default=25)
    external_agreement_parser.add_argument("--seed", type=int, default=42)
    external_agreement_eval_parser = subparsers.add_parser(
        "benchmark-external-agreement-evaluate",
        help="Evaluate completed blind external-QA answerability labels.",
    )
    external_agreement_eval_parser.add_argument("--reference", type=Path, required=True)
    external_agreement_eval_parser.add_argument("--annotations", type=Path, required=True)
    external_agreement_eval_parser.add_argument(
        "--population",
        type=Path,
        help="Optional JSONL test split used for post-stratified agreement.",
    )
    external_agreement_eval_parser.add_argument("--output", type=Path, required=True)
    external_agreement_eval_parser.add_argument("--bootstrap-samples", type=int, default=10000)
    external_agreement_eval_parser.add_argument("--seed", type=int, default=42)
    quality_overlap_parser = subparsers.add_parser(
        "benchmark-quality-overlap-audit",
        help="Check whether known factual errors occur in frozen QA gold.",
    )
    quality_overlap_parser.add_argument("--audit", type=Path, required=True)
    quality_overlap_parser.add_argument("--adjudications", type=Path, required=True)
    quality_overlap_parser.add_argument(
        "--benchmark", action="append", type=Path, required=True
    )
    quality_overlap_parser.add_argument("--output", type=Path, required=True)
    external_eval_parser = subparsers.add_parser(
        "external-qa-evaluate",
        help="Evaluate one QA condition on independently authored questions.",
    )
    external_eval_parser.add_argument(
        "--condition",
        choices=["llm-only", "semantic-rag", "kg-query", "hybrid-kag"],
        required=True,
    )
    external_eval_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/benchmark/external/final/external-benchmark.development.jsonl"),
    )
    external_eval_parser.add_argument("--output", type=Path, required=True)
    external_eval_parser.add_argument("--summary", type=Path, required=True)
    external_eval_parser.add_argument("--top-k", type=int, default=10)
    external_eval_parser.add_argument(
        "--mapping-terms",
        action="append",
        type=Path,
        default=[],
        help=(
            "Repeatable pinned external terminology snapshot used only through "
            "accepted component mappings in the linked release"
        ),
    )
    external_eval_parser.add_argument("--max-graph-evidence", type=int, default=12)
    external_eval_parser.add_argument("--endpoint", default=None)
    external_eval_parser.add_argument("--model", default=None)
    external_eval_parser.add_argument("--temperature", type=float, default=0.0)
    external_eval_parser.add_argument("--seed", type=int, default=42)
    external_eval_parser.add_argument("--max-tokens", type=int, default=1024)
    external_eval_parser.add_argument("--workers", type=int, default=4)
    external_eval_parser.add_argument("--max-retries", type=int, default=5)
    external_eval_parser.add_argument(
        "--embedding-device",
        choices=["cpu", "cuda"],
        default="cpu",
    )
    external_eval_parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    external_analysis_parser = subparsers.add_parser(
        "external-qa-analyze",
        help="Analyze frozen independent external-QA test predictions.",
    )
    external_analysis_parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/external-qa-final-analysis.json"),
    )
    external_analysis_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/analysis/external-test"),
    )
    external_analysis_parser.add_argument(
        "--bootstrap-samples", type=int, default=10_000
    )
    external_analysis_parser.add_argument("--seed", type=int, default=42)
    validate_parser = subparsers.add_parser(
        "benchmark-validate",
        help="Validate benchmark answers, evidence, provenance, and splits.",
    )
    validate_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/benchmark/benchmark.jsonl"),
    )
    validate_parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/benchmark/benchmark.manifest.json"),
    )
    validate_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/benchmark/validation-report.json"),
    )
    challenges_parser = subparsers.add_parser(
        "benchmark-challenges-generate",
        help="Generate paired robustness and grounded-abstention challenges.",
    )
    challenges_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/benchmark/benchmark.test.jsonl"),
    )
    challenges_parser.add_argument(
        "--robustness-output",
        type=Path,
        default=Path("data/benchmark/benchmark.robustness.jsonl"),
    )
    challenges_parser.add_argument(
        "--abstention-output",
        type=Path,
        default=Path("data/benchmark/benchmark.abstention.jsonl"),
    )
    challenges_parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/benchmark/benchmark.challenges.manifest.json"),
    )
    challenges_parser.add_argument("--robustness-count", type=int, default=100)
    challenges_parser.add_argument("--abstention-count", type=int, default=50)
    challenges_parser.add_argument("--seed", type=int, default=42)
    kg_query_parser = subparsers.add_parser(
        "kg-query-evaluate",
        help="Evaluate the deterministic natural-language to SPARQL baseline.",
    )
    kg_query_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/benchmark/benchmark.test.jsonl"),
    )
    kg_query_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/runs/kg-query/test.predictions.jsonl"),
    )
    kg_query_parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/runs/kg-query/test.summary.json"),
    )
    challenge_eval_parser = subparsers.add_parser(
        "kg-query-challenges-evaluate",
        help="Evaluate KG query-only robustness and appropriate abstention.",
    )
    challenge_eval_parser.add_argument(
        "--robustness-input",
        type=Path,
        default=Path("data/benchmark/benchmark.robustness.jsonl"),
    )
    challenge_eval_parser.add_argument(
        "--abstention-input",
        type=Path,
        default=Path("data/benchmark/benchmark.abstention.jsonl"),
    )
    challenge_eval_parser.add_argument(
        "--clean-predictions",
        type=Path,
        default=Path("data/runs/kg-query/test.predictions.jsonl"),
    )
    challenge_eval_parser.add_argument(
        "--robustness-output",
        type=Path,
        default=Path("data/runs/kg-query/robustness.predictions.jsonl"),
    )
    challenge_eval_parser.add_argument(
        "--abstention-output",
        type=Path,
        default=Path("data/runs/kg-query/abstention.predictions.jsonl"),
    )
    challenge_eval_parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/runs/kg-query/challenges.summary.json"),
    )
    semantic_challenge_parser = subparsers.add_parser(
        "semantic-llm-challenges-evaluate",
        help="Evaluate semantic RAG on frozen robustness and abstention cases.",
    )
    _add_generated_challenge_arguments(
        semantic_challenge_parser,
        run_directory="data/runs/semantic-llm",
        clean_predictions="data/runs/semantic-llm/test.predictions.jsonl",
        workers=4,
    )
    hybrid_challenge_parser = subparsers.add_parser(
        "hybrid-kag-challenges-evaluate",
        help="Evaluate full hybrid KAG robustness and appropriate abstention.",
    )
    _add_generated_challenge_arguments(
        hybrid_challenge_parser,
        run_directory="data/runs/hybrid-kag",
        clean_predictions="data/runs/hybrid-kag/test.predictions.jsonl",
        workers=4,
    )
    hybrid_challenge_parser.add_argument(
        "--max-graph-evidence",
        type=int,
        default=12,
    )
    semantic_search_parser = subparsers.add_parser(
        "semantic-search",
        help="Inspect dense retrieval from the versioned Qdrant collection.",
    )
    semantic_search_parser.add_argument("question")
    semantic_search_parser.add_argument("--top-k", type=int, default=10)
    semantic_search_parser.add_argument(
        "--section-type",
        choices=["profile", "nutrition", "ingredients", "geography", "provenance"],
        default=None,
    )
    semantic_eval_parser = subparsers.add_parser(
        "semantic-retrieval-evaluate",
        help="Evaluate food and RDF-evidence retrieval before LLM generation.",
    )
    semantic_eval_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/benchmark/benchmark.development.jsonl"),
    )
    semantic_eval_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/runs/semantic-retrieval/development.predictions.jsonl"),
    )
    semantic_eval_parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/runs/semantic-retrieval/development.summary.json"),
    )
    semantic_eval_parser.add_argument(
        "--top-k",
        type=int,
        action="append",
        dest="top_ks",
        help="Evaluation cutoff. Repeat for multiple cutoffs; defaults to 1,3,5,10.",
    )
    semantic_eval_parser.add_argument(
        "--embedding-device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device for query embeddings; CPU avoids competing with vLLM for GPU RAM.",
    )
    llm_only_parser = subparsers.add_parser(
        "llm-only-evaluate",
        help="Evaluate closed-book LLM answers without graph evidence.",
    )
    llm_only_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/benchmark/benchmark.development.jsonl"),
    )
    llm_only_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/runs/llm-only/development.predictions.jsonl"),
    )
    llm_only_parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/runs/llm-only/development.summary.json"),
    )
    llm_only_parser.add_argument("--endpoint", default=None)
    llm_only_parser.add_argument("--model", default=None)
    llm_only_parser.add_argument("--temperature", type=float, default=0.0)
    llm_only_parser.add_argument("--seed", type=int, default=42)
    llm_only_parser.add_argument("--max-tokens", type=int, default=1024)
    llm_only_parser.add_argument("--workers", type=int, default=4)
    llm_only_parser.add_argument("--max-retries", type=int, default=5)
    llm_only_parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    semantic_llm_parser = subparsers.add_parser(
        "semantic-llm-evaluate",
        help="Evaluate LLM answers grounded in versioned Qdrant evidence.",
    )
    semantic_llm_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/benchmark/benchmark.development.jsonl"),
    )
    semantic_llm_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/runs/semantic-llm/development.predictions.jsonl"),
    )
    semantic_llm_parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/runs/semantic-llm/development.summary.json"),
    )
    semantic_llm_parser.add_argument("--top-k", type=int, default=10)
    semantic_llm_parser.add_argument("--endpoint", default=None)
    semantic_llm_parser.add_argument("--model", default=None)
    semantic_llm_parser.add_argument("--temperature", type=float, default=0.0)
    semantic_llm_parser.add_argument("--seed", type=int, default=42)
    semantic_llm_parser.add_argument("--max-tokens", type=int, default=1024)
    semantic_llm_parser.add_argument("--workers", type=int, default=1)
    semantic_llm_parser.add_argument("--max-retries", type=int, default=5)
    semantic_llm_parser.add_argument(
        "--embedding-device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device for query embeddings; CPU avoids competing with vLLM for GPU RAM.",
    )
    semantic_llm_parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable model-specific reasoning when the endpoint supports it.",
    )
    rescore_parser = subparsers.add_parser(
        "semantic-llm-rescore",
        help="Rescore frozen semantic-LLM predictions without rerunning the model.",
    )
    rescore_parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path("data/benchmark/benchmark.development.jsonl"),
    )
    rescore_parser.add_argument("--input", type=Path, required=True)
    rescore_parser.add_argument("--output", type=Path, required=True)
    rescore_parser.add_argument("--summary", type=Path, required=True)
    kag_parser = subparsers.add_parser(
        "hybrid-kag-evaluate",
        help="Evaluate semantic candidates, graph queries, and LLM verbalization.",
    )
    kag_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/benchmark/benchmark.development.jsonl"),
    )
    kag_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/runs/hybrid-kag/development.predictions.jsonl"),
    )
    kag_parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/runs/hybrid-kag/development.summary.json"),
    )
    kag_parser.add_argument("--top-k", type=int, default=10)
    kag_parser.add_argument(
        "--max-graph-evidence",
        type=int,
        default=12,
        help="Maximum supporting triples exposed to the LLM verbalizer.",
    )
    kag_parser.add_argument("--endpoint", default=None)
    kag_parser.add_argument("--model", default=None)
    kag_parser.add_argument("--temperature", type=float, default=0.0)
    kag_parser.add_argument("--seed", type=int, default=42)
    kag_parser.add_argument("--max-tokens", type=int, default=1024)
    kag_parser.add_argument("--workers", type=int, default=4)
    kag_parser.add_argument("--max-retries", type=int, default=5)
    kag_parser.add_argument(
        "--ablation",
        choices=["none", "no-semantic", "no-evidence", "no-provenance"],
        default="none",
        help="Remove exactly one component from the full hybrid condition.",
    )
    kag_parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    kag_parser.add_argument(
        "--embedding-device",
        choices=["cpu", "cuda"],
        default="cpu",
    )
    results_parser = subparsers.add_parser(
        "qa-results-analyze",
        help="Run paired statistics and error analysis on frozen QA predictions.",
    )
    results_parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/qa-final-analysis.json"),
    )
    results_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/analysis/final-test"),
    )
    results_parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    results_parser.add_argument("--seed", type=int, default=42)
    challenge_analysis_parser = subparsers.add_parser(
        "qa-challenges-analyze",
        help="Compare frozen robustness and abstention results across systems.",
    )
    challenge_analysis_parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/qa-challenge-analysis.json"),
    )
    challenge_analysis_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/analysis/challenges"),
    )
    challenge_analysis_parser.add_argument(
        "--bootstrap-samples", type=int, default=10_000
    )
    challenge_analysis_parser.add_argument("--seed", type=int, default=42)
    archive_parser = subparsers.add_parser(
        "qa-results-archive",
        help="Verify and archive frozen QA benchmarks, predictions, and reports.",
    )
    archive_parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/qa-final-artifact.json"),
    )
    archive_parser.add_argument(
        "--output",
        type=Path,
        default=Path("releases/TSOTSAGraph-QA-final-v2.zip"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Execute an assistant command.

    Args:
        argv: Optional argument sequence used by tests or programmatic callers.
    """
    args = build_parser().parse_args(argv)
    settings = get_settings()
    command = args.command or "serve"
    if command == "serve":
        run_server()
        return
    if command == "config":
        print(json.dumps(settings.redacted(), indent=2, ensure_ascii=False))
        return

    integrity = verify_release_integrity(
        graph_file=settings.graph_file,
        manifest_file=settings.manifest_file,
        expected_version=settings.release_version,
    )
    if command == "verify-release":
        print(json.dumps(integrity.as_dict(), indent=2, ensure_ascii=False))
        return
    if command == "qa-results-analyze":
        from assistant.analysis.results import analyze_qa_results

        report = analyze_qa_results(
            config_file=args.config,
            output_dir=args.output_dir,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
            release=integrity.as_dict(),
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    if command == "qa-challenges-analyze":
        from assistant.analysis.challenges import analyze_challenge_results

        report = analyze_challenge_results(
            config_file=args.config,
            output_dir=args.output_dir,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
            release=integrity.as_dict(),
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    if command == "qa-results-archive":
        from assistant.analysis.archive import build_qa_artifact

        summary = build_qa_artifact(
            config_file=args.config,
            output_file=args.output,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "audit-population":
        graph = Graph().parse(settings.graph_file, format=settings.graph_format)
        report = {
            "release": integrity.as_dict(),
            "population": audit_benchmark_population(graph),
        }
        payload = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(f"{payload}\n", encoding="utf-8")
        print(payload)
        return
    if command == "benchmark-external-prepare":
        summary = prepare_external_questions(
            sources=tuple(parse_source_spec(value) for value in args.source),
            output_dir=args.output_dir,
            release=integrity.as_dict(),
            questions_file=args.questions,
            near_duplicate_threshold=args.near_duplicate_threshold,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "benchmark-supported-authoring-prepare":
        graph = Graph().parse(settings.graph_file, format=settings.graph_format)
        summary = prepare_supported_authoring(
            graph=graph,
            benchmark_file=args.benchmark,
            output_dir=args.output_dir,
            release=integrity.as_dict(),
            errata_file=args.errata,
            per_category=args.per_category,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "benchmark-supported-authoring-finalize":
        protocol_verification = verify_supported_protocol(
            protocol_file=args.protocol,
            release=integrity.as_dict(),
        )
        packet_specs = []
        for value in args.packet:
            if "=" not in value:
                raise ValueError("--packet must use AUTHOR_CODE=CSV_PATH.")
            author, path = value.split("=", 1)
            packet_specs.append((author.strip(), Path(path)))
        summary = finalize_supported_authoring(
            key_file=args.key,
            packet_specs=packet_specs,
            output_file=args.output,
            manifest_file=args.manifest,
            release=integrity.as_dict(),
        )
        summary["protocol_verification"] = protocol_verification
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "benchmark-supported-protocol-verify":
        summary = verify_supported_protocol(
            protocol_file=args.protocol,
            release=integrity.as_dict(),
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "benchmark-external-validate":
        graph = Graph().parse(settings.graph_file, format=settings.graph_format)
        summary = validate_external_gold(
            graph=graph,
            questions_file=args.questions,
            annotations_file=args.annotations,
            output_dir=args.output_dir,
            release=integrity.as_dict(),
            development_ratio=args.development_ratio,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if not summary["valid"]:
            raise SystemExit(1)
        return
    if command == "benchmark-external-audit":
        graph = Graph().parse(settings.graph_file, format=settings.graph_format)
        summary = audit_external_questions(
            graph=graph,
            questions_file=args.questions,
            audit_file=args.audit,
            annotations_file=args.annotations,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "benchmark-external-agreement-prepare":
        summary = prepare_external_agreement_sample(
            annotations_file=args.annotations,
            output_dir=args.output_dir,
            release=integrity.as_dict(),
            questions_file=args.questions,
            seed=args.seed,
            unsupported_count=args.unsupported_count,
            ambiguous_count=args.ambiguous_count,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "benchmark-external-agreement-evaluate":
        summary = evaluate_external_agreement(
            reference_file=args.reference,
            annotations_file=args.annotations,
            output_file=args.output,
            population_file=args.population,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "benchmark-quality-overlap-audit":
        summary = audit_factual_error_overlap(
            audit_file=args.audit,
            adjudications_file=args.adjudications,
            benchmark_files=tuple(args.benchmark),
            output_file=args.output,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if summary["qa_gold_contaminated"]:
            raise SystemExit(1)
        return
    if command == "external-qa-evaluate":
        from assistant.baselines.semantic_llm import OpenAICompatibleClient
        from assistant.kg.store import KnowledgeGraphStore
        from assistant.kg.mappings import load_component_mapping_aliases
        from assistant.retrieval.qdrant import QdrantSemanticRetriever

        questions = read_external_questions(args.input)
        needs_model = args.condition != "kg-query"
        needs_retrieval = args.condition in {"semantic-rag", "hybrid-kag"}
        needs_graph = args.condition in {"kg-query", "hybrid-kag"}
        endpoint = args.endpoint or settings.llm_endpoint
        model = args.model or settings.llm_model
        client = (
            OpenAICompatibleClient(
                endpoint=endpoint,
                model=model,
                api_key=settings.llm_api_key,
                temperature=args.temperature,
                seed=args.seed,
                max_tokens=args.max_tokens,
                timeout=settings.llm_timeout,
                max_retries=args.max_retries,
                enable_thinking=args.thinking,
            )
            if needs_model
            else None
        )
        retriever = (
            QdrantSemanticRetriever(
                replace(settings, embedding_device=args.embedding_device)
            )
            if needs_retrieval
            else None
        )
        graph_baseline = None
        if needs_graph:
            graph_store = KnowledgeGraphStore(
                graph_file=settings.graph_file,
                graph_format=settings.graph_format,
            )
            graph_baseline = KGQueryBaseline(
                graph_store,
                component_mapping_aliases=(
                    load_component_mapping_aliases(graph_store.graph, args.mapping_terms)
                    if args.mapping_terms
                    else None
                ),
            )
        summary = evaluate_external_qa(
            condition=args.condition,
            questions=questions,
            output_file=args.output,
            summary_file=args.summary,
            client=client,
            retriever=retriever,
            graph_baseline=graph_baseline,
            top_k=args.top_k,
            max_graph_evidence=args.max_graph_evidence,
            workers=args.workers,
            progress=lambda completed, total: print(
                f"[external-{args.condition}] evaluated {completed}/{total} questions",
                flush=True,
            ),
        )
        summary = {
            "release": integrity.as_dict(),
            "benchmark": {
                "file": args.input.name,
                "sha256": sha256_file(args.input),
                "question_count": len(questions),
            },
            "model": (
                {
                    "endpoint": endpoint,
                    "name": model,
                    "temperature": args.temperature,
                    "seed": args.seed,
                    "max_tokens": args.max_tokens,
                    "workers": args.workers,
                    "thinking": args.thinking,
                }
                if needs_model
                else None
            ),
            "index": retriever.verify_collection() if retriever else None,
            **summary,
        }
        args.summary.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    if command == "external-qa-analyze":
        from assistant.analysis.external import analyze_external_qa_results

        report = analyze_external_qa_results(
            config_file=args.config,
            output_dir=args.output_dir,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
            release=integrity.as_dict(),
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if command == "benchmark-generate":
        graph = Graph().parse(settings.graph_file, format=settings.graph_format)
        questions, summary = generate_benchmark_candidates(
            graph=graph,
            per_category=args.per_category,
            seed=args.seed,
            development_ratio=args.development_ratio,
        )
        write_benchmark_candidates(questions, args.output)
        split_counts = write_benchmark_splits(
            questions,
            development_output=args.development_output,
            test_output=args.test_output,
        )
        manifest = {
            "release": integrity.as_dict(),
            "benchmark_file": args.output.name,
            "benchmark_file_sha256": sha256_file(args.output),
            "question_count": len(questions),
            "partitions": {
                "development": {
                    "file": args.development_output.name,
                    "sha256": sha256_file(args.development_output),
                    "question_count": split_counts["development"],
                },
                "test": {
                    "file": args.test_output.name,
                    "sha256": sha256_file(args.test_output),
                    "question_count": split_counts["test"],
                },
            },
            "generation": summary,
        }
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(
            f"{json.dumps(manifest, indent=2, ensure_ascii=False)}\n",
            encoding="utf-8",
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return
    if command == "benchmark-validate":
        graph = Graph().parse(settings.graph_file, format=settings.graph_format)
        questions = read_benchmark_questions(args.input)
        report = validate_benchmark_candidates(
            graph=graph,
            questions=questions,
            input_file=args.input,
            manifest_file=args.manifest,
            progress=lambda completed, total: print(
                f"[benchmark] validated {completed}/{total} questions",
                flush=True,
            ),
        )
        report = {"release": integrity.as_dict(), **report}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            f"{json.dumps(report, indent=2, ensure_ascii=False)}\n",
            encoding="utf-8",
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if not report["valid"]:
            raise SystemExit(1)
        return
    if command == "benchmark-challenges-generate":
        graph = Graph().parse(settings.graph_file, format=settings.graph_format)
        questions = read_benchmark_questions(args.input)
        robustness_cases = generate_robustness_cases(
            graph=graph,
            questions=questions,
            count=args.robustness_count,
            seed=args.seed,
        )
        abstention_cases = generate_abstention_cases(
            graph=graph,
            questions=questions,
            count=args.abstention_count,
            seed=args.seed,
        )
        validation = validate_challenge_cases(
            questions=questions,
            robustness_cases=robustness_cases,
            abstention_cases=abstention_cases,
        )
        if not validation["valid"]:
            raise ValueError(
                "Generated benchmark challenges failed validation: "
                f"{validation['issues']}"
            )
        write_challenge_jsonl(robustness_cases, args.robustness_output)
        write_challenge_jsonl(abstention_cases, args.abstention_output)
        manifest = write_challenge_manifest(
            input_file=args.input,
            robustness_file=args.robustness_output,
            abstention_file=args.abstention_output,
            robustness_cases=robustness_cases,
            abstention_cases=abstention_cases,
            seed=args.seed,
            output_file=args.manifest,
            release_metadata=integrity.as_dict(),
            validation_report=validation,
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return
    if command == "kg-query-evaluate":
        from assistant.kg.store import KnowledgeGraphStore

        store = KnowledgeGraphStore(
            graph_file=settings.graph_file,
            graph_format=settings.graph_format,
        )
        baseline = KGQueryBaseline(store)
        questions = read_benchmark_questions(args.input)
        summary = evaluate_kg_query_baseline(
            baseline=baseline,
            questions=questions,
            output_file=args.output,
            summary_file=args.summary,
            progress=lambda completed, total: print(
                f"[kg-query] evaluated {completed}/{total} questions",
                flush=True,
            ),
        )
        summary = {
            "release": integrity.as_dict(),
            "benchmark": {
                "file": args.input.name,
                "sha256": sha256_file(args.input),
                "question_count": len(questions),
            },
            **summary,
        }
        summary["files"]["predictions_sha256"] = sha256_file(args.output)
        args.summary.write_text(
            f"{json.dumps(summary, indent=2, ensure_ascii=False)}\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "kg-query-challenges-evaluate":
        from assistant.kg.store import KnowledgeGraphStore

        store = KnowledgeGraphStore(
            graph_file=settings.graph_file,
            graph_format=settings.graph_format,
        )
        summary = evaluate_kg_query_challenges(
            baseline=KGQueryBaseline(store),
            robustness_cases=read_robustness_cases(args.robustness_input),
            abstention_cases=read_abstention_cases(args.abstention_input),
            clean_predictions_file=args.clean_predictions,
            robustness_output=args.robustness_output,
            abstention_output=args.abstention_output,
            summary_file=args.summary,
            progress=lambda phase, completed, total: print(
                f"[kg-query:{phase}] evaluated {completed}/{total} cases",
                flush=True,
            ),
        )
        summary = {
            "release": integrity.as_dict(),
            "inputs": {
                "robustness_sha256": sha256_file(args.robustness_input),
                "abstention_sha256": sha256_file(args.abstention_input),
                "clean_predictions_sha256": sha256_file(args.clean_predictions),
            },
            **summary,
        }
        summary["files"].update(
            {
                "robustness_predictions_sha256": sha256_file(
                    args.robustness_output
                ),
                "abstention_predictions_sha256": sha256_file(
                    args.abstention_output
                ),
            }
        )
        args.summary.write_text(
            f"{json.dumps(summary, indent=2, ensure_ascii=False)}\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "semantic-llm-challenges-evaluate":
        from assistant.baselines.challenge_evaluation import (
            abstention_benchmark_questions,
            robustness_benchmark_questions,
            summarize_generated_challenges,
            verify_clean_run_configuration,
        )
        from assistant.baselines.semantic_llm import (
            OpenAICompatibleClient,
            SYSTEM_PROMPT,
            evaluate_semantic_llm,
        )
        from assistant.retrieval.qdrant import QdrantSemanticRetriever

        endpoint = args.endpoint or settings.llm_endpoint
        model = args.model or settings.llm_model
        prompt_sha256 = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()
        verify_clean_run_configuration(
            summary_file=args.clean_summary,
            condition="semantic_rag",
            expected_model=model,
            expected_temperature=args.temperature,
            expected_seed=args.seed,
            expected_max_tokens=args.max_tokens,
            expected_thinking=args.thinking,
            expected_top_k=args.top_k,
            expected_prompt_sha256=prompt_sha256,
        )
        retrieval_settings = replace(
            settings,
            embedding_device=args.embedding_device,
        )
        retriever = QdrantSemanticRetriever(retrieval_settings)
        client = OpenAICompatibleClient(
            endpoint=endpoint,
            model=model,
            api_key=settings.llm_api_key,
            temperature=args.temperature,
            seed=args.seed,
            max_tokens=args.max_tokens,
            timeout=settings.llm_timeout,
            max_retries=args.max_retries,
            enable_thinking=args.thinking,
        )
        robustness_cases = read_robustness_cases(args.robustness_input)
        abstention_cases = read_abstention_cases(args.abstention_input)
        robustness_run_summary = args.robustness_output.with_name(
            f"{args.robustness_output.name}.run-summary.json"
        )
        abstention_run_summary = args.abstention_output.with_name(
            f"{args.abstention_output.name}.run-summary.json"
        )
        evaluate_semantic_llm(
            retriever=retriever,
            client=client,
            questions=robustness_benchmark_questions(robustness_cases),
            output_file=args.robustness_output,
            summary_file=robustness_run_summary,
            top_k=args.top_k,
            workers=args.workers,
            progress=lambda completed, total: print(
                f"[semantic-llm:robustness] evaluated {completed}/{total} cases",
                flush=True,
            ),
        )
        evaluate_semantic_llm(
            retriever=retriever,
            client=client,
            questions=abstention_benchmark_questions(abstention_cases),
            output_file=args.abstention_output,
            summary_file=abstention_run_summary,
            top_k=args.top_k,
            workers=args.workers,
            progress=lambda completed, total: print(
                f"[semantic-llm:abstention] evaluated {completed}/{total} cases",
                flush=True,
            ),
        )
        summary = summarize_generated_challenges(
            condition="semantic_rag",
            robustness_cases=robustness_cases,
            abstention_cases=abstention_cases,
            clean_predictions_file=args.clean_predictions,
            robustness_predictions_file=args.robustness_output,
            abstention_predictions_file=args.abstention_output,
            summary_file=args.summary,
        )
        summary = {
            "release": integrity.as_dict(),
            "index": retriever.verify_collection(),
            "inputs": {
                "robustness_sha256": sha256_file(args.robustness_input),
                "abstention_sha256": sha256_file(args.abstention_input),
                "clean_predictions_sha256": sha256_file(args.clean_predictions),
                "clean_summary_sha256": sha256_file(args.clean_summary),
            },
            "model": {
                "endpoint": endpoint,
                "name": model,
                "temperature": args.temperature,
                "seed": args.seed,
                "max_tokens": args.max_tokens,
                "workers": args.workers,
                "thinking": args.thinking,
                "embedding_device": args.embedding_device,
                "top_k": args.top_k,
                "system_prompt_sha256": prompt_sha256,
            },
            **summary,
        }
        summary["files"].update(
            {
                "robustness_predictions_sha256": sha256_file(
                    args.robustness_output
                ),
                "abstention_predictions_sha256": sha256_file(
                    args.abstention_output
                ),
                "robustness_run_summary": str(robustness_run_summary),
                "abstention_run_summary": str(abstention_run_summary),
            }
        )
        args.summary.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "hybrid-kag-challenges-evaluate":
        from assistant.baselines.challenge_evaluation import (
            abstention_benchmark_questions,
            robustness_benchmark_questions,
            summarize_generated_challenges,
            verify_clean_run_configuration,
        )
        from assistant.baselines.hybrid_kag import (
            KAG_SYSTEM_PROMPT,
            evaluate_hybrid_kag,
        )
        from assistant.baselines.semantic_llm import OpenAICompatibleClient
        from assistant.kg.store import KnowledgeGraphStore
        from assistant.retrieval.qdrant import QdrantSemanticRetriever

        endpoint = args.endpoint or settings.llm_endpoint
        model = args.model or settings.llm_model
        prompt_sha256 = hashlib.sha256(
            KAG_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest()
        verify_clean_run_configuration(
            summary_file=args.clean_summary,
            condition="hybrid_kag",
            expected_model=model,
            expected_temperature=args.temperature,
            expected_seed=args.seed,
            expected_max_tokens=args.max_tokens,
            expected_thinking=args.thinking,
            expected_top_k=args.top_k,
            expected_prompt_sha256=prompt_sha256,
            expected_max_graph_evidence=args.max_graph_evidence,
        )
        retrieval_settings = replace(
            settings,
            embedding_device=args.embedding_device,
        )
        retriever = QdrantSemanticRetriever(retrieval_settings)
        store = KnowledgeGraphStore(
            graph_file=settings.graph_file,
            graph_format=settings.graph_format,
        )
        client = OpenAICompatibleClient(
            endpoint=endpoint,
            model=model,
            api_key=settings.llm_api_key,
            temperature=args.temperature,
            seed=args.seed,
            max_tokens=args.max_tokens,
            timeout=settings.llm_timeout,
            max_retries=args.max_retries,
            enable_thinking=args.thinking,
        )
        robustness_cases = read_robustness_cases(args.robustness_input)
        abstention_cases = read_abstention_cases(args.abstention_input)
        robustness_run_summary = args.robustness_output.with_name(
            f"{args.robustness_output.name}.run-summary.json"
        )
        abstention_run_summary = args.abstention_output.with_name(
            f"{args.abstention_output.name}.run-summary.json"
        )
        graph_baseline = KGQueryBaseline(store)
        evaluate_hybrid_kag(
            retriever=retriever,
            graph_baseline=graph_baseline,
            client=client,
            questions=robustness_benchmark_questions(robustness_cases),
            output_file=args.robustness_output,
            summary_file=robustness_run_summary,
            top_k=args.top_k,
            max_graph_evidence=args.max_graph_evidence,
            workers=args.workers,
            progress=lambda completed, total: print(
                f"[hybrid-kag:robustness] evaluated {completed}/{total} cases",
                flush=True,
            ),
        )
        evaluate_hybrid_kag(
            retriever=retriever,
            graph_baseline=graph_baseline,
            client=client,
            questions=abstention_benchmark_questions(abstention_cases),
            output_file=args.abstention_output,
            summary_file=abstention_run_summary,
            top_k=args.top_k,
            max_graph_evidence=args.max_graph_evidence,
            workers=args.workers,
            progress=lambda completed, total: print(
                f"[hybrid-kag:abstention] evaluated {completed}/{total} cases",
                flush=True,
            ),
        )
        summary = summarize_generated_challenges(
            condition="hybrid_kag",
            robustness_cases=robustness_cases,
            abstention_cases=abstention_cases,
            clean_predictions_file=args.clean_predictions,
            robustness_predictions_file=args.robustness_output,
            abstention_predictions_file=args.abstention_output,
            summary_file=args.summary,
        )
        summary = {
            "release": integrity.as_dict(),
            "index": retriever.verify_collection(),
            "inputs": {
                "robustness_sha256": sha256_file(args.robustness_input),
                "abstention_sha256": sha256_file(args.abstention_input),
                "clean_predictions_sha256": sha256_file(args.clean_predictions),
                "clean_summary_sha256": sha256_file(args.clean_summary),
            },
            "model": {
                "endpoint": endpoint,
                "name": model,
                "temperature": args.temperature,
                "seed": args.seed,
                "max_tokens": args.max_tokens,
                "workers": args.workers,
                "thinking": args.thinking,
                "embedding_device": args.embedding_device,
                "top_k": args.top_k,
                "max_graph_evidence": args.max_graph_evidence,
                "system_prompt_sha256": prompt_sha256,
            },
            **summary,
        }
        summary["files"].update(
            {
                "robustness_predictions_sha256": sha256_file(
                    args.robustness_output
                ),
                "abstention_predictions_sha256": sha256_file(
                    args.abstention_output
                ),
                "robustness_run_summary": str(robustness_run_summary),
                "abstention_run_summary": str(abstention_run_summary),
            }
        )
        args.summary.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "semantic-search":
        from assistant.retrieval.qdrant import QdrantSemanticRetriever

        retriever = QdrantSemanticRetriever(settings)
        result = {
            "release": integrity.as_dict(),
            "index": retriever.verify_collection(),
            "question": args.question,
            "hits": [
                hit.as_dict()
                for hit in retriever.search(
                    question=args.question,
                    top_k=args.top_k,
                    section_type=args.section_type,
                )
            ],
        }
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if command == "semantic-retrieval-evaluate":
        from assistant.retrieval.evaluation import evaluate_semantic_retrieval
        from assistant.retrieval.qdrant import QdrantSemanticRetriever

        retrieval_settings = replace(
            settings,
            embedding_device=args.embedding_device,
        )
        retriever = QdrantSemanticRetriever(retrieval_settings)
        questions = read_benchmark_questions(args.input)
        summary = evaluate_semantic_retrieval(
            retriever=retriever,
            questions=questions,
            output_file=args.output,
            summary_file=args.summary,
            top_ks=args.top_ks or (1, 3, 5, 10),
            progress=lambda completed, total: print(
                f"[semantic-retrieval] evaluated {completed}/{total} questions",
                flush=True,
            ),
        )
        summary = {
            "release": integrity.as_dict(),
            "index": retriever.verify_collection(),
            "benchmark": {
                "file": args.input.name,
                "sha256": sha256_file(args.input),
                "question_count": len(questions),
            },
            "embedding": {
                "model": retrieval_settings.embedding_model,
                "revision": retrieval_settings.embedding_revision,
                "dimension": retrieval_settings.embedding_dimension,
                "device": retrieval_settings.embedding_device,
            },
            **summary,
        }
        summary["files"]["predictions_sha256"] = sha256_file(args.output)
        args.summary.write_text(
            f"{json.dumps(summary, indent=2, ensure_ascii=False)}\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "llm-only-evaluate":
        from assistant.baselines.llm_only import (
            LLM_ONLY_SYSTEM_PROMPT,
            evaluate_llm_only,
        )
        from assistant.baselines.semantic_llm import OpenAICompatibleClient

        endpoint = args.endpoint or settings.llm_endpoint
        model = args.model or settings.llm_model
        questions = read_benchmark_questions(args.input)
        summary = evaluate_llm_only(
            client=OpenAICompatibleClient(
                endpoint=endpoint,
                model=model,
                api_key=settings.llm_api_key,
                temperature=args.temperature,
                seed=args.seed,
                max_tokens=args.max_tokens,
                timeout=settings.llm_timeout,
                max_retries=args.max_retries,
                enable_thinking=args.thinking,
            ),
            questions=questions,
            output_file=args.output,
            summary_file=args.summary,
            workers=args.workers,
            progress=lambda completed, total: print(
                f"[llm-only] evaluated {completed}/{total} questions",
                flush=True,
            ),
        )
        summary = {
            "release": integrity.as_dict(),
            "benchmark": {
                "file": args.input.name,
                "sha256": sha256_file(args.input),
                "question_count": len(questions),
            },
            "model": {
                "endpoint": endpoint,
                "name": model,
                "temperature": args.temperature,
                "seed": args.seed,
                "max_tokens": args.max_tokens,
                "workers": args.workers,
                "thinking": args.thinking,
                "system_prompt_sha256": hashlib.sha256(
                    LLM_ONLY_SYSTEM_PROMPT.encode("utf-8")
                ).hexdigest(),
            },
            **summary,
        }
        summary["files"]["predictions_sha256"] = sha256_file(args.output)
        args.summary.write_text(
            f"{json.dumps(summary, indent=2, ensure_ascii=False)}\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "semantic-llm-evaluate":
        from assistant.baselines.semantic_llm import (
            OpenAICompatibleClient,
            SYSTEM_PROMPT,
            evaluate_semantic_llm,
        )
        from assistant.retrieval.qdrant import QdrantSemanticRetriever

        endpoint = args.endpoint or settings.llm_endpoint
        model = args.model or settings.llm_model
        retrieval_settings = replace(
            settings,
            embedding_device=args.embedding_device,
        )
        retriever = QdrantSemanticRetriever(retrieval_settings)
        questions = read_benchmark_questions(args.input)
        summary = evaluate_semantic_llm(
            retriever=retriever,
            client=OpenAICompatibleClient(
                endpoint=endpoint,
                model=model,
                api_key=settings.llm_api_key,
                temperature=args.temperature,
                seed=args.seed,
                max_tokens=args.max_tokens,
                timeout=settings.llm_timeout,
                max_retries=args.max_retries,
                enable_thinking=args.thinking,
            ),
            questions=questions,
            output_file=args.output,
            summary_file=args.summary,
            top_k=args.top_k,
            workers=args.workers,
            progress=lambda completed, total: print(
                f"[semantic-llm] evaluated {completed}/{total} questions",
                flush=True,
            ),
        )
        summary = {
            "release": integrity.as_dict(),
            "index": retriever.verify_collection(),
            "benchmark": {
                "file": args.input.name,
                "sha256": sha256_file(args.input),
                "question_count": len(questions),
            },
            "model": {
                "endpoint": endpoint,
                "name": model,
                "temperature": args.temperature,
                "seed": args.seed,
                "max_tokens": args.max_tokens,
                "workers": args.workers,
                "thinking": args.thinking,
                "embedding_device": args.embedding_device,
                "system_prompt_sha256": hashlib.sha256(
                    SYSTEM_PROMPT.encode("utf-8")
                ).hexdigest(),
            },
            **summary,
        }
        summary["files"]["predictions_sha256"] = sha256_file(args.output)
        args.summary.write_text(
            f"{json.dumps(summary, indent=2, ensure_ascii=False)}\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "semantic-llm-rescore":
        from assistant.baselines.semantic_llm import rescore_semantic_llm

        questions = read_benchmark_questions(args.benchmark)
        summary = rescore_semantic_llm(
            questions=questions,
            input_file=args.input,
            output_file=args.output,
            summary_file=args.summary,
        )
        summary = {
            "release": integrity.as_dict(),
            "benchmark": {
                "file": args.benchmark.name,
                "sha256": sha256_file(args.benchmark),
                "question_count": len(questions),
            },
            "source_predictions_sha256": sha256_file(args.input),
            **summary,
        }
        summary["files"]["predictions_sha256"] = sha256_file(args.output)
        args.summary.write_text(
            f"{json.dumps(summary, indent=2, ensure_ascii=False)}\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if command == "hybrid-kag-evaluate":
        from assistant.baselines.hybrid_kag import (
            KAG_SYSTEM_PROMPT,
            evaluate_hybrid_kag,
        )
        from assistant.baselines.semantic_llm import OpenAICompatibleClient
        from assistant.kg.store import KnowledgeGraphStore
        from assistant.retrieval.qdrant import QdrantSemanticRetriever

        endpoint = args.endpoint or settings.llm_endpoint
        model = args.model or settings.llm_model
        retrieval_settings = replace(
            settings,
            embedding_device=args.embedding_device,
        )
        retriever = (
            None
            if args.ablation == "no-semantic"
            else QdrantSemanticRetriever(retrieval_settings)
        )
        store = KnowledgeGraphStore(
            graph_file=settings.graph_file,
            graph_format=settings.graph_format,
        )
        questions = read_benchmark_questions(args.input)
        summary = evaluate_hybrid_kag(
            retriever=retriever,
            graph_baseline=KGQueryBaseline(store),
            client=OpenAICompatibleClient(
                endpoint=endpoint,
                model=model,
                api_key=settings.llm_api_key,
                temperature=args.temperature,
                seed=args.seed,
                max_tokens=args.max_tokens,
                timeout=settings.llm_timeout,
                max_retries=args.max_retries,
                enable_thinking=args.thinking,
            ),
            questions=questions,
            output_file=args.output,
            summary_file=args.summary,
            top_k=args.top_k,
            max_graph_evidence=args.max_graph_evidence,
            ablation=args.ablation,
            workers=args.workers,
            progress=lambda completed, total: print(
                f"[hybrid-kag] evaluated {completed}/{total} questions",
                flush=True,
            ),
        )
        summary = {
            "release": integrity.as_dict(),
            "index": retriever.verify_collection() if retriever else None,
            "benchmark": {
                "file": args.input.name,
                "sha256": sha256_file(args.input),
                "question_count": len(questions),
            },
            "model": {
                "endpoint": endpoint,
                "name": model,
                "temperature": args.temperature,
                "seed": args.seed,
                "max_tokens": args.max_tokens,
                "workers": args.workers,
                "thinking": args.thinking,
                "embedding_device": args.embedding_device,
                "max_graph_evidence": args.max_graph_evidence,
                "ablation": args.ablation,
                "system_prompt_sha256": hashlib.sha256(
                    KAG_SYSTEM_PROMPT.encode("utf-8")
                ).hexdigest(),
            },
            **summary,
        }
        summary["files"]["predictions_sha256"] = sha256_file(args.output)
        args.summary.write_text(
            f"{json.dumps(summary, indent=2, ensure_ascii=False)}\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    raise ValueError(f"Unsupported command: {command}")


if __name__ == "__main__":
    main()
