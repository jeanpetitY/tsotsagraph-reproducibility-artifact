"""Summarize established matcher baselines on the frozen NCIt proxy task."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


INTERNAL_REPORTS = (
    ("Lexical", "candidate-constrained", "ncit_component_lexical_test.json"),
    ("Embedding", "candidate-constrained", "ncit_component_embedding_test.json"),
    ("Qwen3-8B label-only", "candidate-constrained", "ncit_component_llm_qwen3_8b_test.json"),
    ("Qwen3-8B + context", "candidate-constrained", "ncit_component_llm_context_qwen3_8b_test.json"),
)

EXTERNAL_REPORTS = (
    ("OntoAligner fuzzy", "ontoaligner-fuzzy"),
    ("OntoAligner TF-IDF", "ontoaligner-tfidf"),
    ("OntoAligner SBERT", "ontoaligner-sbert-minilm"),
    ("OLaLa + Qwen3-8B", "ontoaligner-olala-qwen3-8b"),
    ("LogMap 4.0", "logmap-4.0"),
    ("BERTMapLt 0.9.3", "bertmaplt-0.9.3"),
)


def main() -> None:
    """Combine metrics and compute paired exact tests against the proposed method."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-dir", default="../data/evaluation")
    parser.add_argument(
        "--results-dir",
        default="../data/established_matchers/results/ncit-components",
    )
    parser.add_argument(
        "--gold",
        default="../data/gold/ncit/ncit_component_reviewed.csv",
    )
    parser.add_argument(
        "--proposed-predictions",
        default="../data/context/ncit_component_llm_context_qwen3_8b_test.jsonl",
    )
    parser.add_argument(
        "--proposed-report",
        default=None,
        help="Optional evaluation JSON for a complete-vocabulary proposed run.",
    )
    parser.add_argument(
        "--proposed-name",
        default="Qwen3-8B + context",
    )
    parser.add_argument(
        "--proposed-scope",
        default="candidate-constrained",
    )
    parser.add_argument(
        "--split",
        default="../data/splits/ncit_component_split.json",
    )
    parser.add_argument(
        "--output-dir",
        default="../data/evaluation/established_matchers/ncit-components",
    )
    args = parser.parse_args()

    evaluation_dir = Path(args.evaluation_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, scope, filename in INTERNAL_REPORTS:
        report = _load_json(evaluation_dir / filename)
        rows.append(_row(name, "internal comparator", scope, report, filename))
    external_predictions = {}
    for name, dirname in EXTERNAL_REPORTS:
        directory = results_dir / dirname
        report = _load_json(directory / "evaluation.json")
        rows.append(
            _row(
                name,
                "established matcher",
                "complete target vocabulary",
                report["metrics"],
                f"{dirname}/evaluation.json",
            )
        )
        external_predictions[name] = _read_rank_one(directory / "predictions.jsonl")

    if args.proposed_report:
        proposed_report = Path(args.proposed_report).resolve()
        rows.append(
            _row(
                args.proposed_name,
                "proposed method",
                args.proposed_scope,
                _load_json(proposed_report),
                str(proposed_report),
            )
        )

    proposed, _ = _read_context_predictions(
        Path(args.proposed_predictions).resolve()
    )
    split = _load_json(Path(args.split).resolve())
    test_sources = set(split["test"]["subjects"])
    proposed = {
        source: target for source, target in proposed.items() if source in test_sources
    }
    gold = {
        source: targets
        for source, targets in _read_gold(Path(args.gold).resolve()).items()
        if source in test_sources
    }
    paired = [
        _paired_comparison(name, predictions, proposed, gold)
        for name, predictions in external_predictions.items()
    ]
    payload = {
        "schema_version": 1,
        "task": "NCIt food-component test partition",
        "source_count": 110,
        "gold_positive_count": len(gold),
        "common_protocol": (
            "One prediction per TSOTSA source; abstention is permitted. Precision, "
            "recall, F1, coverage, and top-one accuracy use the same frozen gold."
        ),
        "scope_warning": _scope_warning(args.proposed_scope),
        "results": rows,
        "paired_against_proposed_on_gold_positive_sources": paired,
        "not_executed": [
            {
                "system": "PARIS",
                "reason": (
                    "PARIS requires populated relational knowledge graphs to estimate "
                    "instance, relation, and class equivalences. The reversible benchmark "
                    "proxy contains class declarations and annotations only, while the "
                    "original task predicts rdf:type from TSOTSA individuals to NCIt "
                    "classes; coercing it into PARIS would evaluate a different task."
                ),
            },
            {
                "system": "BERTMap full",
                "reason": (
                    "A feasibility run generated 3,506,082 positive and 14,024,544 "
                    "negative intra-ontology examples before fine-tuning. Three default "
                    "epochs would process more than 52 million examples for 110 test "
                    "sources, so the run was stopped before training and no metric is "
                    "reported. BERTMapLt is reported instead."
                ),
            },
        ],
    }
    payload["paired_against_qwen_context_on_gold_positive_sources"] = paired
    json_file = output_dir / "results.json"
    csv_file = output_dir / "results.csv"
    markdown_file = output_dir / "results.md"
    json_file.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_csv(csv_file, rows)
    markdown_file.write_text(_markdown(payload), encoding="utf-8")
    print(json.dumps({
        "results": str(json_file),
        "table": str(csv_file),
        "report": str(markdown_file),
        "system_count": len(rows),
    }, indent=2))


def _row(
    name: str,
    family: str,
    scope: str,
    metrics: dict[str, object],
    source: str,
) -> dict[str, object]:
    """Normalize one native evaluation report into the common table schema."""
    return {
        "system": name,
        "family": family,
        "candidate_scope": scope,
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "coverage": float(metrics["coverage"]),
        "top1_accuracy": float(metrics.get("top1_accuracy", metrics.get("hits_at_1", 0.0))),
        "candidate_recall_at_k": float(
            metrics.get("candidate_recall_at_k", metrics.get("hits_at_5", 0.0))
        ),
        "report": source,
    }


def _read_gold(path: Path) -> dict[str, set[str]]:
    """Load accepted target IRIs for every positive source in the test gold."""
    gold: dict[str, set[str]] = {}
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["status"].strip().lower() == "accepted":
                gold.setdefault(row["subject_iri"], set()).add(row["target_iri"])
    return gold


def _read_rank_one(path: Path) -> dict[str, str]:
    """Load top-one original-IRI predictions from a matcher JSONL file."""
    predictions = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if int(row.get("rank", 1)) == 1:
                predictions[row["source_iri"]] = row["target_iri"]
    return predictions


def _read_context_predictions(path: Path) -> tuple[dict[str, str], set[str]]:
    """Load accepted Qwen predictions and its complete test source universe."""
    predictions = {}
    sources = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            sources.add(row["subject_iri"])
            if row.get("context_decision") == "accepted":
                predictions[row["subject_iri"]] = row["target_iri"]
    return predictions, sources


def _paired_comparison(
    baseline_name: str,
    baseline: dict[str, str],
    proposed: dict[str, str],
    gold: dict[str, set[str]],
) -> dict[str, object]:
    """Compute an exact paired McNemar test over gold-positive sources."""
    corrections = 0
    regressions = 0
    baseline_correct = 0
    proposed_correct = 0
    for source, accepted_targets in gold.items():
        baseline_ok = baseline.get(source) in accepted_targets
        proposed_ok = proposed.get(source) in accepted_targets
        baseline_correct += int(baseline_ok)
        proposed_correct += int(proposed_ok)
        corrections += int(proposed_ok and not baseline_ok)
        regressions += int(baseline_ok and not proposed_ok)
    return {
        "baseline": baseline_name,
        "n": len(gold),
        "baseline_correct": baseline_correct,
        "proposed_correct": proposed_correct,
        "accuracy_delta": (proposed_correct - baseline_correct) / len(gold),
        "proposed_corrections": corrections,
        "proposed_regressions": regressions,
        "mcnemar_exact_two_sided_p": _exact_binomial_two_sided(corrections, regressions),
    }


def _scope_warning(proposed_scope: str) -> str:
    """Describe comparability and the remaining relevance-pool limitation.

    Args:
        proposed_scope: Search scope declared for the proposed predictions.

    Returns:
        Human-readable interpretation constraint for the result table.
    """
    if proposed_scope == "complete target vocabulary":
        return (
            "The proposed pipeline and established matchers search the same complete "
            "209,910-concept NCIt snapshot. Relevance judgments were originally "
            "constructed from a lexical pool, so novel outputs still require a "
            "method-blind pooled audit before an unqualified superiority claim."
        )
    return (
        "Internal methods rerank the frozen lexical candidate pool; established "
        "matchers search the complete 209,910-concept target proxy."
    )


def _exact_binomial_two_sided(left: int, right: int) -> float:
    """Return the two-sided exact McNemar p-value for discordant pairs."""
    discordant = left + right
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, index) * (0.5**discordant)
        for index in range(0, min(left, right) + 1)
    )
    return min(1.0, 2 * tail)


def _load_json(path: Path) -> dict[str, object]:
    """Load one JSON object from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write normalized system results as a reproducible CSV table."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _markdown(payload: dict[str, object]) -> str:
    """Render the common results and paired tests as Markdown."""
    lines = [
        "# Established Matcher Comparison",
        "",
        str(payload["common_protocol"]),
        "",
        f"**Important:** {payload['scope_warning']}",
        "",
        "| System | Scope | Precision | Recall | F1 | Coverage | Top-1 | Recall@k |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["results"]:
        lines.append(
            f"| {row['system']} | {row['candidate_scope']} | "
            f"{row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | "
            f"{row['coverage']:.3f} | {row['top1_accuracy']:.3f} | "
            f"{row['candidate_recall_at_k']:.3f} |"
        )
    lines.extend([
        "",
        "## Paired comparison with Qwen3-8B + context",
        "",
        "The exact McNemar tests use only the 93 gold-positive test sources.",
        "",
        "| Baseline | Baseline correct | Proposed correct | Delta | Corrected | Regressed | p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in payload["paired_against_proposed_on_gold_positive_sources"]:
        lines.append(
            f"| {row['baseline']} | {row['baseline_correct']} | "
            f"{row['proposed_correct']} | {row['accuracy_delta']:+.3f} | "
            f"{row['proposed_corrections']} | {row['proposed_regressions']} | "
            f"{row['mcnemar_exact_two_sided_p']:.6g} |"
        )
    lines.extend(["", "## Applicability exclusions", ""])
    for item in payload["not_executed"]:
        lines.append(f"- **{item['system']}:** {item['reason']}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
