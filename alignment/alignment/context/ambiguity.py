"""Ambiguity-stratified evaluation of context-aware alignment decisions."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from alignment.context.evaluation import evaluate_ranked_rows, load_gold
from alignment.context.reranker import read_feature_rows
from alignment.context.splits import load_split_subjects


def evaluate_ambiguity_effect(
    candidate_file: Path,
    baseline_file: Path,
    method_file: Path,
    gold_file: Path,
    split_file: Path,
    output_dir: Path,
    partition: str = "test",
    lexical_margin_threshold: float = 0.0,
    bootstrap_samples: int = 10_000,
    seed: int = 42,
    task_name: str = "alignment",
) -> dict[str, object]:
    """Compare two methods within lexical-ambiguity strata.

    Role:
        Test whether graph context helps specifically when the lexical
        candidate generator cannot separate its two highest-scoring targets.
        Ambiguity is defined without consulting gold decisions or method
        outputs, preventing outcome-dependent subgroup construction.

    Args:
        candidate_file: Frozen lexical candidate JSONL containing ``score``.
        baseline_file: Label-only ranked predictions in the common schema.
        method_file: Context-aware ranked predictions in the common schema.
        gold_file: Expert-reviewed source-target decisions.
        split_file: Leakage-safe split manifest.
        output_dir: Directory receiving JSON, CSV, and Markdown reports.
        partition: Split partition to evaluate, normally ``test``.
        lexical_margin_threshold: Maximum top-two lexical score gap classified
            as ambiguous. The default zero denotes exact lexical ties.
        bootstrap_samples: Number of paired source-level bootstrap replicates.
        seed: Deterministic bootstrap seed.
        task_name: Human-readable task identifier included in reports.

    Returns:
        Ambiguity-stratified metrics, interaction effect, provenance, and
        generated artifact paths.

    Raises:
        ValueError: If parameters are invalid or an evaluated source is absent
            from candidates or either prediction file.
    """
    if lexical_margin_threshold < 0:
        raise ValueError("lexical_margin_threshold cannot be negative")
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")

    subjects = load_split_subjects(split_file, partition)
    gold = load_gold(gold_file)
    candidates = _group_candidates(read_feature_rows(candidate_file), "score")
    baseline = _group_candidates(read_feature_rows(baseline_file), "context_rank")
    method = _group_candidates(read_feature_rows(method_file), "context_rank")
    missing = {
        "candidates": subjects - set(candidates),
        "baseline": subjects - set(baseline),
        "method": subjects - set(method),
    }
    if any(missing.values()):
        details = ", ".join(
            f"{name}={len(values)}" for name, values in missing.items() if values
        )
        raise ValueError(f"Evaluated subjects missing from inputs: {details}")

    records = []
    for subject in sorted(subjects):
        lexical_margin = _lexical_margin(candidates[subject])
        baseline_outcome = _prediction_outcome(baseline[subject], gold.get(subject, {}))
        method_outcome = _prediction_outcome(method[subject], gold.get(subject, {}))
        ambiguous = (
            len(candidates[subject]) >= 2
            and lexical_margin is not None
            and lexical_margin <= lexical_margin_threshold
        )
        records.append({
            "task": task_name,
            "subject_iri": subject,
            "subject_label": str(candidates[subject][0].get("subject_label", "")),
            "candidate_count": len(candidates[subject]),
            "lexical_top_score": float(candidates[subject][0]["score"]),
            "lexical_margin": lexical_margin,
            "stratum": "ambiguous" if ambiguous else "non_ambiguous",
            "gold_has_match": baseline_outcome["gold_has_match"],
            "baseline_decision": baseline_outcome["decision"],
            "baseline_target_iri": baseline_outcome["target_iri"],
            "baseline_correct": baseline_outcome["correct"],
            "method_decision": method_outcome["decision"],
            "method_target_iri": method_outcome["target_iri"],
            "method_correct": method_outcome["correct"],
            "transition": _transition(
                bool(baseline_outcome["correct"]),
                bool(method_outcome["correct"]),
            ),
        })

    strata = {}
    for name in ("ambiguous", "non_ambiguous"):
        selected = [record for record in records if record["stratum"] == name]
        selected_subjects = {str(record["subject_iri"]) for record in selected}
        strata[name] = _stratum_report(
            selected,
            baseline_file,
            method_file,
            gold,
            selected_subjects,
            bootstrap_samples,
            seed + (0 if name == "ambiguous" else 1),
        )

    interaction = _interaction_interval(
        [record for record in records if record["stratum"] == "ambiguous"],
        [record for record in records if record["stratum"] == "non_ambiguous"],
        bootstrap_samples,
        seed + 2,
    )
    report: dict[str, object] = {
        "schema_version": 1,
        "task": task_name,
        "partition": partition,
        "ambiguity_definition": {
            "feature": "top-two frozen lexical candidate score margin",
            "threshold": lexical_margin_threshold,
            "requires_at_least_two_candidates": True,
            "uses_gold": False,
            "default_interpretation": (
                "exact lexical tie" if lexical_margin_threshold == 0 else
                "bounded lexical margin"
            ),
        },
        "subject_count": len(records),
        "strata": strata,
        "interaction": interaction,
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
        "provenance": {
            "candidates": _file_record(candidate_file),
            "baseline": _file_record(baseline_file),
            "method": _file_record(method_file),
            "gold": _file_record(gold_file),
            "split": _file_record(split_file),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_file = output_dir / "ambiguity-evaluation.json"
    csv_file = output_dir / "ambiguity-decisions.csv"
    markdown_file = output_dir / "ambiguity-evaluation.md"
    json_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_records(csv_file, records)
    markdown_file.write_text(_markdown(report), encoding="utf-8")
    return {
        **report,
        "artifacts": [str(json_file), str(csv_file), str(markdown_file)],
    }


def summarize_ambiguity_reports(
    report_files: list[Path],
    output_dir: Path,
) -> dict[str, object]:
    """Aggregate task-level ambiguity reports without recomputing metrics.

    Role:
        Produce a publication-ready cross-task table from immutable evaluation
        reports while retaining a checksum for every contributing artifact.

    Args:
        report_files: Task-level ``ambiguity-evaluation.json`` files.
        output_dir: Directory receiving aggregate JSON, CSV, and Markdown files.

    Returns:
        Aggregate rows, input provenance, and generated artifact paths.

    Raises:
        ValueError: If no report is supplied or a report has an unsupported
            schema version.
    """
    if not report_files:
        raise ValueError("At least one ambiguity report is required")

    rows = []
    provenance = []
    for path in report_files:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("schema_version") != 1:
            raise ValueError(f"Unsupported ambiguity report schema: {path}")
        row: dict[str, object] = {
            "task": report["task"],
            "partition": report["partition"],
            "subject_count": report["subject_count"],
        }
        for name in ("ambiguous", "non_ambiguous"):
            metric = report["strata"][name]
            prefix = "amb" if name == "ambiguous" else "nonamb"
            row[f"{prefix}_n"] = metric["subject_count"]
            row[f"{prefix}_baseline_accuracy"] = (
                metric["baseline"]["accuracy"] if metric["baseline"] else None
            )
            row[f"{prefix}_context_accuracy"] = (
                metric["method"]["accuracy"] if metric["method"] else None
            )
            row[f"{prefix}_accuracy_delta"] = metric["accuracy_delta"]
            row[f"{prefix}_corrections"] = metric["transitions"].get(
                "correction", 0
            )
            row[f"{prefix}_regressions"] = metric["transitions"].get(
                "regression", 0
            )
            row[f"{prefix}_mcnemar_exact_p"] = metric["mcnemar_exact_p"]
        interaction = report.get("interaction")
        row["interaction_delta"] = (
            interaction["accuracy_delta_difference"] if interaction else None
        )
        row["interaction_ci_lower"] = (
            interaction["confidence_interval_95"]["lower"] if interaction else None
        )
        row["interaction_ci_upper"] = (
            interaction["confidence_interval_95"]["upper"] if interaction else None
        )
        rows.append(row)
        provenance.append(_file_record(path))

    rows.sort(key=lambda row: str(row["task"]))
    aggregate = {
        "schema_version": 1,
        "study": "lexical-ambiguity-stratified-context-evaluation",
        "task_count": len(rows),
        "rows": rows,
        "provenance": provenance,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_file = output_dir / "ambiguity-summary.json"
    csv_file = output_dir / "ambiguity-summary.csv"
    markdown_file = output_dir / "ambiguity-summary.md"
    json_file.write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with csv_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    markdown_file.write_text(_summary_markdown(rows), encoding="utf-8")
    return {
        **aggregate,
        "artifacts": [str(json_file), str(csv_file), str(markdown_file)],
    }


def _group_candidates(
    rows: list[dict[str, object]],
    rank_field: str,
) -> dict[str, list[dict[str, object]]]:
    """Group rows by source and apply deterministic task-specific ordering.

    Args:
        rows: Candidate or ranked prediction rows.
        rank_field: ``score`` for lexical candidates or ``context_rank`` for
            method outputs.

    Returns:
        Rows grouped by source IRI and sorted from best to worst.
    """
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["subject_iri"])].append(row)
    for values in grouped.values():
        if rank_field == "score":
            values.sort(
                key=lambda row: (-float(row["score"]), str(row["target_iri"]))
            )
        else:
            values.sort(
                key=lambda row: (int(row[rank_field]), str(row["target_iri"]))
            )
    return dict(grouped)


def _lexical_margin(rows: list[dict[str, object]]) -> float | None:
    """Return the top-two lexical score gap for one source.

    Args:
        rows: Lexical candidates ordered by decreasing score.

    Returns:
        Top-two score gap, or ``None`` when no margin can be computed.
    """
    if len(rows) < 2:
        return None
    return float(rows[0]["score"]) - float(rows[1]["score"])


def _prediction_outcome(
    rows: list[dict[str, object]],
    gold_pairs: dict[str, str],
) -> dict[str, object]:
    """Evaluate one source-level prediction including valid abstention.

    Args:
        rows: Ranked method rows for one source.
        gold_pairs: Reviewed target statuses for the source.

    Returns:
        Decision, selected target, gold-match presence, and correctness.
    """
    accepted = {target for target, status in gold_pairs.items() if status == "accepted"}
    top = rows[0]
    decision = str(top.get("context_decision", ""))
    target = str(top.get("target_iri", ""))
    correct = (
        (decision == "accepted" and target in accepted)
        or (decision == "abstained" and not accepted)
    )
    return {
        "decision": decision,
        "target_iri": target,
        "gold_has_match": bool(accepted),
        "correct": correct,
    }


def _transition(baseline_correct: bool, method_correct: bool) -> str:
    """Name the paired correctness transition between two methods.

    Args:
        baseline_correct: Whether the label-only baseline was correct.
        method_correct: Whether the context-aware method was correct.

    Returns:
        Correction, regression, stable-correct, or stable-error label.
    """
    if not baseline_correct and method_correct:
        return "correction"
    if baseline_correct and not method_correct:
        return "regression"
    return "stable_correct" if baseline_correct else "stable_error"


def _stratum_report(
    records: list[dict[str, object]],
    baseline_file: Path,
    method_file: Path,
    gold: dict[str, dict[str, str]],
    subjects: set[str],
    bootstrap_samples: int,
    seed: int,
) -> dict[str, object]:
    """Compute classification and paired-effect metrics for one stratum.

    Args:
        records: Source-level records in the stratum.
        baseline_file: Label-only prediction file.
        method_file: Context-aware prediction file.
        gold: Complete reviewed decisions.
        subjects: Source IRIs in the stratum.
        bootstrap_samples: Paired bootstrap replicate count.
        seed: Stratum-specific random seed.

    Returns:
        Accuracy, F1, transitions, confidence interval, and McNemar result.
    """
    if not records:
        return {
            "subject_count": 0,
            "baseline": None,
            "method": None,
            "accuracy_delta": None,
            "accuracy_delta_ci_95": None,
            "transitions": {},
            "mcnemar_exact_p": None,
        }
    baseline_rows = read_feature_rows(baseline_file)
    method_rows = read_feature_rows(method_file)
    baseline_metrics = evaluate_ranked_rows(baseline_rows, gold, subjects)
    method_metrics = evaluate_ranked_rows(method_rows, gold, subjects)
    baseline_correct = sum(bool(record["baseline_correct"]) for record in records)
    method_correct = sum(bool(record["method_correct"]) for record in records)
    corrections = sum(record["transition"] == "correction" for record in records)
    regressions = sum(record["transition"] == "regression" for record in records)
    return {
        "subject_count": len(records),
        "baseline": {
            "accuracy": baseline_correct / len(records),
            "precision": baseline_metrics["precision"],
            "recall": baseline_metrics["recall"],
            "f1": baseline_metrics["f1"],
            "coverage": baseline_metrics["coverage"],
        },
        "method": {
            "accuracy": method_correct / len(records),
            "precision": method_metrics["precision"],
            "recall": method_metrics["recall"],
            "f1": method_metrics["f1"],
            "coverage": method_metrics["coverage"],
        },
        "accuracy_delta": (method_correct - baseline_correct) / len(records),
        "accuracy_delta_ci_95": _bootstrap_delta(
            records, bootstrap_samples, seed
        ),
        "transitions": {
            label: sum(record["transition"] == label for record in records)
            for label in (
                "correction", "regression", "stable_correct", "stable_error"
            )
        },
        "mcnemar_exact_p": _exact_mcnemar(corrections, regressions),
    }


def _bootstrap_delta(
    records: list[dict[str, object]],
    samples: int,
    seed: int,
) -> dict[str, float]:
    """Bootstrap the paired accuracy difference over source entities.

    Args:
        records: Source-level paired correctness records.
        samples: Number of bootstrap replicates.
        seed: Deterministic random seed.

    Returns:
        Percentile 95% interval with lower and upper bounds.
    """
    rng = random.Random(seed)
    values = []
    for _ in range(samples):
        selected = [rng.choice(records) for _ in records]
        values.append(
            sum(
                int(bool(row["method_correct"]))
                - int(bool(row["baseline_correct"]))
                for row in selected
            ) / len(selected)
        )
    return {"lower": _percentile(values, 0.025), "upper": _percentile(values, 0.975)}


def _interaction_interval(
    ambiguous: list[dict[str, object]],
    non_ambiguous: list[dict[str, object]],
    samples: int,
    seed: int,
) -> dict[str, object] | None:
    """Estimate the difference between ambiguous and non-ambiguous gains.

    Args:
        ambiguous: Paired records with lexical ambiguity.
        non_ambiguous: Remaining paired records.
        samples: Number of stratified bootstrap replicates.
        seed: Deterministic random seed.

    Returns:
        Interaction estimate and percentile interval, or ``None`` when either
        stratum is empty.
    """
    if not ambiguous or not non_ambiguous:
        return None
    rng = random.Random(seed)

    def delta(rows: list[dict[str, object]]) -> float:
        return sum(
            int(bool(row["method_correct"])) - int(bool(row["baseline_correct"]))
            for row in rows
        ) / len(rows)

    estimate = delta(ambiguous) - delta(non_ambiguous)
    values = []
    for _ in range(samples):
        sampled_ambiguous = [rng.choice(ambiguous) for _ in ambiguous]
        sampled_non = [rng.choice(non_ambiguous) for _ in non_ambiguous]
        values.append(delta(sampled_ambiguous) - delta(sampled_non))
    return {
        "accuracy_delta_difference": estimate,
        "confidence_interval_95": {
            "lower": _percentile(values, 0.025),
            "upper": _percentile(values, 0.975),
        },
    }


def _exact_mcnemar(corrections: int, regressions: int) -> float:
    """Compute the two-sided exact McNemar binomial p-value.

    Args:
        corrections: Baseline-wrong and method-correct pairs.
        regressions: Baseline-correct and method-wrong pairs.

    Returns:
        Exact two-sided p-value, capped at one.
    """
    discordant = corrections + regressions
    if discordant == 0:
        return 1.0
    lower = min(corrections, regressions)
    probability = 2 * sum(
        math.comb(discordant, index) for index in range(lower + 1)
    ) / (2 ** discordant)
    return min(1.0, probability)


def _percentile(values: list[float], probability: float) -> float:
    """Return a linearly interpolated percentile.

    Args:
        values: Numeric observations.
        probability: Quantile probability between zero and one.

    Returns:
        Interpolated percentile.
    """
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _write_records(path: Path, records: list[dict[str, object]]) -> None:
    """Write auditable source-level ambiguity decisions.

    Args:
        path: Destination CSV.
        records: Source-level evaluation rows.

    Returns:
        None.
    """
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def _markdown(report: dict[str, object]) -> str:
    """Render a concise ambiguity report for inspection.

    Args:
        report: Complete machine-readable report.

    Returns:
        Markdown summary of both strata and the interaction effect.
    """
    lines = [
        f"# Ambiguity Evaluation: {report['task']}",
        "",
        "Ambiguity is defined before evaluation from the frozen lexical scores; "
        "gold labels and method outputs are not used.",
        "",
        "| Stratum | N | Baseline accuracy | Context accuracy | Delta | Corrections / regressions | Exact McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metric in report["strata"].items():
        if metric["subject_count"] == 0:
            lines.append(f"| {name} | 0 | -- | -- | -- | -- | -- |")
            continue
        transitions = metric["transitions"]
        lines.append(
            f"| {name} | {metric['subject_count']} | "
            f"{metric['baseline']['accuracy']:.1%} | "
            f"{metric['method']['accuracy']:.1%} | "
            f"{metric['accuracy_delta']:+.1%} | "
            f"{transitions['correction']} / {transitions['regression']} | "
            f"{metric['mcnemar_exact_p']:.4g} |"
        )
    if report["interaction"]:
        interaction = report["interaction"]
        interval = interaction["confidence_interval_95"]
        lines.extend([
            "",
            "Ambiguity interaction (ambiguous delta minus non-ambiguous delta): "
            f"{interaction['accuracy_delta_difference']:+.1%} "
            f"(95% CI {interval['lower']:+.1%} to {interval['upper']:+.1%}).",
        ])
    return "\n".join(lines) + "\n"


def _summary_markdown(rows: list[dict[str, object]]) -> str:
    """Render the cross-task ambiguity comparison table.

    Args:
        rows: Normalized aggregate rows ordered by task name.

    Returns:
        Markdown table reporting accuracy and paired changes by stratum.
    """
    lines = [
        "# Cross-task Ambiguity Evaluation",
        "",
        "Ambiguous sources have an exact tie between their two highest frozen "
        "lexical scores. Values are label-only accuracy to context-aware accuracy.",
        "",
        "| Task | Ambiguous N | Ambiguous accuracy | Delta | Corrections / regressions | McNemar p | Non-ambiguous N | Non-ambiguous accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        ambiguous_accuracy = _accuracy_pair(
            row["amb_baseline_accuracy"], row["amb_context_accuracy"]
        )
        non_ambiguous_accuracy = _accuracy_pair(
            row["nonamb_baseline_accuracy"], row["nonamb_context_accuracy"]
        )
        delta = (
            "--" if row["amb_accuracy_delta"] is None
            else f"{float(row['amb_accuracy_delta']):+.1%}"
        )
        p_value = (
            "--" if row["amb_mcnemar_exact_p"] is None
            else f"{float(row['amb_mcnemar_exact_p']):.4g}"
        )
        lines.append(
            f"| {row['task']} | {row['amb_n']} | {ambiguous_accuracy} | "
            f"{delta} | {row['amb_corrections']} / {row['amb_regressions']} | "
            f"{p_value} | {row['nonamb_n']} | {non_ambiguous_accuracy} |"
        )
    return "\n".join(lines) + "\n"


def _accuracy_pair(baseline: object, method: object) -> str:
    """Format a baseline-to-method accuracy pair for Markdown.

    Args:
        baseline: Baseline accuracy or ``None``.
        method: Context-aware accuracy or ``None``.

    Returns:
        Percentage pair or an unavailable marker.
    """
    if baseline is None or method is None:
        return "--"
    return f"{float(baseline):.1%} to {float(method):.1%}"


def _file_record(path: Path) -> dict[str, object]:
    """Record path, size, and checksum for one experiment input.

    Args:
        path: Existing input artifact.

    Returns:
        File provenance dictionary.
    """
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
