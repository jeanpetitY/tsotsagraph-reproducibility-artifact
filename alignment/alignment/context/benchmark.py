import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from alignment.context.evaluation import load_gold
from alignment.context.reranker import read_feature_rows
from alignment.context.splits import load_split_subjects


METRICS = ("precision", "recall", "f1", "coverage", "hits_at_1", "hits_at_5", "mrr")


def run_benchmark(
    config_file: Path,
    output_dir: Path,
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> dict[str, object]:
    """Run a reproducible multi-task alignment benchmark.

    Args:
        config_file: JSON experiment manifest listing gold reviews, fixed
            splits, and ranked outputs for every evaluated method.
        output_dir: Directory receiving JSON, CSV, Markdown, and error files.
        bootstrap_samples: Number of paired subject-level bootstrap samples
            used to estimate confidence intervals and method differences.
        seed: Random seed controlling every bootstrap operation.

    Returns:
        Complete benchmark report including provenance, metrics, confidence
        intervals, paired comparisons, and aggregate results.
    """
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    config = json.loads(config_file.read_text(encoding="utf-8"))
    base_dir = config_file.parent
    task_reports = []
    all_errors = []
    pooled: dict[str, list[dict[str, object]]] = defaultdict(list)

    for task_index, task in enumerate(config.get("tasks", [])):
        task_name = _required_text(task, "name")
        gold_reference = _required_text(task, "gold_file")
        split_reference = _required_text(task, "split_file")
        gold_file = _resolve(base_dir, gold_reference)
        split_file = _resolve(base_dir, split_reference)
        partition = str(task.get("partition", "test"))
        subjects = load_split_subjects(split_file, partition)
        gold = load_gold(gold_file)
        _validate_gold(task_name, gold_file, gold, subjects)
        method_reports = []
        outcomes_by_method = {}

        for method_index, method in enumerate(task.get("methods", [])):
            method_name = _required_text(method, "name")
            ranked_reference = _required_text(method, "ranked_file")
            ranked_file = _resolve(base_dir, ranked_reference)
            outcomes = _build_outcomes(
                read_feature_rows(ranked_file), gold, subjects
            )
            outcomes_by_method[method_name] = outcomes
            pooled[method_name].extend(outcomes)
            metrics = _summarize(outcomes)
            intervals = _bootstrap_intervals(
                outcomes,
                bootstrap_samples,
                seed + task_index * 1009 + method_index,
            )
            errors = _error_rows(task_name, method_name, outcomes)
            all_errors.extend(errors)
            method_reports.append(
                {
                    "name": method_name,
                    "ranked_file": ranked_reference,
                    "ranked_file_sha256": _sha256(ranked_file),
                    "metrics": metrics,
                    "confidence_intervals_95": intervals,
                    "error_count": len(errors),
                    "error_types": dict(sorted(Counter(row["error_type"] for row in errors).items())),
                }
            )

        baseline = str(task.get("baseline", "lexical"))
        comparisons = _build_task_comparisons(
            task,
            outcomes_by_method,
            baseline,
            bootstrap_samples,
            seed + task_index * 2039,
        )
        task_reports.append(
            {
                "name": task_name,
                "gold_file": gold_reference,
                "gold_file_sha256": _sha256(gold_file),
                "split_file": split_reference,
                "split_file_sha256": _sha256(split_file),
                "partition": partition,
                "subject_count": len(subjects),
                "baseline": baseline,
                "methods": method_reports,
                "paired_comparisons": comparisons,
            }
        )

    aggregate_methods = []
    for method_index, (method_name, outcomes) in enumerate(sorted(pooled.items())):
        aggregate_methods.append(
            {
                "name": method_name,
                "task_count": sum(
                    any(method["name"] == method_name for method in task["methods"])
                    for task in task_reports
                ),
                "metrics": _summarize(outcomes),
                "confidence_intervals_95": _bootstrap_intervals(
                    outcomes,
                    bootstrap_samples,
                    seed + 100_000 + method_index,
                ),
            }
        )

    report = {
        "schema_version": 1,
        "experiment": config.get("experiment", config_file.stem),
        "protocol": config.get("protocol", {}),
        "config_file": str(config_file),
        "config_file_sha256": _sha256(config_file),
        "bootstrap": {
            "unit": "source_entity",
            "samples": bootstrap_samples,
            "confidence_level": 0.95,
            "seed": seed,
            "interval": "percentile",
        },
        "tasks": task_reports,
        "micro_aggregate": aggregate_methods,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_results_csv(task_reports, output_dir / "results.csv")
    _write_markdown(report, output_dir / "results.md")
    _write_jsonl(all_errors, output_dir / "errors.jsonl")
    return {
        "output_dir": str(output_dir),
        "task_count": len(task_reports),
        "method_evaluations": sum(len(task["methods"]) for task in task_reports),
        "error_count": len(all_errors),
        "artifacts": [
            str(output_dir / name)
            for name in ("benchmark.json", "results.csv", "results.md", "errors.jsonl")
        ],
    }


def _build_task_comparisons(
    task: dict[str, object],
    outcomes_by_method: dict[str, list[dict[str, object]]],
    default_baseline: str,
    samples: int,
    seed: int,
) -> list[dict[str, object]]:
    """Build explicitly requested paired method comparisons for one task.

    Args:
        task: Benchmark task configuration.
        outcomes_by_method: Per-method source-level outcomes.
        default_baseline: Legacy baseline used when no comparison list exists.
        samples: Number of bootstrap and randomization samples.
        seed: Deterministic task-level random seed.

    Returns:
        Paired comparison reports in manifest order.
    """
    configured = task.get("comparisons")
    specifications = (
        configured
        if isinstance(configured, list)
        else [{"baseline": default_baseline}]
    )
    reports = []
    pair_index = 0
    for specification in specifications:
        if not isinstance(specification, dict):
            raise ValueError("task comparisons must be JSON objects")
        baseline = _required_text(specification, "baseline")
        if baseline not in outcomes_by_method:
            raise ValueError(f"Comparison baseline is unavailable: {baseline}")
        requested = specification.get("methods")
        methods = (
            [str(name) for name in requested]
            if isinstance(requested, list)
            else list(outcomes_by_method)
        )
        for method_name in methods:
            if method_name == baseline:
                continue
            if method_name not in outcomes_by_method:
                raise ValueError(f"Compared method is unavailable: {method_name}")
            reports.append(
                _paired_comparison(
                    baseline,
                    outcomes_by_method[baseline],
                    method_name,
                    outcomes_by_method[method_name],
                    samples,
                    seed + pair_index,
                )
            )
            pair_index += 1
    return reports


def _build_outcomes(
    rows: list[dict[str, object]],
    gold: dict[str, dict[str, str]],
    subjects: set[str],
) -> list[dict[str, object]]:
    """Create one evaluation outcome per source entity.

    Args:
        rows: Ranked candidate rows for one method.
        gold: Human decisions keyed by source and target IRI.
        subjects: Source IRIs belonging to the evaluated partition.

    Returns:
        Subject-level outcomes retaining enough information for bootstrap,
        metrics, paired tests, and qualitative error analysis.
    """
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        subject = str(row["subject_iri"])
        if subject in subjects:
            grouped[subject].append(row)
    outcomes = []
    for subject in sorted(subjects):
        candidates = sorted(
            grouped.get(subject, []),
            key=lambda row: (int(row.get("context_rank", 10**9)), str(row["target_iri"])),
        )
        accepted = {
            target
            for target, status in gold.get(subject, {}).items()
            if status == "accepted"
        }
        first_rank = next(
            (
                index
                for index, candidate in enumerate(candidates, start=1)
                if str(candidate["target_iri"]) in accepted
            ),
            None,
        )
        top = candidates[0] if candidates else None
        predicted = bool(top and top.get("context_decision") == "accepted")
        top_target = str(top["target_iri"]) if top else None
        outcomes.append(
            {
                "subject_iri": subject,
                "subject_label": str(top.get("subject_label", "")) if top else "",
                "has_gold": bool(accepted),
                "gold_targets": sorted(accepted),
                "candidate_count": len(candidates),
                "first_gold_rank": first_rank,
                "predicted": predicted,
                "top_target_iri": top_target,
                "top_target_label": str(top.get("target_label", "")) if top else "",
                "top_score": float(top.get("combined_score", top.get("score", 0))) if top else None,
                "correct": bool(predicted and top_target in accepted),
            }
        )
    return outcomes


def _summarize(outcomes: list[dict[str, object]]) -> dict[str, object]:
    """Calculate classification and ranking metrics from subject outcomes.

    Args:
        outcomes: One or more subject-level evaluation outcomes. Duplicate
            subjects are allowed for bootstrap resampling.

    Returns:
        Counts and standard entity-alignment metrics.
    """
    raw = _summarize_raw(outcomes)
    return {
        key: round(value, 4) if key in METRICS else value
        for key, value in raw.items()
    }


def _summarize_raw(outcomes: list[dict[str, object]]) -> dict[str, object]:
    """Calculate unrounded metrics for statistical computations.

    Args:
        outcomes: Subject-level outcomes, including bootstrap duplicates.

    Returns:
        Exact counts and floating-point metric values.
    """
    reviewed = len(outcomes)
    positives = sum(bool(row["has_gold"]) for row in outcomes)
    predictions = sum(bool(row["predicted"]) for row in outcomes)
    correct = sum(bool(row["correct"]) for row in outcomes)
    precision = correct / predictions if predictions else 0.0
    recall = correct / positives if positives else 0.0
    ranks = [row["first_gold_rank"] for row in outcomes if row["has_gold"]]
    hits1 = sum(rank == 1 for rank in ranks) / positives if positives else 0.0
    hits5 = sum(rank is not None and rank <= 5 for rank in ranks) / positives if positives else 0.0
    mrr = sum(1 / rank for rank in ranks if rank is not None) / positives if positives else 0.0
    return {
        "reviewed_subject_count": reviewed,
        "positive_subject_count": positives,
        "negative_subject_count": reviewed - positives,
        "prediction_count": predictions,
        "correct_prediction_count": correct,
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "coverage": predictions / reviewed if reviewed else 0.0,
        "hits_at_1": hits1,
        "hits_at_5": hits5,
        "mrr": mrr,
    }


def _bootstrap_intervals(
    outcomes: list[dict[str, object]],
    samples: int,
    seed: int,
) -> dict[str, list[float]]:
    """Estimate percentile confidence intervals by source-level bootstrap.

    Args:
        outcomes: Subject outcomes to resample with replacement.
        samples: Number of bootstrap replicates.
        seed: Deterministic random seed.

    Returns:
        Mapping from metric name to lower and upper 95 percent bounds.
    """
    if not outcomes:
        return {metric: [0.0, 0.0] for metric in METRICS}
    randomizer = random.Random(seed)
    distributions: dict[str, list[float]] = {metric: [] for metric in METRICS}
    for _ in range(samples):
        sampled = [randomizer.choice(outcomes) for _ in outcomes]
        metrics = _summarize_raw(sampled)
        for metric in METRICS:
            distributions[metric].append(float(metrics[metric]))
    return {
        metric: [
            round(_percentile(values, 0.025), 4),
            round(_percentile(values, 0.975), 4),
        ]
        for metric, values in distributions.items()
    }


def _paired_comparison(
    baseline_name: str,
    baseline: list[dict[str, object]],
    method_name: str,
    method: list[dict[str, object]],
    samples: int,
    seed: int,
) -> dict[str, object]:
    """Compare two methods with paired source-entity bootstrap samples.

    Args:
        baseline_name: Name of the reference method.
        baseline: Reference outcomes.
        method_name: Name of the method under comparison.
        method: Outcomes for the compared method.
        samples: Number of paired bootstrap replicates.
        seed: Deterministic random seed.

    Returns:
        Metric deltas, confidence intervals, and two-sided bootstrap p-values.
    """
    baseline_by_subject = {str(row["subject_iri"]): row for row in baseline}
    method_by_subject = {str(row["subject_iri"]): row for row in method}
    subjects = sorted(set(baseline_by_subject) & set(method_by_subject))
    pairs = [(baseline_by_subject[subject], method_by_subject[subject]) for subject in subjects]
    if not pairs:
        raise ValueError(
            f"No shared subjects between {baseline_name} and {method_name}"
        )
    baseline_metrics = _summarize_raw([pair[0] for pair in pairs])
    method_metrics = _summarize_raw([pair[1] for pair in pairs])
    randomizer = random.Random(seed)
    distributions: dict[str, list[float]] = {metric: [] for metric in METRICS}
    for _ in range(samples):
        sampled = [randomizer.choice(pairs) for _ in pairs]
        left = _summarize_raw([pair[0] for pair in sampled])
        right = _summarize_raw([pair[1] for pair in sampled])
        for metric in METRICS:
            distributions[metric].append(float(right[metric]) - float(left[metric]))
    differences = {}
    for metric in METRICS:
        values = distributions[metric]
        observed_delta = float(method_metrics[metric]) - float(baseline_metrics[metric])
        differences[metric] = {
            "delta": round(observed_delta, 4),
            "confidence_interval_95": [
                round(_percentile(values, 0.025), 4),
                round(_percentile(values, 0.975), 4),
            ],
            "paired_randomization_p_two_sided": _paired_randomization_p_value(
                pairs,
                metric,
                observed_delta,
                samples,
                seed + METRICS.index(metric) + 1,
            ),
        }
    return {
        "baseline": baseline_name,
        "method": method_name,
        "paired_subject_count": len(subjects),
        "differences": differences,
    }


def _paired_randomization_p_value(
    pairs: list[tuple[dict[str, object], dict[str, object]]],
    metric: str,
    observed_delta: float,
    samples: int,
    seed: int,
) -> float:
    """Estimate a two-sided paired randomization p-value.

    Args:
        pairs: Baseline and compared outcomes paired by source entity.
        metric: Metric whose observed difference is tested.
        observed_delta: Compared-method score minus baseline score.
        samples: Number of random label-swap permutations.
        seed: Deterministic random seed.

    Returns:
        Monte Carlo p-value with the standard plus-one correction.
    """
    randomizer = random.Random(seed)
    extreme = 0
    observed = abs(observed_delta)
    for _ in range(samples):
        left = []
        right = []
        for baseline_row, method_row in pairs:
            if randomizer.random() < 0.5:
                left.append(baseline_row)
                right.append(method_row)
            else:
                left.append(method_row)
                right.append(baseline_row)
        difference = float(_summarize_raw(right)[metric]) - float(_summarize_raw(left)[metric])
        if abs(difference) >= observed - 1e-12:
            extreme += 1
    return round((extreme + 1) / (samples + 1), 4)


def _error_rows(
    task: str,
    method: str,
    outcomes: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Classify method failures for qualitative analysis.

    Args:
        task: Alignment task name.
        method: Evaluated method name.
        outcomes: Subject-level outcomes.

    Returns:
        Error records grouped into retrieval, ranking, false-positive, and
        abstention failures.
    """
    errors = []
    for row in outcomes:
        error_type = None
        if row["has_gold"] and row["first_gold_rank"] is None:
            error_type = "retrieval_failure"
        elif row["has_gold"] and row["first_gold_rank"] != 1:
            error_type = "ranking_error"
        elif not row["has_gold"] and row["predicted"]:
            error_type = "false_positive"
        elif row["has_gold"] and not row["predicted"]:
            error_type = "abstained_positive"
        if error_type:
            errors.append({"task": task, "method": method, "error_type": error_type, **row})
    return errors


def _write_results_csv(tasks: list[dict[str, object]], output_file: Path) -> None:
    """Write flat paper-ready benchmark results.

    Args:
        tasks: Per-task reports.
        output_file: Destination CSV path.

    Returns:
        None.
    """
    fields = ["task", "method", "subjects", *METRICS]
    with output_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for task in tasks:
            for method in task["methods"]:
                metrics = method["metrics"]
                writer.writerow(
                    {
                        "task": task["name"],
                        "method": method["name"],
                        "subjects": metrics["reviewed_subject_count"],
                        **{metric: metrics[metric] for metric in METRICS},
                    }
                )


def _write_markdown(report: dict[str, object], output_file: Path) -> None:
    """Write a concise Markdown result table with confidence intervals.

    Args:
        report: Complete benchmark report.
        output_file: Destination Markdown path.

    Returns:
        None.
    """
    lines = [
        "# Alignment Benchmark Results",
        "",
        "All metrics are evaluated on the fixed test partition and within the human-reviewed candidate pool. Parentheses show 95% source-level bootstrap confidence intervals.",
        "",
        "| Task | Method | N | Precision | Recall | F1 | Hits@1 | MRR |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task in report["tasks"]:
        for method in task["methods"]:
            metrics = method["metrics"]
            intervals = method["confidence_intervals_95"]
            cells = []
            for metric in ("precision", "recall", "f1", "hits_at_1", "mrr"):
                low, high = intervals[metric]
                cells.append(f"{metrics[metric]:.4f} ({low:.4f}-{high:.4f})")
            lines.append(
                f"| {task['name']} | {method['name']} | {metrics['reviewed_subject_count']} | "
                + " | ".join(cells)
                + " |"
            )
    comparisons = [
        (task["name"], comparison)
        for task in report["tasks"]
        for comparison in task["paired_comparisons"]
    ]
    if comparisons:
        lines.extend(
            [
                "",
                "## Paired Comparison",
                "",
                "Positive deltas favor the compared method. P-values use a two-sided paired randomization test.",
                "",
                "| Task | Comparison | Delta F1 | 95% CI | p | Delta MRR | p |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for task_name, comparison in comparisons:
            f1 = comparison["differences"]["f1"]
            mrr = comparison["differences"]["mrr"]
            lines.append(
                f"| {task_name} | {comparison['method']} vs {comparison['baseline']} | "
                f"{f1['delta']:.4f} | [{f1['confidence_interval_95'][0]:.4f}, "
                f"{f1['confidence_interval_95'][1]:.4f}] | "
                f"{f1['paired_randomization_p_two_sided']:.4f} | {mrr['delta']:.4f} | "
                f"{mrr['paired_randomization_p_two_sided']:.4f} |"
            )
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_jsonl(rows: list[dict[str, object]], output_file: Path) -> None:
    """Write deterministic JSON Lines records.

    Args:
        rows: JSON-compatible records.
        output_file: Destination JSONL path.

    Returns:
        None.
    """
    with output_file.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _validate_gold(
    task: str,
    gold_file: Path,
    gold: dict[str, dict[str, str]],
    subjects: set[str],
) -> None:
    """Ensure every split subject has reviewed gold decisions.

    Args:
        task: Task name used in error messages.
        gold_file: Reviewed CSV from which decisions were loaded.
        gold: Loaded pair-level gold decisions.
        subjects: Subjects selected by the evaluation split.

    Returns:
        None.

    Raises:
        ValueError: If the split references an entity without a reviewed row.
    """
    missing = sorted(subjects - set(gold))
    if missing:
        raise ValueError(f"{task}: {len(missing)} split subjects have no reviewed decisions")
    unresolved = 0
    with gold_file.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("subject_iri", "").strip() not in subjects:
                continue
            if row.get("status", "").strip().lower() not in {"accepted", "rejected"}:
                unresolved += 1
    if unresolved:
        raise ValueError(
            f"{task}: {unresolved} test rows still require a final review decision"
        )


def _resolve(base_dir: Path, value: str) -> Path:
    """Resolve a manifest path relative to its configuration file.

    Args:
        base_dir: Directory containing the experiment manifest.
        value: Absolute or relative path from the manifest.

    Returns:
        Resolved filesystem path.
    """
    path = Path(value)
    return path if path.is_absolute() else (base_dir / path).resolve()


def _required_text(record: dict[str, object], key: str) -> str:
    """Read a required non-empty string from a manifest record.

    Args:
        record: Manifest dictionary.
        key: Required field name.

    Returns:
        Stripped field value.
    """
    value = str(record.get(key, "")).strip()
    if not value:
        raise ValueError(f"Missing required benchmark field: {key}")
    return value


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


def _percentile(values: list[float], probability: float) -> float:
    """Calculate a linearly interpolated percentile.

    Args:
        values: Numeric sample.
        probability: Quantile probability from zero to one.

    Returns:
        Interpolated percentile value.
    """
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _f1(precision: float, recall: float) -> float:
    """Calculate F1 from precision and recall.

    Args:
        precision: Prediction precision.
        recall: Prediction recall.

    Returns:
        Harmonic mean, or zero when both inputs are zero.
    """
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0
