import csv
import json
from collections import defaultdict
from pathlib import Path

from alignment.context.reranker import read_feature_rows


def evaluate_ranking(
    input_file: Path,
    gold_file: Path,
    output_file: Path | None = None,
    subject_filter: set[str] | None = None,
    split_file: Path | None = None,
    partition: str | None = None,
) -> dict[str, object]:
    """Evaluate context-aware rankings against human review decisions.

    Args:
        input_file: Reranked candidate JSONL produced by ``context-rerank``.
        gold_file: Detailed reviewed CSV containing accepted and rejected rows.
        output_file: Optional JSON file where the evaluation report is stored.
        subject_filter: Optional source IRIs restricting evaluation to one
            development or test partition.
        split_file: Optional split manifest recorded in the report.
        partition: Optional evaluated partition name recorded in the report.

    Returns:
        Evaluation report with ranking, classification, and coverage metrics.
    """
    gold = load_gold(gold_file)
    rows = read_feature_rows(input_file)
    report = evaluate_ranked_rows(rows, gold, subject_filter)
    report = {
        "input_file": str(input_file),
        "gold_file": str(gold_file),
        **report,
    }
    if split_file:
        report["split_file"] = str(split_file)
    if partition:
        report["partition"] = partition
    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return report


def evaluate_ranked_rows(
    rows: list[dict[str, object]],
    gold: dict[str, dict[str, str]],
    subject_filter: set[str] | None = None,
) -> dict[str, object]:
    """Calculate metrics for in-memory ranked candidates.

    Args:
        rows: Candidate rows containing ranks and automatic decisions.
        gold: Pair-level human decisions keyed by subject and target IRI.
        subject_filter: Optional source IRIs restricting the evaluation.

    Returns:
        Ranking, classification, and coverage metrics.
    """
    ranked = _group_ranked_rows(rows)
    if subject_filter is not None:
        gold = {subject: pairs for subject, pairs in gold.items() if subject in subject_filter}
    reviewed_subjects = sorted(gold)
    positive_subjects = sorted(
        subject
        for subject, pairs in gold.items()
        if any(status == "accepted" for status in pairs.values())
    )

    hits_at_1 = 0
    hits_at_5 = 0
    reciprocal_rank = 0.0
    predictions = 0
    correct_predictions = 0
    missing_subjects = []

    for subject in reviewed_subjects:
        candidates = ranked.get(subject, [])
        if not candidates:
            if subject in positive_subjects:
                missing_subjects.append(subject)
            continue
        accepted_targets = {
            target
            for target, status in gold[subject].items()
            if status == "accepted"
        }
        if accepted_targets:
            first_gold_rank = next(
                (
                    index
                    for index, candidate in enumerate(candidates, start=1)
                    if str(candidate["target_iri"]) in accepted_targets
                ),
                None,
            )
            if first_gold_rank is not None:
                reciprocal_rank += 1.0 / first_gold_rank
                hits_at_1 += int(first_gold_rank == 1)
                hits_at_5 += int(first_gold_rank <= 5)

        top = candidates[0]
        if top.get("context_decision") == "accepted":
            predictions += 1
            if str(top["target_iri"]) in accepted_targets:
                correct_predictions += 1

    subject_count = len(positive_subjects)
    reviewed_subject_count = len(reviewed_subjects)
    precision = correct_predictions / predictions if predictions else 0.0
    recall = correct_predictions / subject_count if subject_count else 0.0
    report = {
        "reviewed_subject_count": reviewed_subject_count,
        "evaluable_subject_count": subject_count,
        "negative_subject_count": reviewed_subject_count - subject_count,
        "missing_subject_count": len(missing_subjects),
        "prediction_count": predictions,
        "correct_prediction_count": correct_predictions,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(_f1(precision, recall), 4),
        "coverage": (
            round(predictions / reviewed_subject_count, 4)
            if reviewed_subject_count
            else 0.0
        ),
        "hits_at_1": round(hits_at_1 / subject_count, 4) if subject_count else 0.0,
        "hits_at_5": round(hits_at_5 / subject_count, 4) if subject_count else 0.0,
        "mrr": round(reciprocal_rank / subject_count, 4) if subject_count else 0.0,
        "missing_subjects": missing_subjects,
    }
    return report


def load_gold(gold_file: Path) -> dict[str, dict[str, str]]:
    """Load pair-level human decisions from a detailed review CSV.

    Args:
        gold_file: Reviewed CSV with subject, target, and status columns.

    Returns:
        Nested mapping from subject IRI and target IRI to normalized status.
    """
    gold: dict[str, dict[str, str]] = defaultdict(dict)
    with gold_file.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            status = row.get("status", "").strip().lower()
            if status in {"accepted", "rejected"}:
                gold[row["subject_iri"].strip()][row["target_iri"].strip()] = status
    return gold


def _group_ranked_rows(
    rows: list[dict[str, object]],
) -> dict[str, list[dict[str, object]]]:
    """Group and order context-aware candidates by source entity.

    Args:
        rows: In-memory context-aware candidate dictionaries.

    Returns:
        Candidate rows grouped by subject and ordered by context rank.
    """
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["subject_iri"])].append(row)
    for candidates in grouped.values():
        candidates.sort(key=lambda row: int(row["context_rank"]))
    return grouped


def _f1(precision: float, recall: float) -> float:
    """Calculate the harmonic mean of precision and recall.

    Args:
        precision: Fraction of predictions that are correct.
        recall: Fraction of evaluable entities correctly predicted.

    Returns:
        F1 score, or zero when both inputs are zero.
    """
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
