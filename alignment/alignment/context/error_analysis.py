import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from alignment.context.evaluation import load_gold
from alignment.context.reranker import read_feature_rows
from alignment.context.splits import load_split_subjects


CORRECT_STATES = {"correct_match", "correct_abstention"}


def analyze_method_errors(
    baseline_file: Path,
    method_file: Path,
    gold_file: Path,
    split_file: Path,
    output_dir: Path,
    partition: str = "test",
    task_name: str = "alignment",
    baseline_name: str = "baseline",
    method_name: str = "method",
) -> dict[str, object]:
    """Compare two alignment methods at source-entity level.

    Args:
        baseline_file: Ranked JSONL produced by the reference method.
        method_file: Ranked JSONL produced by the compared method.
        gold_file: Expert-reviewed CSV containing accepted and rejected pairs.
        split_file: Deterministic evaluation split manifest.
        output_dir: Directory receiving JSON, CSV, and Markdown reports.
        partition: Split partition to analyze, normally ``test``.
        task_name: Human-readable name of the alignment task.
        baseline_name: Human-readable name of the reference method.
        method_name: Human-readable name of the compared method.

    Returns:
        Summary containing transition counts, error-state counts, provenance,
        and paths to the generated artifacts.
    """
    subjects = load_split_subjects(split_file, partition)
    gold = load_gold(gold_file)
    baseline_groups = _group_rows(read_feature_rows(baseline_file), subjects)
    method_groups = _group_rows(read_feature_rows(method_file), subjects)
    records = []
    for subject in sorted(subjects):
        accepted = {
            target
            for target, status in gold.get(subject, {}).items()
            if status == "accepted"
        }
        baseline = _subject_outcome(baseline_groups.get(subject, []), accepted)
        method = _subject_outcome(method_groups.get(subject, []), accepted)
        transition = _transition(str(baseline["state"]), str(method["state"]))
        records.append(
            {
                "task": task_name,
                "subject_iri": subject,
                "subject_label": method["subject_label"] or baseline["subject_label"],
                "gold_targets": "|".join(sorted(accepted)),
                "baseline_state": baseline["state"],
                "baseline_predicted": baseline["predicted"],
                "baseline_target_iri": baseline["target_iri"],
                "baseline_target_label": baseline["target_label"],
                "baseline_gold_rank": baseline["gold_rank"],
                "method_state": method["state"],
                "method_predicted": method["predicted"],
                "method_target_iri": method["target_iri"],
                "method_target_label": method["target_label"],
                "method_gold_rank": method["gold_rank"],
                "transition": transition,
                "rank_change": _rank_change(baseline["gold_rank"], method["gold_rank"]),
                "llm_action": method["llm_action"],
                "llm_confidence": method["llm_confidence"],
                "llm_output_valid": method["llm_output_valid"],
                "llm_evidence_facets": method["llm_evidence_facets"],
                "llm_rationale": method["llm_rationale"],
            }
        )

    transition_counts = Counter(str(row["transition"]) for row in records)
    baseline_states = Counter(str(row["baseline_state"]) for row in records)
    method_states = Counter(str(row["method_state"]) for row in records)
    action_transitions: dict[str, Counter[str]] = defaultdict(Counter)
    for row in records:
        action = str(row["llm_action"] or "unavailable")
        action_transitions[action][str(row["transition"])] += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema_version": 1,
        "task": task_name,
        "partition": partition,
        "subject_count": len(records),
        "baseline": {
            "name": baseline_name,
            "file": str(baseline_file),
            "sha256": _sha256(baseline_file),
            "states": dict(sorted(baseline_states.items())),
        },
        "method": {
            "name": method_name,
            "file": str(method_file),
            "sha256": _sha256(method_file),
            "states": dict(sorted(method_states.items())),
        },
        "gold_file": str(gold_file),
        "gold_sha256": _sha256(gold_file),
        "split_file": str(split_file),
        "split_sha256": _sha256(split_file),
        "transitions": dict(sorted(transition_counts.items())),
        "actions_by_transition": {
            action: dict(sorted(counts.items()))
            for action, counts in sorted(action_transitions.items())
        },
    }
    json_file = output_dir / "error-analysis.json"
    csv_file = output_dir / "transitions.csv"
    markdown_file = output_dir / "error-analysis.md"
    json_file.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_transition_csv(records, csv_file)
    _write_markdown(summary, records, markdown_file)
    return {
        **summary,
        "artifacts": [str(json_file), str(csv_file), str(markdown_file)],
    }


def _group_rows(
    rows: list[dict[str, object]], subjects: set[str]
) -> dict[str, list[dict[str, object]]]:
    """Group and deterministically rank candidate rows by source entity.

    Args:
        rows: Candidate-ranking rows loaded from JSONL.
        subjects: Source IRIs included in the selected evaluation partition.

    Returns:
        Candidate rows keyed by source IRI and ordered by rank and target IRI.
    """
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        subject = str(row["subject_iri"])
        if subject in subjects:
            grouped[subject].append(row)
    for candidates in grouped.values():
        candidates.sort(
            key=lambda row: (int(row.get("context_rank", 10**9)), str(row["target_iri"]))
        )
    return grouped


def _subject_outcome(
    candidates: list[dict[str, object]], accepted: set[str]
) -> dict[str, object]:
    """Describe one method's prediction and error state for one source.

    Args:
        candidates: Ranked candidates belonging to one source entity.
        accepted: Gold-standard target IRIs accepted for that source.

    Returns:
        Prediction, gold rank, semantic state, and available LLM evidence.
    """
    top = candidates[0] if candidates else {}
    predicted = bool(top and top.get("context_decision") == "accepted")
    target_iri = str(top.get("target_iri", ""))
    gold_rank = next(
        (
            index
            for index, candidate in enumerate(candidates, start=1)
            if str(candidate["target_iri"]) in accepted
        ),
        None,
    )
    if accepted:
        if not predicted:
            state = "abstained_positive"
        elif target_iri in accepted:
            state = "correct_match"
        else:
            state = "wrong_target"
    else:
        state = "false_positive" if predicted else "correct_abstention"
    facets = top.get("llm_evidence_facets", [])
    return {
        "subject_label": str(top.get("subject_label", "")),
        "predicted": predicted,
        "target_iri": target_iri,
        "target_label": str(top.get("target_label", "")),
        "gold_rank": gold_rank,
        "state": state,
        "llm_action": str(top.get("llm_context_action", "")),
        "llm_confidence": top.get("llm_confidence", ""),
        "llm_output_valid": top.get("llm_output_valid", ""),
        "llm_evidence_facets": "|".join(str(value) for value in facets),
        "llm_rationale": str(top.get("llm_rationale", "")),
    }


def _transition(baseline_state: str, method_state: str) -> str:
    """Classify a paired change as correction, regression, or preservation.

    Args:
        baseline_state: Error state assigned to the reference prediction.
        method_state: Error state assigned to the compared prediction.

    Returns:
        A paired transition category accounting for both positive mappings and
        correct abstentions on gold-negative entities.
    """
    baseline_correct = baseline_state in CORRECT_STATES
    method_correct = method_state in CORRECT_STATES
    if not baseline_correct and method_correct:
        return "correction"
    if baseline_correct and not method_correct:
        return "regression"
    if baseline_correct:
        return "preserved_correct"
    if baseline_state == method_state:
        return "preserved_error"
    return "changed_error"


def _rank_change(baseline_rank: object, method_rank: object) -> object:
    """Calculate positive rank improvement for the first accepted target.

    Args:
        baseline_rank: Rank of the first gold target under the reference method.
        method_rank: Rank of the first gold target under the compared method.

    Returns:
        Reference rank minus method rank, or an empty value when either target
        is absent from the candidate ranking.
    """
    if baseline_rank is None or method_rank is None:
        return ""
    return int(baseline_rank) - int(method_rank)


def _write_transition_csv(
    records: list[dict[str, object]], output_file: Path
) -> None:
    """Write complete subject-level transitions for manual inspection.

    Args:
        records: Paired source-entity transition records.
        output_file: Destination CSV path.

    Returns:
        None.
    """
    fields = list(records[0]) if records else []
    with output_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        if fields:
            writer.writeheader()
            writer.writerows(records)


def _write_markdown(
    summary: dict[str, object],
    records: list[dict[str, object]],
    output_file: Path,
) -> None:
    """Write a concise paper-oriented qualitative error report.

    Args:
        summary: Aggregate transition and provenance report.
        records: Complete paired source-entity transition records.
        output_file: Destination Markdown path.

    Returns:
        None.
    """
    transitions = summary["transitions"]
    lines = [
        f"# Error Analysis: {summary['task']}",
        "",
        f"Partition: `{summary['partition']}`; subjects: {summary['subject_count']}.",
        "",
        "| Transition | Count |",
        "|---|---:|",
    ]
    for name in (
        "correction",
        "regression",
        "preserved_correct",
        "preserved_error",
        "changed_error",
    ):
        lines.append(f"| {name} | {transitions.get(name, 0)} |")
    lines.extend(
        [
            "",
            "## LLM Actions",
            "",
            "| Action | Corrections | Regressions | Preserved correct | Other |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for action, counts in summary["actions_by_transition"].items():
        other = sum(counts.values()) - sum(
            counts.get(name, 0)
            for name in ("correction", "regression", "preserved_correct")
        )
        lines.append(
            f"| {action} | {counts.get('correction', 0)} | "
            f"{counts.get('regression', 0)} | {counts.get('preserved_correct', 0)} | "
            f"{other} |"
        )
    for transition, title in (("correction", "Corrections"), ("regression", "Regressions")):
        selected = [row for row in records if row["transition"] == transition]
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Source | Baseline | Context-aware | Gold | Action |",
                "|---|---|---|---|---|",
            ]
        )
        for row in selected:
            gold = str(row["gold_targets"]).replace("|", "<br>") or "none"
            lines.append(
                f"| {row['subject_label']} | {row['baseline_target_label']} "
                f"(`{row['baseline_state']}`) | {row['method_target_label']} "
                f"(`{row['method_state']}`) | {gold} | {row['llm_action'] or 'unavailable'} |"
            )
        if not selected:
            lines.append("| none | - | - | - | - |")
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    """Compute the SHA-256 checksum of an experimental input.

    Args:
        path: File whose bytes must be hashed.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
