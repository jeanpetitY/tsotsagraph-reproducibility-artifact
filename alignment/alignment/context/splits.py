import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from alignment.utils.text import normalize_label


PARTITIONS = {"development", "test"}


def build_evaluation_split(
    gold_file: Path,
    output_file: Path,
    development_ratio: float = 0.30,
    seed: int = 42,
) -> dict[str, object]:
    """Create a deterministic development/test split without label leakage.

    Args:
        gold_file: Detailed reviewed CSV containing source labels and decisions.
        output_file: Destination JSON manifest.
        development_ratio: Fraction of normalized-label groups assigned to the
            development partition.
        seed: Random seed used to shuffle positive and negative groups.

    Returns:
        JSON-compatible split manifest and partition statistics.
    """
    if not 0 < development_ratio < 1:
        raise ValueError("development_ratio must be strictly between 0 and 1")

    groups, positive_groups = _load_subject_groups(gold_file)
    positive = sorted(group for group in groups if group in positive_groups)
    negative = sorted(group for group in groups if group not in positive_groups)
    development_groups = set()
    for offset, stratum in enumerate((positive, negative)):
        shuffled = list(stratum)
        random.Random(seed + offset).shuffle(shuffled)
        development_groups.update(
            shuffled[:_development_group_count(len(shuffled), development_ratio)]
        )

    development_subjects = sorted(
        subject
        for group in development_groups
        for subject in groups[group]
    )
    test_subjects = sorted(
        subject
        for group, subjects in groups.items()
        if group not in development_groups
        for subject in subjects
    )
    manifest = {
        "schema_version": 1,
        "gold_file": str(gold_file),
        "seed": seed,
        "development_ratio": development_ratio,
        "grouping": "normalized_subject_label",
        "group_count": len(groups),
        "positive_group_count": len(positive),
        "negative_group_count": len(negative),
        "development": {
            "group_count": len(development_groups),
            "subject_count": len(development_subjects),
            "subjects": development_subjects,
        },
        "test": {
            "group_count": len(groups) - len(development_groups),
            "subject_count": len(test_subjects),
            "subjects": test_subjects,
        },
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_split_subjects(split_file: Path, partition: str) -> set[str]:
    """Load the source IRIs assigned to one split partition.

    Args:
        split_file: JSON manifest produced by ``context-split``.
        partition: Partition name, either ``development`` or ``test``.

    Returns:
        Set of source entity IRIs in the requested partition.
    """
    if partition not in PARTITIONS:
        raise ValueError(f"partition must be one of {sorted(PARTITIONS)}")
    manifest = json.loads(split_file.read_text(encoding="utf-8"))
    return set(manifest[partition]["subjects"])


def _load_subject_groups(
    gold_file: Path,
) -> tuple[dict[str, set[str]], set[str]]:
    """Group reviewed subjects by normalized source label.

    Args:
        gold_file: Detailed reviewed CSV.

    Returns:
        Mapping from normalized labels to subject IRIs and the subset of groups
        containing at least one accepted mapping.
    """
    groups: dict[str, set[str]] = defaultdict(set)
    positive_groups = set()
    with gold_file.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            subject = row["subject_iri"].strip()
            label = row.get("subject_label", "").strip()
            group = normalize_label(label) or subject
            groups[group].add(subject)
            if row.get("status", "").strip().lower() == "accepted":
                positive_groups.add(group)
    return dict(groups), positive_groups


def _development_group_count(group_count: int, ratio: float) -> int:
    """Choose a non-degenerate development size for one stratum.

    Args:
        group_count: Number of normalized-label groups in the stratum.
        ratio: Requested development fraction.

    Returns:
        Number of groups assigned to development while retaining a test group
        whenever the stratum contains at least two groups.
    """
    if group_count == 0:
        return 0
    if group_count == 1:
        return 1 if ratio >= 0.5 else 0
    return min(group_count - 1, max(1, round(group_count * ratio)))
