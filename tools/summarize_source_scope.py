"""Summarize labeled ORKG contribution-to-food links by geographic source scope."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    ROOT
    / "quality_evaluation/data/v2.1.0/source-release/source-contributions.csv"
)
DEFAULT_OUTPUT = (
    ROOT
    / "quality_evaluation/data/v2.1.0/source-release/source-scope-summary.json"
)


def _sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file.

    Args:
        path: File whose bytes are hashed.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scope(label: str) -> str:
    """Assign one transparent source-scope group from a contribution label.

    Args:
        label: Human-readable title of an ORKG contribution.

    Returns:
        Stable scope identifier used in the summary report.
    """
    normalized = label.casefold()
    if any(term in normalized for term in ("cameroon", "cameroonian")):
        return "cameroon_scholarly"
    if "tanzania" in normalized:
        return "tanzania_table"
    if "mali" in normalized:
        return "mali_scholarly"
    if "west african food composition" in normalized:
        return "historical_west_africa_table"
    return "other_scholarly"


def summarize_source_scope(input_file: Path) -> dict[str, Any]:
    """Aggregate contribution counts and food links by labeled source scope.

    Dataset-source relations are excluded because the paper reports them
    separately. Counts are contribution-to-food links and may refer to the same
    food through more than one contribution.

    Args:
        input_file: CSV produced by the frozen source-to-release audit.

    Returns:
        Machine-readable totals, grouped counts, and input provenance.
    """
    groups: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "contribution_count": 0,
            "food_link_count": 0,
            "sources": [],
        }
    )
    with input_file.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if not row["relation_iri"].endswith("/P31"):
                continue
            group = groups[_scope(row["label"])]
            group["contribution_count"] += 1
            food_links = int(row["food_links"])
            group["food_link_count"] += food_links
            group["sources"].append(
                {
                    "source_iri": row["source_iri"],
                    "label": row["label"],
                    "food_link_count": food_links,
                }
            )

    ordered = dict(sorted(groups.items()))
    for group in ordered.values():
        group["sources"].sort(key=lambda item: item["source_iri"])
    try:
        reported_path = input_file.relative_to(ROOT).as_posix()
    except ValueError:
        reported_path = str(input_file)
    return {
        "schema_version": 2,
        "unit": "contribution_to_food_link",
        "interpretation": (
            "Counts summarize labeled ORKG contribution-to-food links, not "
            "unique foods; foods may occur in more than one contribution."
        ),
        "input": {
            "path": reported_path,
            "sha256": _sha256(input_file),
        },
        "totals": {
            "contribution_count": sum(
                item["contribution_count"] for item in ordered.values()
            ),
            "food_link_count": sum(
                item["food_link_count"] for item in ordered.values()
            ),
        },
        "groups": ordered,
    }


def main() -> None:
    """Parse paths, generate the frozen scope summary, and print it as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    report = summarize_source_scope(args.input.resolve())
    rendered = json.dumps(report, indent=2, ensure_ascii=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
