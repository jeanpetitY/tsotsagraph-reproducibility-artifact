"""Command-line interface for the source-to-release capability audit."""

import argparse
import json
from pathlib import Path

from tsotsa_quality_evaluation.source_release import audit_source_release


def build_parser() -> argparse.ArgumentParser:
    """Build the source-to-release audit command-line parser."""
    parser = argparse.ArgumentParser(
        description="Compare query-enabling capabilities of an ORKG source and release"
    )
    parser.add_argument("--source", required=True, help="Frozen source-only Turtle file")
    parser.add_argument("--release", required=True, help="Enriched release Turtle file")
    parser.add_argument(
        "--output-dir",
        default="data/source-release-audit",
        help="Directory receiving JSON, Markdown, and CSV reports",
    )
    return parser


def main() -> None:
    """Run the source-to-release audit and print its summary."""
    args = build_parser().parse_args()
    summary = audit_source_release(
        source_file=Path(args.source),
        release_file=Path(args.release),
        output_dir=Path(args.output_dir),
        progress=lambda message: print(f"[source-release] {message}", flush=True),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
