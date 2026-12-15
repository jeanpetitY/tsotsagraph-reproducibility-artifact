import argparse
import json
from pathlib import Path

from tsotsa_quality_evaluation.snapshot_diff import compare_snapshots


def build_parser() -> argparse.ArgumentParser:
    """Build the snapshot-comparison command-line parser.

    Returns:
        Parser for baseline, candidate, mappings, and curation inputs.
    """
    parser = argparse.ArgumentParser(
        description="Compare a frozen alignment snapshot with a curated release candidate"
    )
    parser.add_argument("--baseline", required=True, help="Frozen alignment RDF snapshot")
    parser.add_argument("--candidate", required=True, help="Candidate release RDF snapshot")
    parser.add_argument("--mappings-dir", help="Directory containing reviewed RDF mappings")
    parser.add_argument("--curation-review", help="Reviewed expected-deletion CSV")
    parser.add_argument(
        "--output-dir",
        default="data/snapshot-diff",
        help="Directory receiving comparison reports",
    )
    return parser


def main() -> None:
    """Run snapshot comparison and print its machine-readable summary."""
    args = build_parser().parse_args()
    summary = compare_snapshots(
        baseline_file=Path(args.baseline),
        candidate_file=Path(args.candidate),
        output_dir=Path(args.output_dir),
        mappings_dir=Path(args.mappings_dir) if args.mappings_dir else None,
        curation_review=(
            Path(args.curation_review) if args.curation_review else None
        ),
        progress=lambda message: print(f"[snapshot-diff] {message}", flush=True),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
