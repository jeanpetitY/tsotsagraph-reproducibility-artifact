import argparse
import json
from pathlib import Path

from tsotsa_quality_evaluation.evaluator import evaluate_graph


def build_parser() -> argparse.ArgumentParser:
    """Build the intrinsic-quality command-line parser.

    Returns:
        Parser containing the reproducible graph-evaluation command.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate an immutable TSOTSAGraph RDF artifact"
    )
    parser.add_argument("--graph", required=True, help="Core or linked RDF graph")
    parser.add_argument(
        "--profile",
        choices=("core", "linked"),
        default="core",
        help="Quality profile represented by the input graph",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional immutable release manifest used for checksum verification",
    )
    parser.add_argument(
        "--output-dir",
        default="data/quality",
        help="Directory receiving JSON, CSV, Markdown, and SHACL reports",
    )
    parser.add_argument(
        "--skip-shacl",
        action="store_true",
        help="Skip normative SHACL validation during exploratory runs",
    )
    return parser


def main() -> None:
    """Run intrinsic quality evaluation and print its machine-readable summary."""
    args = build_parser().parse_args()
    summary = evaluate_graph(
        graph_file=Path(args.graph),
        output_dir=Path(args.output_dir),
        profile=args.profile,
        release_manifest=Path(args.manifest) if args.manifest else None,
        run_shacl=not args.skip_shacl,
        progress=lambda message: print(f"[quality] {message}", flush=True),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
