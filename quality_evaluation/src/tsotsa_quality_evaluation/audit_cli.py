import argparse
import json
from pathlib import Path

from tsotsa_quality_evaluation.factual_audit import evaluate_audit, generate_audit_sample


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for factual-audit workflows.

    Returns:
        Configured top-level argument parser with sample and evaluate commands.
    """
    parser = argparse.ArgumentParser(
        description="Generate and evaluate a reproducible TSOTSAGraph factual audit."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    sample = commands.add_parser("sample", help="Freeze stratified audit sheets.")
    sample.add_argument("--graph", type=Path, required=True)
    sample.add_argument("--fao-source-dir", type=Path, required=True)
    sample.add_argument("--output-dir", type=Path, required=True)
    sample.add_argument("--per-stratum", type=int, default=100)
    sample.add_argument("--overlap-per-stratum", type=int, default=20)
    sample.add_argument("--seed", type=int, default=42)

    evaluate = commands.add_parser(
        "evaluate", help="Evaluate completed independent annotation sheets."
    )
    evaluate.add_argument("--annotator-a", type=Path, required=True)
    evaluate.add_argument("--annotator-b", type=Path, required=True)
    evaluate.add_argument(
        "--adjudications",
        type=Path,
        help="Completed disagreement CSV used to compute final adjudicated metrics.",
    )
    evaluate.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> None:
    """Run the selected factual-audit command and print its JSON summary."""
    args = build_parser().parse_args()
    if args.command == "sample":
        result = generate_audit_sample(
            graph_file=args.graph,
            fao_source_dir=args.fao_source_dir,
            output_dir=args.output_dir,
            per_stratum=args.per_stratum,
            overlap_per_stratum=args.overlap_per_stratum,
            seed=args.seed,
            progress=lambda message: print(f"[factual-audit] {message}", flush=True),
        )
    else:
        result = evaluate_audit(
            annotator_a_file=args.annotator_a,
            annotator_b_file=args.annotator_b,
            output_dir=args.output_dir,
            adjudications_file=args.adjudications,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
