"""Command-line entry point for TSOTSAGraph publication figures."""

from __future__ import annotations

import argparse
from pathlib import Path

from tsotsa_plot_curve.plots import (
    configure_style,
    plot_alignment_heatmap,
    plot_ncit_ablation,
    plot_qa_results,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the figure-generation command-line parser."""

    parser = argparse.ArgumentParser(
        description="Generate publication figures from frozen TSOTSAGraph results."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(".."),
        help="TSOTSAGraph repository root (default: ..).",
    )
    parser.add_argument(
        "--alignment-results",
        type=Path,
        help="Override the frozen alignment results CSV.",
    )
    parser.add_argument(
        "--qa-results",
        type=Path,
        help="Override the directory containing frozen QA run folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures"),
        help="Figure output directory (default: figures).",
    )
    return parser


def main() -> None:
    """Generate every paper-facing figure and print its output path."""

    args = build_parser().parse_args()
    repo_root = args.repo_root.resolve()
    alignment_results = args.alignment_results or (
        repo_root / "alignment/results/v2.1.0/evaluation/benchmark/results.csv"
    )
    qa_results = args.qa_results or (repo_root / "assistant/data/runs")
    output_dir = args.output_dir.resolve()

    configure_style()
    outputs = []
    outputs.extend(plot_alignment_heatmap(alignment_results, output_dir))
    outputs.extend(plot_ncit_ablation(alignment_results, output_dir))
    outputs.extend(plot_qa_results(qa_results, output_dir))
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()

